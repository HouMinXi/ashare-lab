"""Bootstrap and daily refresh of qlib data from chenditc/investment_data.

Swaps publish a state record next to the provider (``.<name>_swap.json``) before
they rename a generation, so an interrupted run is detected instead of reused.
Adopting a legacy ``<name>_prev`` renames first and records immediately after,
undoing the rename if the record cannot be written. A
record left in ``pending`` holds the identities of the incoming and outgoing
generations (``incoming``/``current``/``previous``, each ``[device, inode]`` or
null when that generation did not exist; a first install leaves ``current`` and
``previous`` null) plus the names the run used (``staging``/``backup``/
``retired``). Recovering from one is an operator step, not automatic: call
:func:`recover_pending`, which reconciles the directories the record names
against the identities in it and finishes (or rolls back) the interrupted run.
Nothing else clears a record. Do not delete it first: with no record the
directories beside the provider can no longer be proven to be ours, and every
later swap refuses rather than adopt or delete them.
"""

from __future__ import annotations

import contextlib
from datetime import date
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import uuid

import requests

from ashare_lab.data.calendar import latest_trading_day
from ashare_lab.data.provider_lock import DEFAULT_PROVIDER_URI, ProviderBusy, provider_lock
from ashare_lab.data.tls import certificate_failure

log = logging.getLogger(__name__)


class ProviderStateError(RuntimeError):
    """Recovery or ownership state blocks a destructive replacement."""

CHENDITC_REPO = "chenditc/investment_data"
ASSET_NAME = "qlib_bin.tar.gz"
GITHUB_API = "https://api.github.com"
DOWNLOAD_TIMEOUT = 1800
CHUNK_SIZE = 8 * 1024 * 1024


_RELEASE_TAG = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _provider_target(provider_uri: str | Path) -> Path:
    """Resolve the provider directory, refusing relative leaves and links.

    Every entry point goes through here so the empty path, ``.`` and ``..``
    cannot name the working directory or its parent as the provider.
    """
    raw = Path(provider_uri).expanduser()
    if raw.name in ("", ".", ".."):
        raise ProviderStateError("provider path must name a directory, not a relative reference")
    if raw.is_symlink():
        raise ProviderStateError("provider leaf cannot be a link")
    return raw.parent.resolve() / raw.name


def _valid_tag(tag) -> str | None:
    """Only a zero-padded date tag can reach a URL or a date comparison."""
    return tag if isinstance(tag, str) and _RELEASE_TAG.fullmatch(tag) else None


def _latest_release_tag(repo: str = CHENDITC_REPO) -> str | None:
    """Get the latest release tag from GitHub (date string like '2026-06-12').

    Tries ``gh`` CLI first (authenticated), falls back to unauthenticated
    GitHub API.  Returns None on any transient failure so callers can
    decide whether to retry or skip.
    """
    try:
        result = subprocess.run(
            ["gh", "api", f"repos/{repo}/releases/latest", "--jq", ".tag_name"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0 and result.stdout.strip():
            return _valid_tag(result.stdout.strip())
    except (subprocess.TimeoutExpired, OSError):
        # A missing git, a permission problem and a timeout all mean "no usable
        # tag from this checkout"; anything else is a bug we want to see.
        pass

    try:
        resp = requests.get(
            f"{GITHUB_API}/repos/{repo}/releases/latest",
            timeout=30,
        )
        if resp.status_code == 403:
            log.warning("GitHub API rate-limited (HTTP 403); try `gh auth login`")
            return None
        resp.raise_for_status()
        try:
            payload = resp.json()
        except ValueError:
            log.warning("GitHub API returned a body that is not JSON")
            return None
        # A proxy or an error page can answer 200 with a non-object body.
        if not isinstance(payload, dict):
            log.warning("GitHub API returned %s instead of an object", type(payload).__name__)
            return None
        return _valid_tag(payload.get("tag_name"))
    except requests.RequestException as exc:
        if certificate_failure(exc):
            raise ProviderStateError("TLS verification failed while reading the release tag") from exc
        log.warning("GitHub API request failed: %s", exc)
        return None


def _download_url(repo: str, tag: str) -> str:
    return (
        f"https://github.com/{repo}/releases/download/{tag}/{ASSET_NAME}"
    )


def _remote_size(url: str) -> int | None:
    """Content length of the asset, or None when the server will not say."""
    try:
        head = requests.head(url, timeout=30, allow_redirects=True)
    except requests.RequestException:
        return None
    value = head.headers.get("Content-Length")
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _download_tarball(url: str, dest: Path) -> Path:
    """Download qlib_bin.tar.gz with resume support."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    out = dest / ASSET_NAME
    headers = {}
    mode = "wb"
    existing = 0
    if out.exists():
        existing = out.stat().st_size
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"

    log.info("downloading %s -> %s (resume from %d)", url, out, existing)
    ranged = "Range" in headers
    resp = requests.get(url, headers=headers, stream=True, timeout=DOWNLOAD_TIMEOUT)

    if resp.status_code == 416:
        remote = _remote_size(url)
        if remote is not None and remote == existing:
            log.info("file already complete")
            return out
        # Out of range with a different remote size means the local file is
        # stale or spliced; fetch the whole thing instead of trusting it.
        log.warning("resume rejected as out of range; downloading from scratch")
        resp = requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT)
        resp.raise_for_status()
        mode, existing, ranged = "wb", 0, False
    resp.raise_for_status()
    if resp.status_code == 206 and not ranged:
        # No Range was asked for, so a 206 is not a resumable continuation; a
        # partial body at offset zero would look complete after the size check.
        log.error("server answered a whole-asset request with partial content; aborting")
        raise RuntimeError("cannot obtain the whole asset")
    if resp.status_code == 206:
        match = re.match(r"bytes\s+([0-9]+)-", resp.headers.get("Content-Range", ""))
        start = int(match.group(1)) if match else None
        if start != existing:
            # A 206 from a different offset (or without a parsable range) would
            # splice two positions into one file; start over instead.
            log.warning(
                "resume answered at offset %r instead of %d; restarting",
                start, existing,
            )
            # Re-ask for the whole asset: the partial body cannot be reused,
            # and writing it from zero would leave a file that looks complete.
            resp = requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT)
            resp.raise_for_status()
            if resp.status_code == 206:
                log.error("server keeps answering with partial content; aborting")
                raise RuntimeError("cannot obtain the whole asset")
            mode, existing = "wb", 0
    elif mode == "ab" and resp.status_code != 206:
        # The server ignored Range and is sending the whole asset; appending
        # would splice two copies into a file whose size check still passes.
        log.warning("server ignored the range request; restarting the download")
        mode, existing = "wb", 0

    with open(out, mode) as f:
        for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
            f.write(chunk)

    actual_size = out.stat().st_size
    content_length = resp.headers.get("Content-Length")
    if not content_length and resp.status_code == 206:
        # A partial body states its total in Content-Range: bytes 4-7/8.
        match = re.search(r"/(\d+)\s*$", resp.headers.get("Content-Range", ""))
        if match:
            expected_total = int(match.group(1))
            if actual_size < expected_total:
                out.unlink()
                raise RuntimeError(
                    f"incomplete download: got {actual_size}, expected {expected_total}"
                )
    if content_length:
        # For resume (Range request): Content-Length is the partial bytes sent,
        # so expected total = previously downloaded + newly received.
        try:
            expected = int(content_length)
        except (TypeError, ValueError):
            expected = None
        expected_total = existing + expected if expected is not None else None
        if expected_total is None:
            # An unparsable length tells us nothing; comparing against the
            # bytes we happen to have would always pass and hide truncation.
            log.warning("ignoring unparsable Content-Length %r", content_length)
        elif actual_size < expected_total:
            out.unlink()
            raise RuntimeError(
                f"incomplete download: got {actual_size}, expected {expected_total}"
            )
    log.info("download complete: %s (%d bytes)", out, actual_size)
    return out


def _directory_id(path: Path) -> list[int] | None:
    """Identify an owned plain directory without following a leaf alias."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
        raise ProviderStateError(f"not an owned plain provider directory: {path}")
    return [info.st_dev, info.st_ino]


def _safe_directory_id(path: Path) -> list[int] | None:
    """Identity for recovery comparisons; an unexpected leaf is simply not ours."""
    try:
        return _directory_id(path)
    except ProviderStateError:
        return None


def _remove_owned_directory(path: Path, identity: list[int]) -> None:
    if _directory_id(path) != identity:
        raise ProviderStateError(f"directory identity changed; refusing cleanup: {path}")
    shutil.rmtree(path)


def _owned_regular(info) -> bool:
    """A file only this user can rewrite: regular, single-link, no group bits."""
    return (stat.S_ISREG(info.st_mode) and info.st_nlink == 1
            and info.st_uid == os.geteuid() and not info.st_mode & 0o022)


def _require_owned_record(path: Path) -> None:
    """A record this process may rewrite: ours, single-link, not group-writable."""
    if not (path.exists() or path.is_symlink()):
        return
    if not _owned_regular(path.lstat()):
        raise ProviderStateError("provider state must be an owned regular file others cannot write")


def _fsync_directory(path: Path) -> None:
    """Durability of a rename, not only of the bytes it publishes."""
    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _write_swap_state(path: Path, state: dict) -> None:
    """Publish intent before renaming data; an interrupted intent blocks reuse."""
    _require_owned_record(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex)
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        try:
            json.dump(state, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink()
            raise
    try:
        temporary.replace(path)
        # A power loss between the rename and the next step otherwise leaves the
        # directories moved with no record, which is the state this protocol is
        # meant to detect.
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _replace_record(path: Path, content: bytes) -> None:
    """Atomically put back a record this process read moments earlier."""
    _require_owned_record(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex)
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def recover_pending(provider_uri: Path) -> str:
    """Undo the one interrupted state that can be proven from the record.

    A run that dies between its two publish renames leaves the live name empty
    and the old generation under the record's ``backup`` name. That state is
    unambiguous - the directory's inode equals the record's ``current`` and the
    live name is absent - so it can be undone: ``backup`` is renamed back to the
    live name and the record is rewritten as ``ready``.

    Every other outcome is refused with nothing moved. In particular a run that
    finished publishing but died during cleanup is *not* repaired here: its
    record names a ``retired`` directory this function cannot prove is ours, and
    guessing would either delete a generation or bless a foreign one. Refusing
    leaves the record, both generations and the staging copies on disk for a
    human to inspect.

    The call holds the provider's exclusive lock, so it cannot interleave with a
    swap, and it reads names from the record only as strict protocol shapes:
    ``.<name>_prev_<pid>_<12 hex>`` or the ``staged``/``retired`` spelling. A
    record whose names do not match is refused rather than interpreted.

    Returns:
        A description of the action taken.
    """
    provider = _provider_target(provider_uri)
    parent, name = provider.parent, provider.name
    record = parent / f".{name}_swap.json"
    try:
        with provider_lock(provider, exclusive=True):
            if record.is_symlink():
                raise ProviderStateError("provider state cannot be a link")
            if not record.exists():
                return "no pending record"
            _require_owned_record(record)
            try:
                pending = json.loads(record.read_text(encoding="utf-8"))
            except (ValueError, UnicodeError, RecursionError) as exc:
                raise ProviderStateError("unreadable provider state; recovery required") from exc
            if not isinstance(pending, dict) or pending.get("phase") != "pending":
                return "record is not pending"
            current = pending.get("current")
            incoming = pending.get("incoming")
            if not isinstance(current, list) or not isinstance(incoming, list):
                raise ProviderStateError("pending record lacks the identities it needs; refusing to recover")

            def protocol_path(value, kinds: tuple[str, ...]) -> Path | None:
                if value is None:
                    return None
                if not isinstance(value, str):
                    raise ProviderStateError("pending record carries a non-string name; refusing to recover")
                pattern = rf"\.{re.escape(name)}_{'|'.join(kinds)}_[0-9]+_[0-9a-f]{{12}}"
                if not re.fullmatch(pattern, value):
                    raise ProviderStateError(f"pending record names {value!r}; refusing to recover")
                return parent / value

            backup = protocol_path(pending.get("backup"), ("prev",))
            staging = protocol_path(pending.get("staging"), ("staging",))

            if provider.exists() or provider.is_symlink():
                raise ProviderStateError(
                    f"{name} is present; nothing to restore - inspect the record and the directories "
                    f"it names before acting")
            if backup is None or not backup.is_dir() or backup.is_symlink():
                raise ProviderStateError(
                    f"pending record names no usable backup; refusing to recover {name}")
            if _directory_id(backup) != current:
                raise ProviderStateError(
                    f"backup beside {name} is not the generation the record calls current; refusing to recover")
            # Check the predecessor before moving anything: a previous the disk does
            # not hold must refuse with the store untouched, not after the rename.
            kept = parent / f".{name}_prev"
            previous = pending.get("previous")
            # A null previous while the predecessor directory is still there would
            # be written into a ready record the next read refuses. Refuse first.
            if previous is None:
                if kept.exists() or kept.is_symlink():
                    raise ProviderStateError(
                        "pending record drops a previous generation that is still on disk; refusing to recover")
            elif not (kept.is_dir() and not kept.is_symlink() and _safe_directory_id(kept) == previous):
                raise ProviderStateError(
                    "pending record's previous generation is not the one on disk; refusing to recover")
            # Decide the staging cleanup before the rename. A refusal here leaves
            # the store untouched; a cleanup that cannot be proven does not run.
            remove_staging = staging is not None and _staging_holds(staging, incoming)

            backup.rename(provider)
            if remove_staging:
                shutil.rmtree(staging)
            ready = {"schema": 1, "provider": str(provider), "phase": "ready",
                     "current": current, "previous": previous}
            _write_swap_state(record, ready)
            return f"restored {backup.name} as {name}"

    except ProviderBusy as exc:
        raise ProviderStateError(f"provider busy; refusing another writer: {exc}") from exc


def _staging_holds(staging: Path, incoming: list) -> bool:
    """Whether this staging container is the one the interrupted run extracted into.

    True only when the container is a plain directory we own and either it or its
    single child directory is the generation the record calls incoming. A symlink,
    a foreign directory, or a container holding anything else is left untouched.
    """
    if not staging.is_dir():
        return False
    if _safe_directory_id(staging) == incoming:
        return True
    # A container we do not own is not ours, even when its only child is.
    if _safe_directory_id(staging) is None:
        return False
    try:
        children = list(staging.iterdir())
    except OSError:
        return False
    return (len(children) == 1 and children[0].is_dir() and not children[0].is_symlink()
            and _safe_directory_id(children[0]) == incoming)


def _read_swap_state(provider: Path, *, adopt: bool) -> tuple[dict, bool, list[Path]]:
    """Validate the layout and describe it without moving or deleting anything.

    Returns the record-shaped state, whether the old layout's predecessor is
    waiting to be adopted, and the temporaries an interrupted record write left
    behind. Applying those two changes is the caller's last step, after every
    refusal it can still raise: a refused call must leave every byte in place.
    """
    provider = _provider_target(provider)
    parent, name = provider.parent, provider.name
    record = parent / f".{name}_swap.json"
    previous = parent / f".{name}_prev"
    legacy_previous = parent / f"{name}_prev"
    adopt_previous = False
    if record.is_symlink():
        raise ProviderStateError("provider state cannot be a link")
    if record.exists():
        _require_owned_record(record)
        try:
            state = json.loads(record.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError, RecursionError) as exc:
            raise ProviderStateError("unreadable provider state; recovery required") from exc
        keys = {"schema", "provider", "phase", "current", "previous"}
        if (not isinstance(state, dict) or state.get("phase") != "ready"
                or set(state) != keys or type(state.get("schema")) is not int
                or state.get("schema") != 1
                or state.get("provider") != str(provider)):
            raise ProviderStateError("unresolved provider state; recovery required")
        for key in ("current", "previous"):
            identity = state[key]
            if identity is not None and (
                not isinstance(identity, list) or len(identity) != 2
                or any(type(value) is not int or value < 0 for value in identity)
            ):
                raise ProviderStateError("invalid provider identity; recovery required")
        if (state["current"] != _directory_id(provider)
                or state["previous"] != _directory_id(previous)):
            raise ProviderStateError("provider identity changed; recovery required")
    else:
        # The previous implementation left its one kept generation under this
        # name. Adopt it once, and record the ownership the rename creates:
        # without that record the next call refuses its own predecessor. The
        # rename itself waits until every refusal has passed.
        looks_like_provider = ((legacy_previous / "calendars" / "day.txt").is_file()
                               and (legacy_previous / "features").is_dir())
        adopt_previous = (adopt and not previous.exists() and not previous.is_symlink()
                          and legacy_previous.is_dir() and not legacy_previous.is_symlink()
                          and looks_like_provider)
        if (not adopt_previous) and (previous.exists() or previous.is_symlink()):
            raise ProviderStateError(
            f"unowned previous generation at {previous.name}; move it back to "
            f"{provider.name} or remove it, then retry")
        state = {"schema": 1, "provider": str(provider), "phase": "ready",
                 "current": _directory_id(provider),
                 "previous": _directory_id(legacy_previous) if adopt_previous else None}

    if not adopt:
        # A reader must not delete a writer's temporary record.
        return state, adopt_previous, []

    inflight = re.compile(
        rf"^\.{re.escape(name)}_(?:staging|staged|prev)_[0-9]+_[0-9a-f]{{12}}$"
    )
    legacy = {f".{name}_{suffix}" for suffix in (
        "previous.keep", "previous.old", "orphan.keep", "orphan.old"
    )} | {f"{name}_prev"}
    stale_temporaries: list[Path] = []
    for entry in parent.iterdir():
        if entry.name.startswith(record.name + "."):
            info = entry.lstat()
            if (not re.fullmatch(re.escape(record.name) + r"\.[0-9a-f]{32}", entry.name)
                    or not _owned_regular(info)):
                raise ProviderStateError(f"unresolved provider artifact; recovery required: {entry}")
            # A kill between temp create and replace leaves only this file.
            stale_temporaries.append(entry)
            continue
        if entry.name == legacy_previous.name and adopt_previous:
            continue
        if inflight.fullmatch(entry.name) or entry.name in legacy:
            raise ProviderStateError(f"unresolved provider artifact; recovery required: {entry}")
    return state, adopt_previous, stale_temporaries


def _finish_swap_state(
    provider: Path, state: dict, adopt_previous: bool, stale: list[Path],
) -> None:
    """Apply the two changes a scan deferred: adopt the predecessor and drop
    temporaries an interrupted record write left behind."""
    provider = _provider_target(provider)
    parent, name = provider.parent, provider.name
    record = parent / f".{name}_swap.json"
    previous = parent / f".{name}_prev"
    legacy_previous = parent / f"{name}_prev"
    if adopt_previous and state.get("current") != _directory_id(provider):
        # A validation-to-apply gap can replace the leaf; refuse rather than
        # adopt a predecessor against a generation this scan never read. Dropping
        # our own record temporary stays safe either way: it sits beside the
        # provider and carries only what the record already says.
        raise ProviderStateError("provider identity changed; refusing in-place writes")
    if adopt_previous and _directory_id(legacy_previous) != state.get("previous"):
        # The legacy predecessor can be replaced between the scan and the
        # rename; adopting it would record an identity the directory no longer
        # has and wedge every later call on "identity changed".
        raise ProviderStateError("provider predecessor changed; refusing in-place writes")
    if adopt_previous:
        # Publish the ownership record and the rename as one step: if the record
        # cannot be written, the rename is undone so the directory keeps the
        # name it had.
        legacy_previous.rename(previous)
        try:
            _write_swap_state(record, state)
        except BaseException:
            try:
                # The replace may have landed before the failure (a directory
                # fsync can fail after it), so drop the record first: a record
                # naming a predecessor that is about to move away is exactly
                # the contradiction both paths refuse forever.
                record.unlink(missing_ok=True)
                previous.rename(legacy_previous)
            except OSError as exc:
                raise ProviderStateError(
                    "adoption record failed and the rename could not be undone"
                ) from exc
            raise
    for entry in stale:
        entry.unlink()


_PROVIDER_SMOKE = """
import sys
from qlib.config import C
from qlib.data.storage.file_storage import FileCalendarStorage
C.set(provider_uri=sys.argv[1], region='cn', expression_cache=None, dataset_cache=None)
storage = FileCalendarStorage(freq='day', future=False, provider_uri=sys.argv[1])
values = storage.data
if not values or str(values[-1]) != sys.argv[2]:
    raise RuntimeError('Qlib calendar read disagrees with the extracted calendar')
"""


def _validate_provider(provider: Path, expected_date: str | None = None) -> None:
    """Check layout and read this generation in a fresh Qlib process.

    A fresh process cannot reuse another generation's Qlib calendar cache.
    This is a readability smoke check, not a full feature-value audit.
    """
    calendar = provider / "calendars/day.txt"
    if not calendar.is_file():
        raise ProviderStateError("provider calendar is missing")
    try:
        days = calendar.read_text(encoding="utf-8").splitlines()
        parsed = [date.fromisoformat(day) for day in days]
    except (ValueError, UnicodeDecodeError) as exc:
        raise ProviderStateError("provider calendar is malformed") from exc
    if not days or days != sorted(set(days)) or any(
        moment.isoformat() != day for moment, day in zip(parsed, days)
    ):
        raise ProviderStateError("provider calendar is malformed")
    if expected_date is not None and days[-1] != expected_date:
        raise ProviderStateError("provider calendar does not cover the release date")
    if not (provider / "instruments/all.txt").is_file():
        raise ProviderStateError("provider instruments are missing")
    if not any(item.is_file() for item in (provider / "features").rglob("*.bin")):
        raise ProviderStateError("provider feature files are missing")
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-c", _PROVIDER_SMOKE, str(provider), days[-1]],
            capture_output=True, text=True, timeout=60,
        )
    except subprocess.TimeoutExpired as exc:
        raise ProviderStateError("Qlib readability check timed out") from exc
    if result.returncode:
        raise ProviderStateError("Qlib provider readability check failed: " + result.stderr[-2000:])


@contextlib.contextmanager
def provider_write_guard(provider: Path):
    """Serialise an in-place write against the swap and refuse a blocked provider."""
    provider = _provider_target(provider)
    if not provider.exists():
        raise ProviderStateError("provider is not installed; refusing in-place writes")
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(provider_lock(provider, exclusive=True))
        except ProviderBusy as exc:
            raise ProviderStateError(
                f"provider busy; refusing in-place writes: {exc}"
            ) from exc
        state, adopt_previous, stale = _read_swap_state(provider, adopt=True)
        if state.get("current") is None:
            raise ProviderStateError("provider is not installed; refusing in-place writes")
        if state.get("current") != _directory_id(provider):
            raise ProviderStateError("provider identity changed; refusing in-place writes")
        # The refusals are behind us; only now take on the old layout's
        # predecessor and drop an interrupted record's temporary.
        _finish_swap_state(provider, state, adopt_previous, stale)
        yield provider


def _extract_and_swap_unlocked(
    tarball: Path, provider_uri: Path, expected_date: str | None = None,
) -> None:
    """Replace a validated generation, keeping one successful predecessor.

    The sibling reader/writer lock must cover this entire operation. A pending
    record is deliberately not auto-recovered: a fresh process must not guess
    which generation an interrupted operation had validated. Native power-loss
    durability and nonparticipating readers are outside this protocol.
    """
    provider_uri = _provider_target(provider_uri)
    parent, name = provider_uri.parent, provider_uri.name
    parent.mkdir(parents=True, exist_ok=True)
    record = parent / f".{name}_swap.json"
    stable = parent / f".{name}_prev"
    token = f"{os.getpid()}_{uuid.uuid4().hex[:12]}"
    staging = parent / f".{name}_staging_{token}"
    backup = parent / f".{name}_prev_{token}"
    retired = parent / f".{name}_staged_{token}"
    staging_id = None
    pending = False
    try:
        with tarfile.open(tarball) as archive:
            members = archive.getmembers()
            if not any(member.isfile() for member in members):
                raise ProviderStateError("archive contains no files; refusing to swap")
            if any(not (member.isfile() or member.isdir()) for member in members):
                raise ProviderStateError("archive contains links or special files")
            required = sum(member.size for member in members if member.isfile())
            if shutil.disk_usage(parent).free < required + 16 * 1024 * 1024:
                raise ProviderStateError("insufficient space for the staged generation")
            # Read the state only after every refusal that can be answered from
            # the tarball alone. Adoption and the temporary cleanup wait until
            # the last refusal below, so a refused call keeps every byte.
            state, adopt_previous, stale_temporaries = _read_swap_state(
                provider_uri, adopt=True)
            staging.mkdir()
            staging_id = _directory_id(staging)
            archive.extractall(staging, members=members, filter="data")
        entries = list(staging.iterdir())
        actual = entries[0] if len(entries) == 1 and entries[0].is_dir() else staging
        _validate_provider(actual, expected_date)
        incoming_id = _directory_id(actual)
        _finish_swap_state(provider_uri, state, adopt_previous, stale_temporaries)
        intent = dict(state, phase="pending", incoming=incoming_id,
                      staging=staging.name, backup=backup.name, retired=retired.name)
        prior_record = record.read_bytes() if record.exists() else None
        try:
            _write_swap_state(record, intent)
        except BaseException:
            # Restore whatever record was there before this attempt. Deleting it
            # outright would strand a predecessor the record still owns (every
            # later call answers "unowned previous generation").
            if prior_record is None:
                record.unlink(missing_ok=True)
            else:
                try:
                    if record.read_bytes() != prior_record:
                        _replace_record(record, prior_record)
                except OSError as exc:
                    raise ProviderStateError(
                        "pending record could not be restored after a write failure"
                    ) from exc
            raise
        pending = True
        try:
            if state["current"] is not None:
                if _directory_id(provider_uri) != state["current"]:
                    # A validation-to-publish gap can replace the leaf; moving it
                    # would promote an unread generation to the kept predecessor.
                    raise ProviderStateError("provider identity changed; refusing to publish")
                provider_uri.rename(backup)
            actual.rename(provider_uri)
            _validate_provider(provider_uri, expected_date)
        except BaseException:
            # Restore only the identities this operation actually moved. An
            # unexpected occupant is retained, never overwritten or deleted.
            try:
                if _safe_directory_id(provider_uri) == incoming_id:
                    provider_uri.rename(actual)
                if state["current"] is not None and _safe_directory_id(backup) == state["current"]:
                    if _safe_directory_id(provider_uri) is not None:
                        raise ProviderStateError("another generation occupies the provider")
                    backup.rename(provider_uri)
                if _safe_directory_id(provider_uri) != state["current"]:
                    raise ProviderStateError("could not restore the original provider")
                _remove_owned_directory(staging, staging_id)
                _write_swap_state(record, state)
                pending = False
            except BaseException:
                log.exception("rollback incomplete; retained pending state and recovery copies")
            raise

        # Past validation, failure is a maintenance error: keep the new current
        # and its immediate predecessor, leave pending state and refuse reuse.
        if actual != staging:
            _remove_owned_directory(staging, staging_id)
        adopted_only = state["previous"] is not None and state["current"] is None
        if state["previous"] is not None and not adopted_only:
            if _directory_id(stable) != state["previous"]:
                raise ProviderStateError("previous generation identity changed")
            stable.rename(retired)
        if state["current"] is not None:
            backup.rename(stable)
        if state["previous"] is not None and not adopted_only:
            _remove_owned_directory(retired, state["previous"])
        ready = dict(state, current=incoming_id,
                     previous=state["previous"] if adopted_only else state["current"])
        _write_swap_state(record, ready)
        pending = False
    finally:
        if not pending:
            # Only an already-propagating exception may swallow a cleanup error;
            # on the success path a cleanup failure must still surface.
            failing = sys.exc_info()[0] is not None
            try:
                if _directory_id(staging) is not None:
                    _remove_owned_directory(staging, staging_id)
            except Exception:
                if not failing:
                    raise
                log.exception("staging cleanup failed while handling another error; retained %s", staging)


def _extract_and_swap(
    tarball: Path, provider_uri: Path, expected_date: str | None = None,
) -> None:
    provider_uri = _provider_target(provider_uri)
    try:
        with provider_lock(provider_uri, exclusive=True):
            _extract_and_swap_unlocked(tarball, provider_uri, expected_date)
    except ProviderBusy as exc:
        # The lock is exclusive for a reason: falling back would write into a
        # provider another process is replacing.
        raise ProviderStateError(f"provider busy; refusing another writer: {exc}") from exc



def _read_calendar_last_date(provider_uri: Path) -> str | None:
    """Read the last line of calendars/day.txt to get the latest date in data.

    An unresolved swap record refuses the read: the calendar on disk may belong
    to a generation this process has not validated.
    """
    provider_uri = _provider_target(provider_uri)
    record = provider_uri.parent / f".{provider_uri.name}_swap.json"
    if record.exists() or record.is_symlink():
        _read_swap_state(provider_uri, adopt=False)
    cal_file = provider_uri / "calendars" / "day.txt"
    if cal_file.parent.is_symlink() or cal_file.is_symlink():
        raise ProviderStateError("calendar directory is a link; refusing to read it")
    if not cal_file.exists() or not cal_file.is_file():
        return None
    lines = cal_file.read_text().strip().splitlines()
    return lines[-1].strip() if lines else None


def _release_manifest(repo: str, tag: str) -> dict:
    """Bind the download to the manifest published with this exact release."""
    url = f"https://github.com/{repo}/releases/download/{tag}/qlib_bin.manifest.json"
    with contextlib.closing(requests.get(url, timeout=30)) as response:
        response.raise_for_status()
        try:
            manifest = response.json()
        except ValueError as exc:
            if isinstance(exc, requests.exceptions.RequestException):
                # A truncated or proxied body is a download problem, not a
                # malformed release; keep it distinguishable for the caller.
                raise
            raise RuntimeError("invalid release manifest") from exc
    if not isinstance(manifest, dict):
        raise RuntimeError("invalid release manifest")
    size = manifest.get("archive_size_bytes")
    digest = manifest.get("archive_sha256")
    target = manifest.get("target_trade_date")
    if (manifest.get("release_tag") != tag or type(size) is not int or size <= 0
            or not isinstance(digest, str)
            or re.fullmatch(r"sha256:[0-9a-f]{64}", digest) is None
            or not isinstance(target, str)):
        raise RuntimeError("invalid release manifest identity")
    try:
        if date.fromisoformat(target).isoformat() != target or target > tag:
            raise ValueError
    except ValueError as exc:
        raise RuntimeError("invalid release manifest date") from exc
    return manifest


def _verify_archive_identity(tarball: Path, manifest: dict) -> None:
    digest = hashlib.sha256()
    with tarball.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    if (tarball.stat().st_size != manifest["archive_size_bytes"]
            or "sha256:" + digest.hexdigest() != manifest["archive_sha256"]):
        raise RuntimeError("release archive identity does not match its manifest")


def bootstrap(
    provider_uri: Path = DEFAULT_PROVIDER_URI,
    repo: str = CHENDITC_REPO,
) -> Path:
    """First-time download: get latest release and extract to provider_uri."""
    tag = _latest_release_tag(repo)
    if not tag:
        raise RuntimeError("cannot determine latest release tag")
    log.info("bootstrap: latest release tag = %s", tag)

    manifest = _release_manifest(repo, tag)
    url = _download_url(repo, tag)
    with tempfile.TemporaryDirectory() as tmpdir:
        tarball = _download_tarball(url, Path(tmpdir))
        _verify_archive_identity(tarball, manifest)
        _extract_and_swap(tarball, provider_uri, manifest["target_trade_date"])

    last_date = _read_calendar_last_date(provider_uri)
    log.info("bootstrap complete. calendar last date: %s", last_date)
    return Path(provider_uri).expanduser()


def daily_refresh(
    provider_uri: Path = DEFAULT_PROVIDER_URI,
    repo: str = CHENDITC_REPO,
) -> int:
    """Refresh qlib data if a new trading day's data is expected.

    Returns:
        0 = success (data updated or no update needed)
        1 = stale (chenditc release not yet available, day skipped)

    Raises on fatal errors (network, extraction, filesystem).
    """
    expected = latest_trading_day()
    current_last = _read_calendar_last_date(provider_uri)
    if current_last and current_last >= expected.isoformat():
        log.info("data already current (last=%s, expected=%s)", current_last, expected)
        return 0

    tag = _latest_release_tag(repo)
    if not tag:
        log.warning("cannot fetch release tag")
        return 1

    if tag < expected.isoformat():
        log.warning(
            "chenditc release %s behind expected %s, data stale",
            tag,
            expected,
        )
        return 1

    log.info("refreshing: release %s covers expected %s", tag, expected)
    manifest = _release_manifest(repo, tag)
    if manifest["target_trade_date"] < expected.isoformat():
        log.warning(
            "release %s targets %s, behind expected %s; data stale",
            tag,
            manifest["target_trade_date"],
            expected,
        )
        return 1
    url = _download_url(repo, tag)
    with tempfile.TemporaryDirectory() as tmpdir:
        tarball = _download_tarball(url, Path(tmpdir))
        _verify_archive_identity(tarball, manifest)
        _extract_and_swap(tarball, provider_uri, manifest["target_trade_date"])

    new_last = _read_calendar_last_date(provider_uri)
    log.info("refresh complete. calendar last date: %s", new_last)
    return 0
