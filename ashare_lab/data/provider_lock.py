"""Cooperative provider-generation exclusion for the local Unix data store.

The lock is a stable sibling of the provider, not a file inside a directory
that a full refresh replaces. Hold it across an entire read/write session.
Never unlink it to clear contention: the descriptor owns the advisory lock.
    The inode identity of the lock file is verified once, right after flock.
    Someone who unlinks and recreates that path while a holder is running is
    outside the protocol: the new file carries a different inode, so a second
    process locks the new file while the first keeps the old one. Refusing that
    would need a directory-level lease, which POSIX does not offer.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import math
import os
from pathlib import Path
import stat
import subprocess
import threading
import time


DEFAULT_PROVIDER_URI = Path.home() / ".qlib" / "qlib_data" / "cn_data"
_fstat = os.fstat


class ProviderBusy(TimeoutError):
    """The provider lock stayed contended past the caller's budget."""

TIMEOUT = 60.0
_guard = threading.RLock()
_held: dict[tuple[int, str], tuple[int, bool, threading.Thread]] = {}
_fds: set[int] = set()


def _fork_child() -> None:
    """Keep the forking thread's own sessions; drop every other thread's.

    flock is held on an open file description shared with the parent, so a lock
    inherited from another thread would stay held after that thread disappears.
    The parent keeps its own descriptor; closing ours drops only the child's
    claim on unrelated sessions.

    The kept session is deliberate: an exec'd reader must hold the lock for as
    long as it reads. A child that neither execs nor exits therefore keeps that
    lock alive after the parent releases it, and a later writer waits or refuses
    until the child ends. That is the cost of the guarantee, not a leak.
    """
    global _guard
    mine = threading.get_ident()
    kept = {key: value for key, value in _held.items() if key[0] == mine}
    kept_fds = {fd for fd, _writing, _owner in kept.values()}
    # Close every descriptor the child must not keep, including one opened or
    # flocked by another thread that has not been registered yet: the child
    # would otherwise hold an untracked lock it can never release.
    for fd in list(_fds):
        if fd not in kept_fds:
            os.close(fd)
    _fds.intersection_update(kept_fds)
    _held.clear()
    _held.update(kept)
    _guard = threading.RLock()


def _fork_prepare() -> None:
    _guard.acquire()


def _fork_parent() -> None:
    _guard.release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_fork_prepare, after_in_parent=_fork_parent,
                        after_in_child=_fork_child)


def provider_path(provider_uri: str | Path | None = None) -> Path:
    if provider_uri is None:
        provider_uri = DEFAULT_PROVIDER_URI
    # Path("") is Path("."); every spelling that lands on the working directory
    # (".", "./", "sub/..") must be refused, so compare resolved paths.
    if str(provider_uri).strip() == "":
        raise ValueError("provider path must name a directory, not the working directory")
    resolved = Path(provider_uri).expanduser().resolve()
    if resolved == Path.cwd().resolve():
        raise ValueError("provider path must name a directory, not the working directory")
    return resolved


@contextmanager
def provider_lock(provider_uri: str | Path, *, exclusive: bool, timeout: float = TIMEOUT):
    """Yield a locked descriptor; fail before access on timeout or read upgrade.

    Independent threads contend independently. Nested calls in one thread may
    reuse a writer or another reader, but may not upgrade a read session. The
    lock file lives beside the provider, so acquiring it creates a missing
    parent directory; callers that write still refuse an uninstalled provider.

    The lock is keyed by the resolved path. A bind mount of the same directory
    is a different path, so it gets its own lock file; separating those needs
    CAP_SYS_ADMIN, which is outside what the store's own processes have.
    """
    import fcntl

    if not math.isfinite(timeout) or timeout < 0:
        raise ValueError("provider lock timeout must be finite and non-negative")
    uri = provider_path(provider_uri)
    lock_path = uri.parent / f".{uri.name}.lock"
    owner_pid = os.getpid()
    key = (threading.get_ident(), str(lock_path))
    with _guard:
        previous = _held.get(key)
    if previous is not None:
        fd, writing, owner = previous
        if exclusive and not writing:
            raise RuntimeError("cannot upgrade a shared provider lock")
        # The nested path is the one that runs for the rest of a long session, so
        # re-check the path binding here too: a file replaced mid-session would
        # otherwise leave every nested call locking an orphaned inode.
        try:
            held = _fstat(fd)
        except OSError as exc:
            raise RuntimeError("provider lock descriptor is closed") from exc
        try:
            current = os.stat(lock_path, follow_symlinks=False)
        except OSError as exc:
            raise RuntimeError("provider lock file disappeared while held") from exc
        if (current.st_dev, current.st_ino) != (held.st_dev, held.st_ino):
            raise RuntimeError("provider lock file was replaced while held")
        if owner is not threading.current_thread():
            # A recycled thread id is not the session owner; refuse instead of
            # handing a foreign descriptor to this thread.
            raise RuntimeError("provider lock session belongs to another thread")
        yield fd
        return

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _guard:
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
        _fds.add(fd)
    try:
        info = _fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_uid != os.geteuid() or info.st_mode & 0o077):
            raise RuntimeError("provider lock must be an owned owner-only regular file with one link")
        deadline = time.monotonic() + timeout
        operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        while True:
            try:
                fcntl.flock(fd, operation | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                # Past the deadline we stop trying; giving up after taking the
                # lock would hand the caller a busy error while holding it.
                if time.monotonic() >= deadline:
                    raise ProviderBusy(f"provider busy: {uri}") from None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ProviderBusy(f"provider busy: {uri}") from None
                time.sleep(min(0.05, remaining))
                if time.monotonic() >= deadline:
                    raise ProviderBusy(f"provider busy: {uri}") from None
        # The descriptor keeps the inode alive, but a concurrent unlink-and-recreate
        # would hand the next process a different inode to lock. Refuse that state
        # rather than hold an exclusive lock nobody else can see.
        try:
            current = os.stat(lock_path, follow_symlinks=False)
        except OSError as exc:
            raise RuntimeError("provider lock file disappeared while being acquired") from exc
        if (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino):
            raise RuntimeError("provider lock file was replaced while being acquired")
        with _guard:
            _held[key] = (fd, exclusive, threading.current_thread())
        try:
            yield fd
        finally:
            if os.getpid() == owner_pid:
                with _guard:
                    _held.pop(key)
    finally:
        if os.getpid() == owner_pid:
            with _guard:
                _fds.discard(fd)
                os.close(fd)


def main() -> int:
    """Run a local command under the same lock, including a shell tar reader."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider-uri")
    parser.add_argument("--exclusive", action="store_true")
    parser.add_argument("--timeout", type=float, default=TIMEOUT)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout < 0:
        parser.error("--timeout must be finite and non-negative")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a command after -- is required")
    try:
        with provider_lock(args.provider_uri, exclusive=args.exclusive, timeout=args.timeout) as fd:
            # An exec'd child keeps the description if this wrapper exits first.
            result = subprocess.run(command, pass_fds=(fd,), check=False)
            return result.returncode if result.returncode >= 0 else 128 - result.returncode
    except TimeoutError as exc:
        parser.exit(75, f"{exc}\n")
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
