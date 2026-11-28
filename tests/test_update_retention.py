"""Successful refreshes retain one predecessor; refusals stay fail-closed."""

import importlib
from importlib.util import module_from_spec, spec_from_file_location
import contextlib
import io
from pathlib import Path
import json
import os
import subprocess
import sys
import tarfile
import threading
from types import SimpleNamespace

import pytest
from tests.swap_state import ready_state, run_with_timeout, within


MODULE = Path(__file__).resolve().parents[1] / "ashare_lab/data/update.py"
# The child must import the same tree the test lives in, never an installed copy.
CHILD_ENV = {**os.environ, "PYTHONPATH": str(MODULE.parents[2]), "PYTHONDONTWRITEBYTECODE": "1"}




def _write_record(tmp_path, provider, phase="ready", previous="null", update=None):
    update = update or load_update()
    record = tmp_path / f".{provider.name}_swap.json"
    record.write_text(
        '{"schema": 1, "provider": "%s", "phase": "%s", "current": %s, "previous": %s}\n'
        % (provider, phase, update._directory_id(provider), previous),
        encoding="utf-8",
    )
    record.chmod(0o600)
    return record


def _provider_shaped(path, marker="legacy-previous"):
    (path / "calendars").mkdir(parents=True, exist_ok=True)
    (path / "calendars/day.txt").write_text("2026-11-25\n", encoding="utf-8")
    (path / "features").mkdir(exist_ok=True)
    (path / "generation").write_text(marker, encoding="utf-8")


@pytest.fixture(autouse=True)
def _isolate_the_installed_store(monkeypatch, request):
    """Never let a test read the machine's real provider."""
    if request.node.name == "test_pipeline_refresh_uses_the_guarded_calendar_reader":
        return
    from ashare_lab.data import update as update_module

    # The pipeline imports the helper inside the call, so patching the module
    # attribute is enough.
    monkeypatch.setattr(update_module, "_read_calendar_last_date", lambda *a, **k: None)


def _patch_shutil(monkeypatch, update, **stubs):
    """Replace one attribute on a private copy, never on the shared shutil."""
    proxy = SimpleNamespace(**{name: getattr(update.shutil, name)
                               for name in dir(update.shutil)
                               if not name.startswith("_")})
    for name, value in stubs.items():
        setattr(proxy, name, value)
    monkeypatch.setattr(update, "shutil", proxy)


def load_update():
    spec = spec_from_file_location("retention_subject", MODULE)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module




def make_archive(path, marker, nested):
    prefix = "cn_data/" if nested else ""
    files = {
        "generation": marker,
        "calendars/day.txt": "2026-11-24\n",
        "instruments/all.txt": "SH600000\t2026-11-24\t2026-11-24\n",
        "features/sh600000/close.day.bin": "binary fixture",
    }
    with tarfile.open(path, "w") as archive:
        for name, body in files.items():
            data = body.encode("utf-8")
            member = tarfile.TarInfo(prefix + name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


@pytest.mark.parametrize("nested", [False, True])
def test_ten_successful_refreshes_retain_only_current_and_previous(tmp_path, nested, monkeypatch):
    update = load_update()

    # Only the unavailable local Qlib process is stubbed; tar/file/state IO is real.
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("g0", encoding="utf-8")
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "sentinel").write_text("keep", encoding="utf-8")

    for number in range(1, 11):
        archive = tmp_path / "release.tar"
        make_archive(archive, f"g{number}", nested)
        update._extract_and_swap(archive, provider)
        generations = {
            str(path.parent.relative_to(tmp_path)): path.read_text(encoding="utf-8")
            for path in tmp_path.rglob("generation")
        }
        assert generations == {
            "cn_data": f"g{number}",
            ".cn_data_prev": f"g{number - 1}",
        }
        assert (unrelated / "sentinel").read_text(encoding="utf-8") == "keep"


def prepared(tmp_path, monkeypatch):
    update = load_update()
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("g0", encoding="utf-8")
    archive = tmp_path / "release.tar"
    make_archive(archive, "g1", False)
    update._extract_and_swap(archive, provider)
    return update, provider, archive


def file_snapshot(root):
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*") if path.is_file()
    }


@pytest.mark.parametrize("phase", ["staged", "published"])
def test_failed_readability_check_preserves_both_protected_generations(
    tmp_path, monkeypatch, phase,
):
    update, provider, archive = prepared(tmp_path, monkeypatch)
    before = file_snapshot(provider)
    previous = file_snapshot(tmp_path / ".cn_data_prev")
    make_archive(archive, "g2", False)
    seen = []

    def smoke(argv, **kwargs):
        seen.append(argv)
        is_published = Path(argv[-2]) == provider
        fail = is_published == (phase == "published")
        return SimpleNamespace(returncode=1 if fail else 0, stderr="injected Qlib failure")

    monkeypatch.setattr(update.subprocess, "run", smoke)
    with pytest.raises(RuntimeError, match="Qlib provider readability"):
        update._extract_and_swap(archive, provider)
    assert file_snapshot(provider) == before
    assert file_snapshot(tmp_path / ".cn_data_prev") == previous
    assert not list(tmp_path.glob(".cn_data_staging_*"))
    assert not list(tmp_path.glob(".cn_data_prev_*"))
    assert seen
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    update._extract_and_swap(archive, provider)
    assert (provider / "generation").read_text() == "g2"
    assert (tmp_path / ".cn_data_prev/generation").read_text() == "g1"


def test_cleanup_error_blocks_the_next_refresh(tmp_path, monkeypatch):
    update, provider, archive = prepared(tmp_path, monkeypatch)
    make_archive(archive, "g2", False)
    real_remove = update.shutil.rmtree

    def remove(path, *args, **kwargs):
        if Path(path).name.startswith(".cn_data_staged_"):
            raise OSError("old history cannot be removed")
        return real_remove(path, *args, **kwargs)

    _patch_shutil(monkeypatch, update, rmtree=remove)
    with pytest.raises(OSError, match="old history cannot"):
        update._extract_and_swap(archive, provider)
    assert (provider / "generation").read_text() == "g2"
    assert (tmp_path / ".cn_data_prev/generation").read_text() == "g1"
    assert json.loads((tmp_path / ".cn_data_swap.json").read_text())["phase"] == "pending"
    before = file_snapshot(tmp_path)
    _patch_shutil(monkeypatch, update, rmtree=real_remove)
    with pytest.raises(update.ProviderStateError, match="unresolved"):
        update._extract_and_swap(archive, provider)
    assert file_snapshot(tmp_path) == before


@pytest.mark.parametrize("artifact", [
    ".cn_data_orphan.keep", ".cn_data_orphan.old", ".cn_data_previous.keep",
    ".cn_data_previous.old", ".cn_data_prev_999999_abcdef012345",
    ".cn_data_staging_999999_abcdef012345", "cn_data_prev",
])


def test_unknown_recovery_or_staging_is_not_deleted_or_adopted(tmp_path, monkeypatch, artifact):
    update, provider, archive = prepared(tmp_path, monkeypatch)
    unknown = tmp_path / artifact
    unknown.mkdir()
    (unknown / "unknown").write_text("not ours")
    before = file_snapshot(tmp_path)
    with pytest.raises(update.ProviderStateError, match="unresolved"):
        update._extract_and_swap(archive, provider)
    assert file_snapshot(tmp_path) == before


def test_directory_identity_mismatch_refuses_to_reclaim_unknown_history(tmp_path, monkeypatch):
    update, provider, archive = prepared(tmp_path, monkeypatch)
    old = tmp_path / ".cn_data_prev"
    old.rename(tmp_path / "moved-outside-protocol")
    old.mkdir()
    (old / "generation").write_text("unknown")
    before = file_snapshot(tmp_path)
    with pytest.raises(update.ProviderStateError, match="identity changed"):
        update._extract_and_swap(archive, provider)
    assert file_snapshot(tmp_path) == before


def test_cleanup_rechecks_the_exact_directory_identity(tmp_path):
    update = load_update()
    owned = tmp_path / "owned"
    owned.mkdir()
    identity = update._directory_id(owned)
    assert identity is not None
    moved = tmp_path / "moved"
    owned.rename(moved)
    owned.mkdir()
    (owned / "sentinel").write_text("unknown replacement")
    before = file_snapshot(tmp_path)
    with pytest.raises(RuntimeError, match="directory identity changed"):
        update._remove_owned_directory(owned, identity)
    assert file_snapshot(tmp_path) == before
    update._remove_owned_directory(moved, identity)
    assert not moved.exists()
    assert (owned / "sentinel").read_text() == "unknown replacement"


def test_no_space_refuses_before_live_provider_is_renamed(tmp_path, monkeypatch):
    update, provider, archive = prepared(tmp_path, monkeypatch)
    _patch_shutil(monkeypatch, update, disk_usage=lambda p: SimpleNamespace(free=0))
    before = file_snapshot(provider)
    previous = file_snapshot(tmp_path / ".cn_data_prev")
    with pytest.raises(RuntimeError, match="insufficient space"):
        update._extract_and_swap(archive, provider)
    assert file_snapshot(provider) == before
    assert file_snapshot(tmp_path / ".cn_data_prev") == previous
    assert not list(tmp_path.glob(".cn_data_staging_*"))


def test_real_reader_lock_prevents_the_whole_swap(tmp_path):
    from ashare_lab.data.provider_lock import provider_lock

    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("old")
    archive = tmp_path / "release.tar"
    make_archive(archive, "new", False)
    command = """
import sys
from pathlib import Path
from ashare_lab.data import update
from ashare_lab.data import provider_lock as locking
real_lock = locking.provider_lock
update.provider_lock = lambda uri, exclusive: real_lock(uri, exclusive=exclusive, timeout=0.05)
# Qlib is the external boundary; tar, rename, state and locks remain real.
update._validate_provider = lambda *args: None
try:
    update._extract_and_swap(Path(sys.argv[1]), Path(sys.argv[2]))
except update.ProviderStateError:
    print('reader excluded swap')
else:
    raise AssertionError('swap entered while a reader was active')
"""
    with provider_lock(provider, exclusive=False):
        result = subprocess.run([sys.executable, "-B", "-c", command, str(archive), str(provider)],
                                capture_output=True, text=True, timeout=10, env=CHILD_ENV,
                                cwd=str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "reader excluded swap"
    assert (provider / "generation").read_text() == "old"
    assert not list(tmp_path.glob(".cn_data_staging_*"))
    released = load_update()
    setattr(released, "_validate_provider", lambda *args: None)
    with within(30):
        released._extract_and_swap(archive, provider)
    assert (provider / "generation").read_text() == "new"
    assert (tmp_path / ".cn_data_prev/generation").read_text() == "old"


@pytest.mark.parametrize("fault", ["same-size-corruption", "wrong-size", "wrong-tag", "missing-digest"])
def test_release_manifest_rejects_wrong_archive_identity(tmp_path, monkeypatch, fault):
    import hashlib

    update = load_update()
    body = b"actual archive bytes"
    manifest = {
        "release_tag": "2026-11-24", "target_trade_date": "2026-11-24",
        "archive_size_bytes": len(body),
        "archive_sha256": "sha256:" + hashlib.sha256(body).hexdigest(),
    }
    if fault == "same-size-corruption":
        body = b"X" + body[1:]
    elif fault == "wrong-size":
        manifest["archive_size_bytes"] += 1
    elif fault == "wrong-tag":
        manifest["release_tag"] = "2026-11-23"
    else:
        del manifest["archive_sha256"]

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return manifest

        def close(self):
            pass

    monkeypatch.setattr(update.requests, "get", lambda *a, **k: Response())

    def download(url, dest):
        path = dest / update.ASSET_NAME
        path.write_bytes(body)
        return path

    monkeypatch.setattr(update, "_download_tarball", download)
    monkeypatch.setattr(update, "_latest_release_tag", lambda repo: "2026-11-24")
    calls = []
    monkeypatch.setattr(update, "_extract_and_swap", lambda *a, **k: calls.append(a))
    with pytest.raises(RuntimeError, match="release manifest|release archive identity"):
        update.bootstrap(tmp_path / "cn_data")
    assert calls == []


def test_replaced_lock_file_is_refused(tmp_path, monkeypatch):
    from ashare_lab.data import provider_lock as locking

    provider = tmp_path / "cn_data"
    provider.mkdir()
    lock_path = tmp_path / ".cn_data.lock"
    real_stat = locking.os.stat

    class Replaced:
        st_dev = 0
        st_ino = 0

    def fake_stat(path, *args, **kwargs):
        if str(path) == str(lock_path):
            # A different inode than the descriptor holds: the path was replaced.
            Replaced.st_dev = real_stat(path, *args, **kwargs).st_dev
            Replaced.st_ino = real_stat(path, *args, **kwargs).st_ino + 1
            return Replaced()
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(locking.os, "stat", fake_stat)
    with pytest.raises(RuntimeError, match="replaced while being acquired"):
        with locking.provider_lock(provider, exclusive=True):
            pass



def test_bin_directory_does_not_satisfy_the_feature_guard(tmp_path, monkeypatch):
    update = load_update()
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    provider = tmp_path / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars/day.txt").write_text("2026-11-24\n", encoding="utf-8")
    (provider / "instruments").mkdir()
    (provider / "instruments/all.txt").write_text("SH600000\t2026-11-24\t2026-11-24\n", encoding="utf-8")
    # A directory whose name ends in .bin is not readable feature data.
    (provider / "features/sh600000/close.day.bin").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="feature files are missing"):
        update._validate_provider(provider, "2026-11-24")


def test_boolean_schema_is_not_accepted_as_ready_state(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("g0", encoding="utf-8")
    state = {
        "schema": True, "provider": str(provider), "phase": "ready",
        "current": update._directory_id(provider), "previous": None,
    }
    record = tmp_path / ".cn_data_swap.json"
    record.write_text(json.dumps(state), encoding="utf-8")
    record.chmod(0o600)
    with pytest.raises(update.ProviderStateError, match="unresolved|invalid"):
        ready_state(update, provider)


def test_pipeline_refuses_fallback_writes_after_a_state_refusal(tmp_path, monkeypatch):
    from datetime import date
    from types import SimpleNamespace as Namespace

    from ashare_lab.data import update as update_module
    from ashare_lab.paper import pipeline

    def refuse(*args, **kwargs):
        raise update_module.ProviderStateError("unresolved provider state; recovery required")

    recorded, closed, calls = [], [], []
    monkeypatch.setattr(update_module, "daily_refresh", refuse)
    monkeypatch.setattr(pipeline, "_try_baostock_fallback", lambda *a, **k: calls.append(a) or -1)
    monkeypatch.setattr(pipeline, "record_run", lambda conn, trade_date, status: recorded.append(status))
    monkeypatch.setattr(pipeline, "_close_pipeline_run", lambda ctx, status, detail: closed.append(status))
    conn = SimpleNamespace(commit=lambda: None)
    ctx = Namespace(steps=set(), trade_date=date.today().isoformat(), conn=conn)
    assert pipeline._step3_data_update(ctx) == 2
    assert calls == []
    assert recorded == ["error"] and closed == ["error"]


def test_provider_replaced_by_a_link_before_publish_is_refused(tmp_path, monkeypatch):
    update = load_update()
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("g0", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "sentinel").write_text("keep", encoding="utf-8")
    archive = tmp_path / "release.tar"
    make_archive(archive, "g1", False)
    real_read = update._read_swap_state

    def read_then_swap_link(uri, *, adopt=True):
        state, adopt_previous, stale = real_read(uri, adopt=adopt)
        # Simulate a rename race: the checked directory becomes a link to another tree.
        (tmp_path / "moved").mkdir()
        uri.rename(tmp_path / "moved/cn_data")
        uri.symlink_to(elsewhere, target_is_directory=True)
        return state, adopt_previous, stale

    monkeypatch.setattr(update, "_read_swap_state", read_then_swap_link)
    with pytest.raises(update.ProviderStateError, match="cannot be a link"):
        update._extract_and_swap(archive, provider)
    assert provider.is_symlink()
    assert (elsewhere / "sentinel").read_text() == "keep"
    assert not (tmp_path / ".cn_data_swap.json").exists()
    assert not list(tmp_path.glob(".cn_data_staging_*"))


def test_previous_replaced_after_state_read_is_refused(tmp_path, monkeypatch):
    update, provider, archive = prepared(tmp_path, monkeypatch)
    real_read = update._read_swap_state
    stable = tmp_path / ".cn_data_prev"

    def read_then_replace(uri, *, adopt=True):
        state, adopt_previous, stale = real_read(uri, adopt=adopt)
        stable.rename(tmp_path / "moved-prev")
        stable.mkdir()
        (stable / "generation").write_text("impostor", encoding="utf-8")
        return state, adopt_previous, stale

    monkeypatch.setattr(update, "_read_swap_state", read_then_replace)
    with pytest.raises(update.ProviderStateError, match="previous generation identity changed"):
        update._extract_and_swap(archive, provider)
    assert (tmp_path / "moved-prev/generation").read_text(encoding="utf-8") == "g0"


def test_cleanup_failure_does_not_mask_the_original_error(tmp_path, monkeypatch):
    update = load_update()
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stderr="qlib broke"))
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("g0", encoding="utf-8")
    archive = tmp_path / "release.tar"
    make_archive(archive, "g1", False)

    def cleanup_boom(path, identity):
        raise RuntimeError("cleanup blew up")

    monkeypatch.setattr(update, "_remove_owned_directory", cleanup_boom)
    with pytest.raises(RuntimeError, match="Qlib provider readability"):
        update._extract_and_swap(archive, provider)


def test_local_refusals_use_the_provider_state_error_type(tmp_path, monkeypatch):
    update, provider, archive = prepared(tmp_path, monkeypatch)
    with pytest.raises(update.ProviderStateError):
        update._validate_provider(tmp_path / "empty-provider", None)

    _patch_shutil(monkeypatch, update, disk_usage=lambda path: SimpleNamespace(free=0))
    with pytest.raises(update.ProviderStateError, match="insufficient space"):
        update._extract_and_swap(archive, provider)

    # Re-set the stubs instead of undo(): undo() would also drop prepared()'s stub.
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    import contextlib as _contextlib

    @_contextlib.contextmanager
    def busy(uri, exclusive):
        raise update.ProviderBusy("held by another writer")
        yield  # pragma: no cover

    monkeypatch.setattr(update, "provider_lock", busy)
    with pytest.raises(update.ProviderStateError, match="refusing another writer"):
        update._extract_and_swap(archive, provider)


def test_unknown_refresh_failure_never_uses_the_in_place_fallback(tmp_path, monkeypatch):
    from datetime import date
    from types import SimpleNamespace as Namespace

    from ashare_lab.data import update as update_module
    from ashare_lab.paper import pipeline

    def explode(*args, **kwargs):
        raise ValueError("calendar line is not a date")

    recorded, closed, calls = [], [], []
    monkeypatch.setattr(update_module, "daily_refresh", explode)
    monkeypatch.setattr(pipeline, "_try_baostock_fallback", lambda *a, **k: calls.append(a) or 0)
    monkeypatch.setattr(pipeline, "record_run", lambda conn, trade_date, status: recorded.append(status))
    monkeypatch.setattr(pipeline, "_close_pipeline_run", lambda ctx, status, detail: closed.append(status))
    ctx = Namespace(steps=set(), trade_date=date.today().isoformat(), conn=SimpleNamespace(commit=lambda: None))
    assert pipeline._step3_data_update(ctx) == 2
    assert calls == [] and recorded == ["error"]
    assert closed == ["error"]


def test_invalid_calendar_day_is_a_state_refusal(tmp_path, monkeypatch):
    update = load_update()
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    provider = tmp_path / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars/day.txt").write_text("2026-13-40\n", encoding="utf-8")
    (provider / "instruments").mkdir()
    (provider / "instruments/all.txt").write_text("SH600000\t2026-11-24\t2026-11-24\n", encoding="utf-8")
    with pytest.raises(update.ProviderStateError, match="calendar is malformed"):
        update._validate_provider(provider, None)


def test_release_404_is_not_a_transient_failure(monkeypatch):
    from datetime import date
    from types import SimpleNamespace as Namespace

    import requests

    from ashare_lab.data import update as update_module
    from ashare_lab.paper import pipeline

    response = requests.Response()
    response.status_code = 404

    def not_found(*args, **kwargs):
        raise requests.HTTPError("404 release not found", response=response)

    recorded, closed, calls = [], [], []
    monkeypatch.setattr(update_module, "daily_refresh", not_found)
    monkeypatch.setattr(pipeline, "_try_baostock_fallback", lambda *a, **k: calls.append(a) or 0)
    monkeypatch.setattr(pipeline, "record_run", lambda conn, trade_date, status: recorded.append(status))
    monkeypatch.setattr(pipeline, "_close_pipeline_run", lambda ctx, status, detail: closed.append(status))
    ctx = Namespace(steps=set(), trade_date=date.today().isoformat(), conn=SimpleNamespace(commit=lambda: None))
    assert pipeline._step3_data_update(ctx) == 2
    assert calls == [] and recorded == ["error"] and closed == ["error"]


def test_smoke_script_reports_disagreement_without_an_undefined_name(tmp_path, monkeypatch):
    update = load_update()
    provider = tmp_path / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars/day.txt").write_text("2026-11-24\n", encoding="utf-8")

    import sys as _sys
    import types as _types

    config = _types.ModuleType("qlib.config")
    config.C = _types.SimpleNamespace(set=lambda **kwargs: None)
    storage_module = _types.ModuleType("qlib.data.storage.file_storage")

    class Storage:
        def __init__(self, **kwargs):
            self.data = ["2026-11-23"]

    storage_module.FileCalendarStorage = Storage
    fake = {"qlib": _types.ModuleType("qlib"), "qlib.config": config,
            "qlib.data": _types.ModuleType("qlib.data"),
            "qlib.data.storage": _types.ModuleType("qlib.data.storage"),
            "qlib.data.storage.file_storage": storage_module}
    for name, module in fake.items():
        monkeypatch.setitem(_sys.modules, name, module)
    monkeypatch.setattr(_sys, "argv", ["smoke", str(provider), "2026-11-24"])
    with pytest.raises(RuntimeError, match="disagrees"):
        exec(update._PROVIDER_SMOKE, {"__name__": "__smoke__"})


def test_nested_lock_rejects_a_file_replaced_while_held(tmp_path):
    from ashare_lab.data.provider_lock import provider_lock

    provider = tmp_path / "cn_data"
    provider.mkdir()
    lock_path = tmp_path / ".cn_data.lock"
    with provider_lock(provider, exclusive=True):
        replacement = tmp_path / "replacement"
        lock_path.rename(replacement)
        lock_path.write_text("", encoding="utf-8")
        with pytest.raises(RuntimeError, match="replaced while held"):
            with provider_lock(provider, exclusive=True):
                pass


def test_previous_layout_is_adopted_once(tmp_path):
    update = load_update()
    parent = tmp_path
    provider = parent / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    legacy = parent / "cn_data_prev"
    _provider_shaped(legacy)
    state = ready_state(update, provider)
    assert state["previous"] == update._directory_id(parent / ".cn_data_prev")
    assert not legacy.exists()
    assert (parent / ".cn_data_prev/generation").read_text(encoding="utf-8") == "legacy-previous"


def test_interrupted_state_write_temp_file_is_reclaimed(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    record = _write_record(tmp_path, provider, phase="ready", update=update)
    temp = tmp_path / (record.name + "." + "a" * 32)
    temp.write_text("{", encoding="utf-8")
    temp.chmod(0o600)
    state = ready_state(update, provider)
    assert state["phase"] == "ready"
    assert not temp.exists()


@pytest.mark.parametrize("status", [429, 500, 503])
def test_server_side_http_errors_use_the_transient_fallback(monkeypatch, status):
    from datetime import date
    from types import SimpleNamespace as Namespace

    import requests

    from ashare_lab.data import update as update_module
    from ashare_lab.paper import pipeline

    response = requests.Response()
    response.status_code = status

    def server_error(*args, **kwargs):
        raise requests.HTTPError(f"{status} upstream", response=response)

    calls = []
    monkeypatch.setattr(update_module, "daily_refresh", server_error)
    monkeypatch.setattr(pipeline, "_try_baostock_fallback", lambda *a, **k: calls.append(a) or 0)
    ctx = Namespace(steps=set(), trade_date=date.today().isoformat(), conn=SimpleNamespace(commit=lambda: None))
    assert pipeline._step3_data_update(ctx) == -1
    assert calls


def test_in_place_writes_refuse_a_pending_swap(tmp_path):
    update = load_update()
    from ashare_lab.data.fallback import _dump_bin_update

    provider = tmp_path / "cn_data"
    (provider / "features").mkdir(parents=True)
    _write_record(tmp_path, provider, phase="pending", update=update)
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    (csv_dir / "SH600000.csv").write_text("date,open,high,low,close,volume\n2026-11-25,1,1,1,1,1\n", encoding="utf-8")
    from ashare_lab.data.update import ProviderStateError

    with pytest.raises(ProviderStateError, match="pending|unresolved provider state"):
        _dump_bin_update(csv_dir, provider)
    assert list((provider / "features").iterdir()) == []


def test_write_guard_resolves_a_symlinked_parent(tmp_path):
    update = load_update()
    from ashare_lab.data.update import provider_write_guard

    real = tmp_path / "real"
    provider = real / "cn_data"
    provider.mkdir(parents=True)
    (provider / "generation").write_text("live", encoding="utf-8")
    record = real / ".cn_data_swap.json"
    record.write_text('{"schema": 1, "provider": "%s", "phase": "ready", "current": %s, "previous": null}\n'
                      % (provider, update._directory_id(provider)), encoding="utf-8")
    record.chmod(0o600)
    link = tmp_path / "link"
    link.symlink_to(real)
    with provider_write_guard(link / "cn_data") as guarded:
        assert guarded == provider
        (guarded / "written").write_text("ok", encoding="utf-8")
    assert (provider / "written").read_text(encoding="utf-8") == "ok"


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="fork is POSIX-only")
def test_fork_inside_a_session_keeps_the_lock(tmp_path):
    import os as _os

    import ashare_lab.data.provider_lock as lock_module

    provider = tmp_path / "cn_data"
    provider.mkdir()
    marker = tmp_path / "child-acquired"
    with lock_module.provider_lock(provider, exclusive=True):
        pid = _os.fork()
        if pid == 0:
            try:
                with lock_module.provider_lock(provider, exclusive=True, timeout=0.5):
                    marker.write_text("ok", encoding="utf-8")
            except BaseException as exc:  # surface child failures in the parent's assert
                (tmp_path / "child-error").write_text(repr(exc), encoding="utf-8")
            finally:
                _os._exit(0)
        _os.waitpid(pid, 0)
    error = tmp_path / "child-error"
    assert not error.exists(), error.read_text(encoding="utf-8") if error.exists() else ""
    assert marker.read_text(encoding="utf-8") == "ok"


def test_foreign_thread_owner_is_refused(tmp_path):
    import ashare_lab.data.provider_lock as lock_module

    provider = tmp_path / "cn_data"
    provider.mkdir()
    with lock_module.provider_lock(provider, exclusive=True):
        key = (__import__("threading").get_ident(),
               str(lock_module.provider_path(provider).parent / f".{provider.name}.lock"))
        fd, writing, _owner = lock_module._held[key]
        lock_module._held[key] = (fd, writing, object())
        with pytest.raises(RuntimeError, match="another thread"):
            with lock_module.provider_lock(provider, exclusive=True):
                pass


def test_content_decoding_failure_uses_the_fallback(monkeypatch):
    from datetime import date
    from types import SimpleNamespace as Namespace

    import requests

    from ashare_lab.data import update as update_module
    from ashare_lab.paper import pipeline

    def broken_body(*args, **kwargs):
        raise requests.exceptions.ContentDecodingError("truncated body")

    calls = []
    monkeypatch.setattr(update_module, "daily_refresh", broken_body)
    monkeypatch.setattr(pipeline, "_try_baostock_fallback", lambda *a, **k: calls.append(a) or 0)
    ctx = Namespace(steps=set(), trade_date=date.today().isoformat(), conn=SimpleNamespace(commit=lambda: None))
    assert pipeline._step3_data_update(ctx) == -1
    assert calls


def test_adoption_persists_the_record_it_creates(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    legacy = tmp_path / "cn_data_prev"
    _provider_shaped(legacy)
    first = ready_state(update, provider)
    assert (tmp_path / ".cn_data_swap.json").exists()
    second = ready_state(update, provider)
    assert second == first


def test_pending_record_blocks_legacy_rename(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    legacy = tmp_path / "cn_data_prev"
    legacy.mkdir()
    pending = tmp_path / ".cn_data_swap.json"
    pending.write_text(
        '{"schema": 1, "provider": "%s", "phase": "pending", "current": %s, "previous": null}\n'
        % (provider, update._directory_id(provider)), encoding="utf-8")
    pending.chmod(0o600)
    with pytest.raises(update.ProviderStateError):
        ready_state(update, provider)
    assert legacy.exists()


def test_backfill_calendar_rewrite_honours_a_pending_swap(tmp_path, monkeypatch):
    update = load_update()
    from ashare_lab.data import fallback
    from ashare_lab.data.update import ProviderStateError as InstalledStateError

    provider = tmp_path / "cn_data"
    calendar = provider / "calendars" / "day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2026-11-24\n2026-11-25\n", encoding="utf-8")
    pending = tmp_path / ".cn_data_swap.json"
    pending.write_text(
        '{"schema": 1, "provider": "%s", "phase": "pending", "current": %s, "previous": null}\n'
        % (provider, update._directory_id(provider)), encoding="utf-8")
    pending.chmod(0o600)
    from datetime import date as _date

    monkeypatch.setattr(fallback, "find_missing_dates", lambda *a, **k: [])
    with pytest.raises(InstalledStateError, match="pending|unresolved provider state"):
        fallback.backfill_missing_dates(_date(2026, 11, 24), _date(2026, 11, 25), provider)
    assert calendar.read_text(encoding="utf-8") == "2026-11-24\n2026-11-25\n"


def test_guard_refuses_a_symlinked_leaf(tmp_path):
    from ashare_lab.data.update import ProviderStateError, provider_write_guard

    target = tmp_path / "real_cn_data"
    target.mkdir()
    link = tmp_path / "cn_data"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ProviderStateError, match="cannot be a link"):
        with provider_write_guard(link):
            pass


def test_handshake_reset_is_transient(tmp_path, monkeypatch):
    from datetime import date
    from types import SimpleNamespace as Namespace

    import requests

    from ashare_lab.data import update as update_module
    from ashare_lab.paper import pipeline

    def reset(*args, **kwargs):
        raise requests.exceptions.SSLError("connection reset during handshake")

    calls = []
    monkeypatch.setattr(update_module, "daily_refresh", reset)
    monkeypatch.setattr(pipeline, "_try_baostock_fallback", lambda *a, **k: calls.append(a) or 0)
    ctx = Namespace(steps=set(), trade_date=date.today().isoformat(), conn=SimpleNamespace(commit=lambda: None))
    assert pipeline._step3_data_update(ctx) == -1
    assert calls


def test_certificate_failure_is_not_transient(monkeypatch):
    from datetime import date
    from types import SimpleNamespace as Namespace

    import requests

    from ashare_lab.data import update as update_module
    from ashare_lab.paper import pipeline

    def bad_cert(*args, **kwargs):
        import ssl
        raise requests.exceptions.SSLError(ssl.SSLCertVerificationError(1, "certificate verify failed"))

    calls, recorded = [], []
    monkeypatch.setattr(update_module, "daily_refresh", bad_cert)
    monkeypatch.setattr(pipeline, "_try_baostock_fallback", lambda *a, **k: calls.append(a) or 0)
    closed = []
    monkeypatch.setattr(pipeline, "record_run", lambda conn, trade_date, status: recorded.append(status))
    monkeypatch.setattr(pipeline, "_close_pipeline_run",
                        lambda ctx, status, detail: closed.append(status))
    ctx = Namespace(steps=set(), trade_date=date.today().isoformat(), conn=SimpleNamespace(commit=lambda: None))
    assert pipeline._step3_data_update(ctx) == 2
    assert calls == [] and recorded == ["error"]
    assert closed == ["error"]


def test_closed_lock_descriptor_is_reported(tmp_path, monkeypatch):
    import ashare_lab.data.provider_lock as lock_module

    provider = tmp_path / "cn_data"
    provider.mkdir()

    def closed(fd):
        raise OSError(9, "Bad file descriptor")

    with lock_module.provider_lock(provider, exclusive=True):
        monkeypatch.setattr(lock_module, "_fstat", closed)
        with pytest.raises(RuntimeError, match="closed"):
            with lock_module.provider_lock(provider, exclusive=True):
                pass


def test_state_record_is_owner_only(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    legacy = tmp_path / "cn_data_prev"
    (legacy / "calendars").mkdir(parents=True)
    (legacy / "calendars/day.txt").write_text("2026-11-25\n", encoding="utf-8")
    (legacy / "features").mkdir()
    ready_state(update, provider)
    record = tmp_path / ".cn_data_swap.json"
    assert record.stat().st_mode & 0o077 == 0


def test_legacy_directory_without_provider_shape_is_left_alone(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    stray = tmp_path / "cn_data_prev"
    stray.mkdir()
    (stray / "private").write_text("do not delete", encoding="utf-8")
    # A directory that only shares the name is not adopted and not removed; the
    # state reader refuses rather than guessing what it is.
    with pytest.raises(update.ProviderStateError):
        ready_state(update, provider)
    assert stray.exists() and (stray / "private").exists()


def test_state_record_symlink_is_refused(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    record = tmp_path / ".cn_data_swap.json"
    target = tmp_path / "elsewhere.json"
    target.write_text("{}", encoding="utf-8")
    record.symlink_to(target)
    with pytest.raises(update.ProviderStateError, match="cannot be a link|owned regular file"):
        ready_state(update, provider)


def test_lock_timeout_must_be_finite(tmp_path):
    import math

    from ashare_lab.data import provider_lock

    with pytest.raises(ValueError, match="finite and non-negative"):
        with provider_lock.provider_lock(tmp_path / "cn_data", exclusive=True,
                                         timeout=math.inf):
            pass


def test_fork_drops_other_threads_sessions(tmp_path):

    from ashare_lab.data import provider_lock as lockmod

    provider = tmp_path / "cn_data"
    provider.mkdir()
    other_ready, release = threading.Event(), threading.Event()
    observed = {}

    def other_thread():
        with lockmod.provider_lock(provider, exclusive=True, timeout=5):
            other_ready.set()
            release.wait(10)

    worker = threading.Thread(target=other_thread)
    worker.start()
    with within(20):
        assert other_ready.wait(5)

    read_fd, write_fd = os.pipe()
    child = os.fork()
    if child == 0:
        try:
            os.close(read_fd)
            os.write(write_fd, b"1" if not lockmod._held and not lockmod._fds else b"0")
            os.close(write_fd)
        finally:
            os._exit(0)
    os.close(write_fd)
    try:
        os.waitpid(child, 0)
        observed["child"] = os.read(read_fd, 1)
    finally:
        os.close(read_fd)
        release.set()
        worker.join(10)

    assert observed["child"] == b"1"


def test_adopted_predecessor_survives_a_swap_without_a_live_generation(tmp_path, monkeypatch):
    update = load_update()
    monkeypatch.setattr(update.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=0))
    provider = tmp_path / "cn_data"
    legacy = tmp_path / "cn_data_prev"
    _provider_shaped(legacy, marker="adopted-history")
    archive = tmp_path / "release.tar"
    make_archive(archive, "g1", False)

    update._extract_and_swap(archive, provider)

    stable = tmp_path / ".cn_data_prev"
    assert stable.exists()
    assert (stable / "generation").read_text(encoding="utf-8") == "adopted-history"
    record = json.loads((tmp_path / ".cn_data_swap.json").read_text(encoding="utf-8"))
    assert record["previous"] == update._directory_id(stable)


def test_guard_refuses_a_provider_that_is_not_installed(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    with pytest.raises(update.ProviderStateError, match="not installed"):
        with update.provider_write_guard(provider):
            pytest.fail("guard yielded for a missing provider")


def test_refusal_does_not_move_the_legacy_predecessor(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    legacy = tmp_path / "cn_data_prev"
    _provider_shaped(legacy, marker="keep-me")
    stray = tmp_path / ".cn_data_staging_999_deadbeef0011"
    stray.mkdir()

    with pytest.raises(update.ProviderStateError, match="unresolved provider artifact"):
        ready_state(update, provider)

    assert (legacy / "generation").read_text(encoding="utf-8") == "keep-me"
    assert not (tmp_path / ".cn_data_prev").exists()
    assert not (tmp_path / ".cn_data_swap.json").exists()


def test_certificate_failure_wrapped_in_a_proxy_error_is_not_transient(monkeypatch):
    from datetime import date
    from types import SimpleNamespace as Namespace

    import ssl

    import requests

    from ashare_lab.data import update as update_module
    from ashare_lab.paper import pipeline

    def bad_proxy(*args, **kwargs):
        inner = requests.exceptions.SSLError(ssl.SSLCertVerificationError(1, "verify failed"))
        raise requests.exceptions.ProxyError("proxy rejected the tunnel", inner)

    calls, recorded, closed = [], [], []
    monkeypatch.setattr(update_module, "daily_refresh", bad_proxy)
    monkeypatch.setattr(pipeline, "_try_baostock_fallback", lambda *a, **k: calls.append(0) or 0)
    monkeypatch.setattr(pipeline, "record_run",
                        lambda conn, trade_date, status: recorded.append(status))
    monkeypatch.setattr(pipeline, "_close_pipeline_run",
                        lambda ctx, status, detail: closed.append(status))
    ctx = Namespace(steps=set(), trade_date=date.today().isoformat(),
                    conn=SimpleNamespace(commit=lambda: None))
    assert pipeline._step3_data_update(ctx) == 2
    assert calls == []
    assert recorded == ["error"]
    assert closed == ["error"]



def test_daily_refresh_refuses_to_read_over_a_pending_record(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "calendars").mkdir()
    (provider / "calendars/day.txt").write_text("2999-01-01\n", encoding="utf-8")
    _write_record(tmp_path, provider, phase="pending", update=update)
    with pytest.raises(update.ProviderStateError, match="unresolved provider state"):
        update._read_calendar_last_date(provider)


def test_adoption_record_failure_undoes_the_rename(tmp_path, monkeypatch):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    legacy = tmp_path / "cn_data_prev"
    _provider_shaped(legacy, marker="adopted-history")

    def no_space(path, state):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(update, "_write_swap_state", no_space)
    with pytest.raises(OSError):
        ready_state(update, provider)

    assert (legacy / "generation").read_text(encoding="utf-8") == "adopted-history"
    assert not (tmp_path / ".cn_data_prev").exists()
    assert not (tmp_path / ".cn_data_swap.json").exists()


def test_no_space_refusal_keeps_the_legacy_name_untouched(tmp_path, monkeypatch):
    update = load_update()
    monkeypatch.setattr(update.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=0))
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    legacy = tmp_path / "cn_data_prev"
    _provider_shaped(legacy, marker="adopted-history")
    archive = tmp_path / "release.tar"
    make_archive(archive, "g1", False)
    _patch_shutil(monkeypatch, update, disk_usage=
                        lambda path: SimpleNamespace(free=1024))

    with pytest.raises(update.ProviderStateError, match="insufficient space"):
        update._extract_and_swap(archive, provider)

    assert (legacy / "generation").read_text(encoding="utf-8") == "adopted-history"
    assert not (tmp_path / ".cn_data_prev").exists()
    assert not (tmp_path / ".cn_data_swap.json").exists()


def test_calendar_read_accepts_a_symlinked_parent(tmp_path):
    update = load_update()
    real = tmp_path / "real"
    real.mkdir()
    provider = real / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars/day.txt").write_text("2026-11-25\n", encoding="utf-8")
    _write_record(real, provider, update=update)
    alias = tmp_path / "alias"
    alias.symlink_to(real)
    assert update._read_calendar_last_date(alias / "cn_data") == "2026-11-25"


def test_publish_failure_over_an_empty_occupant_keeps_pending_state(tmp_path, monkeypatch):
    update = load_update()
    monkeypatch.setattr(update.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=0))
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    archive = tmp_path / "release.tar"
    make_archive(archive, "g1", False)
    real_validate = update._validate_provider
    calls = {"n": 0}

    def validate(path, expected=None):
        real_validate(path, expected)
        calls["n"] += 1
        if calls["n"] == 2:
            Path(path).rename(path.parent / "published-aside")
            Path(path).mkdir()
            raise update.ProviderStateError("publish failed")

    monkeypatch.setattr(update, "_validate_provider", validate)
    with pytest.raises(update.ProviderStateError, match="publish failed"):
        update._extract_and_swap(archive, provider)

    record = json.loads((tmp_path / ".cn_data_swap.json").read_text(encoding="utf-8"))
    assert record["phase"] == "pending"
    assert provider.exists() and not any(provider.iterdir())


def test_guard_refuses_when_the_provider_is_replaced_after_the_state_read(tmp_path, monkeypatch):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    ready_state(update, provider)
    real_read = update._read_swap_state

    def swap_after_read(path, *, adopt=True):
        state, adopt_previous, stale = real_read(path, adopt=adopt)
        path.rename(tmp_path / "moved-away")
        path.mkdir()
        return state, adopt_previous, stale

    monkeypatch.setattr(update, "_read_swap_state", swap_after_read)
    with pytest.raises(update.ProviderStateError, match="identity changed"):
        with update.provider_write_guard(provider):
            pytest.fail("guard yielded after the provider changed identity")


def test_hard_linked_lock_file_is_refused(tmp_path):
    from ashare_lab.data import provider_lock

    provider = tmp_path / "cn_data"
    provider.mkdir()
    lock = tmp_path / ".cn_data.lock"
    lock.write_text("", encoding="utf-8")
    lock.chmod(0o600)
    os.link(lock, tmp_path / "second-name")
    with pytest.raises(RuntimeError, match="one link"):
        with provider_lock.provider_lock(provider, exclusive=True, timeout=0):
            pass


def test_certificate_error_only_in_the_cause_chain_is_not_transient(monkeypatch):
    from datetime import date
    from types import SimpleNamespace as Namespace

    import ssl

    import requests

    from ashare_lab.data import update as update_module
    from ashare_lab.paper import pipeline

    def bad_tunnel(*args, **kwargs):
        error = requests.exceptions.ConnectionError("tunnel failed")
        error.__cause__ = ssl.SSLCertVerificationError(1, "certificate verify failed")
        raise error

    calls = []
    monkeypatch.setattr(update_module, "daily_refresh", bad_tunnel)
    monkeypatch.setattr(pipeline, "_try_baostock_fallback", lambda *a, **k: calls.append(a) or 0)
    recorded, closed = [], []
    monkeypatch.setattr(pipeline, "record_run", lambda conn, trade_date, status: recorded.append(status))
    monkeypatch.setattr(pipeline, "_close_pipeline_run",
                        lambda ctx, status, detail: closed.append(status))
    ctx = Namespace(steps=set(), trade_date=date.today().isoformat(),
                    conn=SimpleNamespace(commit=lambda: None))
    assert pipeline._step3_data_update(ctx) == 2
    assert calls == []
    assert recorded == ["error"]
    assert closed == ["error"]


def test_fork_closes_a_descriptor_that_was_opened_but_not_registered(tmp_path):
    from ashare_lab.data import provider_lock as lockmod

    read_fd, write_fd = os.pipe()
    report_r, report_w = os.pipe()
    lockmod._fds.add(read_fd)  # simulates the window between open and flock
    child = os.fork()
    if child == 0:
        try:
            os.close(write_fd)
            os.close(report_r)
            try:
                os.fstat(read_fd)
                os.write(report_w, b"kept")
            except OSError:
                os.write(report_w, b"closed")
            os.close(report_w)
        finally:
            os._exit(0)
    os.close(write_fd)
    os.close(report_w)
    try:
        os.waitpid(child, 0)
        observed = os.read(report_r, 16)
    finally:
        os.close(report_r)
        lockmod._fds.discard(read_fd)
        os.close(read_fd)
    assert observed == b"closed"


def test_lock_cli_maps_child_exit_status(monkeypatch, tmp_path):
    import types

    meta = importlib.import_module("ashare_lab.data.provider_lock")
    monkeypatch.setattr(meta, "provider_path", lambda value=None: tmp_path / "cn_data")

    @contextlib.contextmanager
    def fake_lock(*args, **kwargs):
        yield 7

    monkeypatch.setattr(meta, "provider_lock", fake_lock)
    results = iter([types.SimpleNamespace(returncode=0),
                    types.SimpleNamespace(returncode=-9)])
    monkeypatch.setattr(meta.subprocess, "run", lambda *a, **k: next(results))

    monkeypatch.setattr(sys, "argv", ["provider_lock", "--provider-uri", str(tmp_path), "--", "true"])
    assert meta.main() == 0
    assert meta.main() == 137


def test_lock_cli_exits_75_when_the_lock_is_busy(monkeypatch, tmp_path):
    import importlib

    meta = importlib.import_module("ashare_lab.data.provider_lock")
    monkeypatch.setattr(meta, "provider_path", lambda value=None: tmp_path / "cn_data")

    @contextlib.contextmanager
    def busy(*args, **kwargs):
        raise meta.ProviderBusy("provider busy")
        yield 1

    monkeypatch.setattr(meta, "provider_lock", busy)
    monkeypatch.setattr(sys, "argv", ["provider_lock", "--", "true"])
    with pytest.raises(SystemExit) as excinfo:
        meta.main()
    assert excinfo.value.code == 75


def test_lock_cli_requires_a_command(monkeypatch):
    import importlib

    meta = importlib.import_module("ashare_lab.data.provider_lock")
    monkeypatch.setattr(sys, "argv", ["provider_lock", "--provider-uri", "/x"])
    with pytest.raises(SystemExit) as excinfo:
        meta.main()
    assert excinfo.value.code == 2


def test_nested_read_session_cannot_upgrade_to_exclusive(tmp_path):
    from ashare_lab.data import provider_lock as lockmod

    provider = tmp_path / "cn_data"
    provider.mkdir()
    with lockmod.provider_lock(provider, exclusive=False, timeout=5):
        with pytest.raises(RuntimeError, match="cannot upgrade"):
            with lockmod.provider_lock(provider, exclusive=True, timeout=5):
                pytest.fail("upgrade was allowed")


@pytest.mark.parametrize("exc", [
    __import__("requests").exceptions.ConnectionError("reset"),
    __import__("requests").exceptions.Timeout("slow"),
    __import__("requests").exceptions.ChunkedEncodingError("truncated"),
    __import__("requests").exceptions.RetryError("gave up"),
    __import__("requests").exceptions.JSONDecodeError("bad", "", 0),
])


def test_download_failures_stay_transient(exc):
    from ashare_lab.paper import pipeline

    assert pipeline._transient_download_failure(exc) is True


@pytest.mark.parametrize("name", ["", ".", ".."])
def test_relative_leaf_is_refused_before_any_write(tmp_path, name):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    target = Path(name) if name else Path("")
    with pytest.raises(update.ProviderStateError, match="relative reference"):
        ready_state(update, target)
    with pytest.raises(update.ProviderStateError, match="relative reference"):
        with update.provider_write_guard(target):
            pytest.fail("guard yielded for a relative leaf")


def test_release_entry_verifies_identity_before_swapping(tmp_path, monkeypatch):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    archive = tmp_path / "release.tar"
    make_archive(archive, "g1", False)
    swapped = []
    real_swap = update._extract_and_swap

    def spy_swap(*args, **kwargs):
        swapped.append(args)
        return real_swap(*args, **kwargs)

    def refuse_identity(*args, **kwargs):
        raise RuntimeError("identity rejected")

    monkeypatch.setattr(update, "_extract_and_swap", spy_swap)
    monkeypatch.setattr(update, "_verify_archive_identity", refuse_identity)
    monkeypatch.setattr(update, "_latest_release_tag", lambda repo=None: "2026-11-25")
    monkeypatch.setattr(update, "_release_manifest", lambda repo, tag: {
        "release_tag": tag, "archive_size_bytes": 1,
        "archive_sha256": "sha256:" + "0" * 64, "target_trade_date": tag})
    monkeypatch.setattr(update, "_download_url", lambda repo, tag: "https://example.invalid/x")
    def download(url, dest):
        tarball = Path(dest) / "a.tar"
        tarball.write_bytes(b"x")
        return tarball

    monkeypatch.setattr(update, "_download_tarball", download)
    with pytest.raises(RuntimeError, match="identity rejected"):
        update.bootstrap(provider)
    assert swapped == []


def test_provider_path_never_falls_back_to_the_working_directory(monkeypatch, tmp_path):
    from ashare_lab.data import provider_lock as lockmod

    monkeypatch.setattr(lockmod, "DEFAULT_PROVIDER_URI", tmp_path / "default_cn")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()
    assert lockmod.provider_path(None) == (tmp_path / "default_cn").resolve()
    for value in ("", ".", "./", ".//", "sub/..", "sub/../."):
        with pytest.raises(ValueError, match="working directory"):
            lockmod.provider_path(value)


def test_validation_timeout_is_reported_as_a_refusal(tmp_path, monkeypatch):
    update = load_update()
    provider = tmp_path / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars/day.txt").write_text("2026-11-25\n", encoding="utf-8")
    (provider / "instruments").mkdir()
    (provider / "instruments/all.txt").write_text("SH600000\n", encoding="utf-8")
    (provider / "features").mkdir()
    (provider / "features/x.bin").write_bytes(b"x")

    def slow(*args, **kwargs):
        raise update.subprocess.TimeoutExpired(cmd="python", timeout=60)

    monkeypatch.setattr(update.subprocess, "run", slow)
    with pytest.raises(update.ProviderStateError, match="timed out"):
        update._validate_provider(provider)


def test_calendar_read_does_not_adopt_a_legacy_directory(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    legacy = tmp_path / "cn_data_prev"
    _provider_shaped(legacy, marker="adopted-history")

    # No record yet, so the reader refuses instead of performing the rename the
    # writer would do.
    assert update._read_calendar_last_date(provider) is None
    assert legacy.exists()
    assert not (tmp_path / ".cn_data_prev").exists()


def test_swap_refuses_a_relative_provider_path(tmp_path, monkeypatch):
    update = load_update()
    monkeypatch.setattr(update.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=0))
    archive = tmp_path / "release.tar"
    make_archive(archive, "g1", False)
    before = sorted(p.name for p in tmp_path.iterdir())
    for value in ("", ".", ".."):
        with pytest.raises(update.ProviderStateError, match="relative reference"):
            update._extract_and_swap(archive, Path(value))
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_reader_does_not_delete_a_writers_temporary_record(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    _write_record(tmp_path, provider, update=update)
    temp = tmp_path / (".cn_data_swap.json." + "a" * 32)
    temp.write_text("{}", encoding="utf-8")
    temp.chmod(0o600)

    ready_state(update, provider, adopt=False)
    assert temp.exists()


def test_certificate_failure_while_reading_the_tag_is_not_stale(monkeypatch):
    import ssl

    import requests

    update = load_update()

    def refuse(*args, **kwargs):
        error = requests.exceptions.SSLError(ssl.SSLCertVerificationError(1, "verify failed"))
        raise error

    monkeypatch.setattr(update.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=1, stdout=""))
    monkeypatch.setattr(update.requests, "get", refuse)
    with pytest.raises(update.ProviderStateError, match="TLS verification failed"):
        update._latest_release_tag("owner/repo")


def test_lock_cli_rejects_a_non_finite_timeout(monkeypatch):
    import importlib

    meta = importlib.import_module("ashare_lab.data.provider_lock")
    monkeypatch.setattr(sys, "argv", ["provider_lock", "--timeout", "inf", "--", "true"])
    with pytest.raises(SystemExit) as excinfo:
        meta.main()
    assert excinfo.value.code == 2


def test_lock_cli_strips_the_separator_before_the_command(monkeypatch, tmp_path):
    import importlib
    import types

    meta = importlib.import_module("ashare_lab.data.provider_lock")
    monkeypatch.setattr(meta, "provider_path", lambda value=None: tmp_path / "cn_data")
    seen = []

    @contextlib.contextmanager
    def fake_lock(*args, **kwargs):
        yield 7

    monkeypatch.setattr(meta, "provider_lock", fake_lock)
    monkeypatch.setattr(meta.subprocess, "run",
                        lambda command, **kwargs: (seen.append(command),
                                                   types.SimpleNamespace(returncode=0))[1])
    monkeypatch.setattr(sys, "argv",
                        ["provider_lock", "--provider-uri", str(tmp_path), "--", "echo", "hi"])
    assert meta.main() == 0
    assert seen == [["echo", "hi"]]


def test_reader_entry_preserves_a_writers_temporary_record(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars/day.txt").write_text("2026-11-25\n", encoding="utf-8")
    _write_record(tmp_path, provider, update=update)
    temp = tmp_path / (".cn_data_swap.json." + "b" * 32)
    temp.write_text("{}", encoding="utf-8")
    temp.chmod(0o600)

    assert update._read_calendar_last_date(provider) == "2026-11-25"
    assert temp.exists()


def test_guard_yields_the_normalised_path(tmp_path):
    update = load_update()
    real = tmp_path / "real"
    real.mkdir()
    provider = real / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars/day.txt").write_text("2026-11-25\n", encoding="utf-8")
    ready_state(update, provider)
    alias = tmp_path / "alias"
    alias.symlink_to(real)
    with update.provider_write_guard(alias / "cn_data") as guarded:
        assert guarded == provider


def test_guard_refuses_before_adopting_a_legacy_directory(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    legacy = tmp_path / "cn_data_prev"
    _provider_shaped(legacy, marker="adopted-history")
    with pytest.raises(update.ProviderStateError, match="not installed"):
        with update.provider_write_guard(provider):
            pytest.fail("guard yielded for a missing provider")
    assert legacy.exists()
    assert not (tmp_path / ".cn_data_prev").exists()


def test_adoption_failure_that_landed_the_record_is_cleaned_up(tmp_path, monkeypatch):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    legacy = tmp_path / "cn_data_prev"
    _provider_shaped(legacy, marker="adopted-history")
    real_write = update._write_swap_state

    def write_then_fail(path, state):
        real_write(path, state)
        raise OSError(5, "input/output error")

    monkeypatch.setattr(update, "_write_swap_state", write_then_fail)
    with pytest.raises(OSError):
        ready_state(update, provider)
    assert not (tmp_path / ".cn_data_swap.json").exists()
    assert (legacy / "generation").read_text(encoding="utf-8") == "adopted-history"


@pytest.mark.parametrize("carrier", ["reason", "context"])
def test_certificate_edges_are_recognised_in_the_tag_lookup(monkeypatch, carrier):
    import ssl

    import requests

    update = load_update()
    error = requests.exceptions.SSLError("handshake failed")
    inner = ssl.SSLCertVerificationError(1, "verify failed")
    if carrier == "reason":
        error.reason = inner
    else:
        error.__context__ = inner

    def refuse(*args, **kwargs):
        raise error

    monkeypatch.setattr(update.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=1, stdout=""))
    monkeypatch.setattr(update.requests, "get", refuse)
    with pytest.raises(update.ProviderStateError, match="TLS verification failed"):
        update._latest_release_tag("owner/repo")


def test_daily_refresh_verifies_identity_before_swapping(tmp_path, monkeypatch):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    (provider / "calendars").mkdir()
    (provider / "calendars/day.txt").write_text("2026-11-20\n", encoding="utf-8")
    archive = tmp_path / "release.tar"
    make_archive(archive, "g1", False)
    swapped = []

    def refuse_identity(*args, **kwargs):
        raise RuntimeError("identity rejected")

    def spy_swap(*args, **kwargs):
        swapped.append(args)

    monkeypatch.setattr(update, "_latest_release_tag", lambda repo=None: "2026-11-25")
    monkeypatch.setattr(update, "_release_manifest", lambda repo, tag: {
        "release_tag": tag, "archive_size_bytes": 1,
        "archive_sha256": "sha256:" + "0" * 64, "target_trade_date": tag})
    monkeypatch.setattr(update, "_download_url", lambda repo, tag: "https://example.invalid/x")

    def download(url, dest):
        tarball = Path(dest) / "a.tar"
        tarball.write_bytes(b"x")
        return tarball

    monkeypatch.setattr(update, "_download_tarball", download)
    monkeypatch.setattr(update, "_verify_archive_identity", refuse_identity)
    monkeypatch.setattr(update, "_extract_and_swap", spy_swap)
    monkeypatch.setattr(update, "latest_trading_day", lambda: __import__("datetime").date(2026, 11, 25))

    with pytest.raises(RuntimeError, match="identity rejected"):
        update.daily_refresh(provider)
    assert swapped == []


def test_pipeline_refresh_uses_the_guarded_calendar_reader(tmp_path, monkeypatch):
    from datetime import date
    from types import SimpleNamespace as Namespace

    update = load_update()
    from ashare_lab.data import update as update_module
    from ashare_lab.paper import pipeline

    calls = []

    def guarded_reader(uri, **kwargs):
        calls.append(uri)
        raise update.ProviderStateError("unresolved provider state; recovery required")

    monkeypatch.setattr(update_module, "_read_calendar_last_date", guarded_reader)
    monkeypatch.setattr(pipeline, "record_run", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "_close_pipeline_run", lambda *a, **k: None)
    ctx = Namespace(steps=set(), trade_date=date.today().isoformat(),
                    conn=SimpleNamespace(commit=lambda: None))
    with pytest.raises(update.ProviderStateError, match="unresolved provider state"):
        pipeline._step3_data_update(ctx)
    assert calls, "the refresh path must read the calendar through the guarded helper"


@pytest.mark.parametrize("value", [-1.0, -0.5])
def test_lock_timeout_rejects_negative_values(tmp_path, value):
    from ashare_lab.data import provider_lock as lockmod

    provider = tmp_path / "cn_data"
    provider.mkdir()
    with pytest.raises(ValueError, match="finite and non-negative"):
        with lockmod.provider_lock(provider, exclusive=True, timeout=value):
            pytest.fail("negative timeout accepted")


def test_lock_refuses_a_group_readable_file(tmp_path):
    from ashare_lab.data import provider_lock as lockmod

    provider = tmp_path / "cn_data"
    provider.mkdir()
    lock = tmp_path / ".cn_data.lock"
    lock.write_text("", encoding="utf-8")
    lock.chmod(0o640)
    with pytest.raises(RuntimeError, match="owner-only"):
        with lockmod.provider_lock(provider, exclusive=True, timeout=0):
            pytest.fail("group-readable lock accepted")


def test_record_owned_by_another_provider_is_refused(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    record = tmp_path / ".cn_data_swap.json"
    record.write_text(
        '{"schema": 1, "provider": "%s", "phase": "ready", "current": null, "previous": null}\n'
        % (tmp_path / "elsewhere" / "cn_data"),
        encoding="utf-8",
    )
    record.chmod(0o600)
    with pytest.raises(update.ProviderStateError, match="unresolved provider state"):
        ready_state(update, provider)



@pytest.mark.parametrize("status,transient", [(500, True), (503, True), (429, True), (404, False)])
def test_http_status_classification(status, transient):
    import requests

    from ashare_lab.paper import pipeline

    response = requests.Response()
    response.status_code = status
    error = requests.HTTPError(f"HTTP {status}", response=response)
    assert pipeline._transient_download_failure(error) is transient


def test_remote_size_ignores_a_non_numeric_length(monkeypatch):
    update = load_update()

    class Head:
        headers = {"Content-Length": "not-a-number"}

        def raise_for_status(self):
            return None

    monkeypatch.setattr(update.requests, "head", lambda *a, **k: Head())
    assert update._remote_size("https://example.invalid/a") is None


def test_release_manifest_rejects_a_target_after_the_tag(monkeypatch):
    update = load_update()

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def close(self):
            return None

        def raise_for_status(self):
            return None

        def json(self):
            return {"release_tag": "2026-11-20", "archive_size_bytes": 10,
                    "archive_sha256": "sha256:" + "0" * 64,
                    "target_trade_date": "2026-11-25"}

    monkeypatch.setattr(update.requests, "get", lambda *a, **k: Response())
    with pytest.raises(RuntimeError, match="invalid release manifest date"):
        update._release_manifest("owner/repo", "2026-11-20")


def test_lock_cli_passes_the_descriptor_to_the_child(monkeypatch, tmp_path):
    import importlib
    import types

    meta = importlib.import_module("ashare_lab.data.provider_lock")
    seen = {}

    @contextlib.contextmanager
    def exclusive_lock(*args, **kwargs):
        seen["exclusive"] = kwargs.get("exclusive")
        yield 9

    monkeypatch.setattr(meta, "provider_lock", exclusive_lock)
    monkeypatch.setattr(meta.subprocess, "run",
                        lambda command, **kwargs: (seen.setdefault("pass_fds", kwargs.get("pass_fds")),
                                                   types.SimpleNamespace(returncode=0))[1])
    monkeypatch.setattr(sys, "argv",
                        ["provider_lock", "--provider-uri", str(tmp_path),
                         "--exclusive", "--", "cat"])
    assert meta.main() == 0
    assert seen["exclusive"] is True
    assert seen["pass_fds"] == (9,)


def test_dump_bin_update_expands_the_provider_path(tmp_path, monkeypatch):
    """A tilde path must write where the lock and the record live."""
    import ashare_lab.data.fallback as fallback
    from ashare_lab.data import update as update_module

    home = tmp_path / "home"
    provider = home / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars/day.txt").write_text("2026-11-25\n", encoding="utf-8")
    (provider / "instruments").mkdir()
    (provider / "instruments/all.txt").write_text("SH600000\t2026-11-20\t2026-11-20\n",
                                                  encoding="utf-8")
    (provider / "features").mkdir()
    ready_state(update_module, provider)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    seen = {}

    def fake_locked(csv_dir, provider_uri):
        seen["path"] = Path(provider_uri)

    monkeypatch.setattr(fallback, "_dump_bin_update_locked", fake_locked)
    fallback._dump_bin_update(tmp_path / "csv", Path("~/cn_data"))
    assert seen["path"] == provider
    assert not (tmp_path / "~").exists()


def test_provider_path_refuses_the_working_directory():
    from ashare_lab.data import provider_lock as lockmod

    with pytest.raises(ValueError, match="working directory"):
        lockmod.provider_path(".")


def test_pending_record_failure_keeps_the_previous_record(tmp_path, monkeypatch):
    update = load_update()
    monkeypatch.setattr(update.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=0))
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    first = tmp_path / "first.tar"
    make_archive(first, "g1", False)
    update._extract_and_swap(first, provider)
    before = (tmp_path / ".cn_data_swap.json").read_bytes()
    archive = tmp_path / "second.tar"
    make_archive(archive, "g2", False)
    real_write = update._write_swap_state

    def fail_after_landing(path, state):
        real_write(path, state)
        raise OSError(5, "input/output error")

    monkeypatch.setattr(update, "_write_swap_state", fail_after_landing)
    with pytest.raises(OSError):
        update._extract_and_swap(archive, provider)

    assert (tmp_path / ".cn_data_swap.json").read_bytes() == before
    assert (provider / "generation").read_text(encoding="utf-8") == "g1"
    monkeypatch.setattr(update, "_write_swap_state", real_write)
    state = ready_state(update, provider)
    assert state["previous"] == update._directory_id(tmp_path / ".cn_data_prev")


def test_pending_record_failure_without_a_prior_record_leaves_none(tmp_path, monkeypatch):
    update = load_update()
    monkeypatch.setattr(update.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=0))
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    archive = tmp_path / "release.tar"
    make_archive(archive, "g1", False)
    real_write = update._write_swap_state

    def fail_after_landing(path, state):
        real_write(path, state)
        raise OSError(5, "input/output error")

    monkeypatch.setattr(update, "_write_swap_state", fail_after_landing)
    with pytest.raises(OSError):
        update._extract_and_swap(archive, provider)
    assert not (tmp_path / ".cn_data_swap.json").exists()
    assert (provider / "generation").read_text(encoding="utf-8") == "live"


def test_reader_paths_expand_a_tilde(monkeypatch, tmp_path):
    """Every reader must look at the store the writer and the guard use."""
    import ashare_lab.data.fallback as fallback
    from ashare_lab.data import store_state

    home = tmp_path / "home"
    provider = home / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars/day.txt").write_text("2026-11-24\n2026-11-25\n", encoding="utf-8")
    (provider / "instruments").mkdir()
    (provider / "instruments/all.txt").write_text(
        "SH600000\t2026-11-20\t2026-11-25\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    tilde = Path("~/cn_data")

    assert fallback.find_missing_dates("2026-11-25", "2026-11-26", tilde) == ["2026-11-26"]
    assert fallback._instrument_end_dates(tilde) == {"SH600000": "2026-11-25"}
    assert store_state.calendar(tilde)[-1] == "2026-11-25"
    assert store_state.feature_dir(tilde, "SH600000") == provider / "features" / "sh600000"
    assert not (tmp_path / "~").exists()


def test_bulk_reader_entries_hand_an_expanded_store_to_their_callees(monkeypatch, tmp_path):
    import ashare_lab.data.fallback as fallback

    home = tmp_path / "home"
    provider = home / "cn_data"
    provider.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    seen = []

    def spy(from_date, to_date, provider_uri):
        seen.append(Path(provider_uri))
        return []

    monkeypatch.setattr(fallback, "find_missing_dates", spy)
    fallback.gap_fill("2026-11-25", "2026-11-25", Path("~/cn_data"))
    assert seen == [provider]
    assert not (tmp_path / "~").exists()


def test_store_basis_reads_the_expanded_store(monkeypatch, tmp_path):
    from ashare_lab.data import fetcher, store_state

    home = tmp_path / "home"
    provider = home / "cn_data"
    provider.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    seen = []
    monkeypatch.setattr(store_state, "calendar", lambda uri: seen.append(Path(uri)) or [])
    fetcher._apply_store_basis({}, "2026-11-25", Path("~/cn_data"))
    assert seen == [provider]


def test_certificate_failure_survives_an_exception_cycle():
    from ashare_lab.data.tls import certificate_failure

    first = RuntimeError("boom")
    second = ValueError("wrapper")
    first.__cause__ = second
    second.__cause__ = first
    assert certificate_failure(first) is False


def test_validate_provider_refuses_a_missing_instruments_file(tmp_path, monkeypatch):
    update = load_update()
    provider = tmp_path / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars/day.txt").write_text("2026-11-25\n", encoding="utf-8")
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    with pytest.raises(update.ProviderStateError, match="instruments are missing"):
        update._validate_provider(provider)


def test_validate_provider_refuses_missing_feature_files(tmp_path, monkeypatch):
    update = load_update()
    provider = tmp_path / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars/day.txt").write_text("2026-11-25\n", encoding="utf-8")
    (provider / "instruments").mkdir()
    (provider / "instruments/all.txt").write_text("SH600000\t2026-11-20\t2026-11-25\n",
                                                  encoding="utf-8")
    (provider / "features").mkdir()
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    with pytest.raises(update.ProviderStateError, match="feature files are missing"):
        update._validate_provider(provider)


def test_validate_provider_refuses_a_calendar_that_misses_the_release_date(tmp_path, monkeypatch):
    update = load_update()
    provider = tmp_path / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars/day.txt").write_text("2026-11-24\n2026-11-25\n", encoding="utf-8")
    (provider / "instruments").mkdir()
    (provider / "instruments/all.txt").write_text("SH600000\t2026-11-20\t2026-11-25\n",
                                                  encoding="utf-8")
    (provider / "features").mkdir()
    (provider / "features/x.day.bin").write_bytes(b"\0" * 8)
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    with pytest.raises(update.ProviderStateError, match="does not cover the release date"):
        update._validate_provider(provider, expected_date="2026-11-26")


def test_backfill_rewrites_the_calendar_through_the_guard(tmp_path, monkeypatch):
    """A successful backfill must normalise the calendar inside the guarded tree."""
    import contextlib
    from datetime import date as _date

    from ashare_lab.data import fallback, update as installed_update

    provider = tmp_path / "cn_data"
    calendar = provider / "calendars" / "day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2026-11-25\n2026-11-24\n2026-11-25\n", encoding="utf-8")
    seen = []
    real_guard = installed_update.provider_write_guard

    @contextlib.contextmanager
    def spy_guard(path):
        seen.append(Path(path))
        with real_guard(path) as guarded:
            yield guarded

    monkeypatch.setattr(installed_update, "provider_write_guard", spy_guard)
    monkeypatch.setattr(fallback, "find_missing_dates", lambda *a, **k: ["2026-11-26"])
    monkeypatch.setattr("ashare_lab.data.fetcher.fetch_today_data", lambda *a, **k: {})
    monkeypatch.chdir(tmp_path)
    filled = fallback.backfill_missing_dates(_date(2026, 11, 24), _date(2026, 11, 26), provider)

    assert filled == []
    assert seen == [provider]
    assert calendar.read_text(encoding="utf-8") == "2026-11-24\n2026-11-25\n"
    assert not (tmp_path / "calendars").exists()


def test_a_refusal_keeps_an_interrupted_record_temporary(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    _write_record(tmp_path, provider, update=update)
    temp = tmp_path / (".cn_data_swap.json." + "c" * 32)
    temp.write_text("{}", encoding="utf-8")
    temp.chmod(0o600)
    (tmp_path / ".cn_data_staging_1_abcdef123456").mkdir()

    with pytest.raises(update.ProviderStateError, match="unresolved provider artifact"):
        ready_state(update, provider)
    assert temp.exists()


def test_a_late_leaf_swap_keeps_the_adoption_and_the_temporary(tmp_path, monkeypatch):
    """A refusal after staging must not have moved the predecessor or dropped a temporary."""
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("g0", encoding="utf-8")
    legacy = tmp_path / "cn_data_prev"
    legacy.mkdir()
    (legacy / "generation").write_text("old", encoding="utf-8")
    (legacy / "calendars").mkdir()
    (legacy / "calendars" / "day.txt").write_text("2026-11-20\n", encoding="utf-8")
    (legacy / "features").mkdir()
    temp = tmp_path / (".cn_data_swap.json." + "d" * 32)
    temp.write_text("{}", encoding="utf-8")
    temp.chmod(0o600)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "sentinel").write_text("keep", encoding="utf-8")
    archive = tmp_path / "release.tar"
    make_archive(archive, "g1", False)
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    real_validate = update._validate_provider

    def validate_then_link(path, expected=None):
        real_validate(path, expected)
        if path != provider:
            provider.rename(tmp_path / "moved")
            provider.symlink_to(elsewhere, target_is_directory=True)

    monkeypatch.setattr(update, "_validate_provider", validate_then_link)
    with pytest.raises(update.ProviderStateError, match="cannot be a link"):
        update._extract_and_swap(archive, provider)
    assert temp.exists()
    assert legacy.is_dir() and (legacy / "generation").read_text(encoding="utf-8") == "old"
    assert not (tmp_path / ".cn_data_prev").exists()
    assert not (tmp_path / ".cn_data_swap.json").exists()
    assert (elsewhere / "sentinel").read_text(encoding="utf-8") == "keep"


def test_a_guard_refusal_does_not_adopt_the_old_predecessor(tmp_path, monkeypatch):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    legacy = tmp_path / "cn_data_prev"
    legacy.mkdir()
    (legacy / "generation").write_text("old", encoding="utf-8")
    (legacy / "calendars").mkdir()
    (legacy / "calendars" / "day.txt").write_text("2026-11-20\n", encoding="utf-8")
    (legacy / "features").mkdir()
    real_read = update._read_swap_state

    def read_then_replace(path, *, adopt=True):
        state, adopt_previous, stale = real_read(path, adopt=adopt)
        path.rename(tmp_path / "moved-away")
        path.mkdir()
        return state, adopt_previous, stale

    monkeypatch.setattr(update, "_read_swap_state", read_then_replace)
    with pytest.raises(update.ProviderStateError, match="identity changed"):
        with update.provider_write_guard(provider):
            pass
    assert legacy.is_dir() and (legacy / "generation").read_text(encoding="utf-8") == "old"
    assert not (tmp_path / ".cn_data_prev").exists()


def test_finish_swap_state_expands_a_tilde(tmp_path, monkeypatch):
    update = load_update()
    home = tmp_path / "home"
    provider = home / "cn_data"
    provider.mkdir(parents=True)
    (provider / "generation").write_text("live", encoding="utf-8")
    legacy = home / "cn_data_prev"
    legacy.mkdir()
    (legacy / "generation").write_text("old", encoding="utf-8")
    (legacy / "calendars").mkdir()
    (legacy / "calendars" / "day.txt").write_text("2026-11-20\n", encoding="utf-8")
    (legacy / "features").mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)

    state, adopt_previous, stale = update._read_swap_state(Path("~/cn_data"), adopt=True)
    update._finish_swap_state(Path("~/cn_data"), state, adopt_previous, stale)

    assert (home / ".cn_data_prev").is_dir()
    assert (home / ".cn_data_swap.json").is_file()
    assert not (tmp_path / "~").exists()


def test_a_provider_replaced_before_adoption_is_not_adopted(tmp_path, monkeypatch):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("g0", encoding="utf-8")
    legacy = tmp_path / "cn_data_prev"
    legacy.mkdir()
    (legacy / "generation").write_text("old", encoding="utf-8")
    (legacy / "calendars").mkdir()
    (legacy / "calendars" / "day.txt").write_text("2026-11-20\n", encoding="utf-8")
    (legacy / "features").mkdir()
    archive = tmp_path / "release.tar"
    make_archive(archive, "g1", False)
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    real_validate = update._validate_provider

    def validate_then_replace(path, expected=None):
        real_validate(path, expected)
        if path != provider:
            provider.rename(tmp_path / "moved")
            provider.mkdir()
            (provider / "generation").write_text("impostor", encoding="utf-8")

    monkeypatch.setattr(update, "_validate_provider", validate_then_replace)
    with pytest.raises(update.ProviderStateError, match="identity changed"):
        update._extract_and_swap(archive, provider)
    assert legacy.is_dir() and (legacy / "generation").read_text(encoding="utf-8") == "old"
    assert not (tmp_path / ".cn_data_prev").exists()
    assert not (tmp_path / ".cn_data_swap.json").exists()


def test_the_guard_adopts_a_legacy_predecessor(tmp_path):
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    legacy = tmp_path / "cn_data_prev"
    legacy.mkdir()
    (legacy / "generation").write_text("old", encoding="utf-8")
    (legacy / "calendars").mkdir()
    (legacy / "calendars" / "day.txt").write_text("2026-11-20\n", encoding="utf-8")
    (legacy / "features").mkdir()
    from ashare_lab.data.update import provider_write_guard

    with provider_write_guard(provider):
        pass
    assert (tmp_path / ".cn_data_prev").is_dir()
    record = tmp_path / ".cn_data_swap.json"
    assert record.is_file()
    assert not legacy.exists()


def test_the_guard_drops_a_stale_temporary(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    ready_state(update, provider)
    temp = tmp_path / (".cn_data_swap.json." + "e" * 32)
    temp.write_text("{}", encoding="utf-8")
    temp.chmod(0o600)
    from ashare_lab.data.update import provider_write_guard

    with provider_write_guard(provider):
        pass
    assert not temp.exists()


def test_a_provider_replaced_before_publish_is_refused(tmp_path, monkeypatch):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("g0", encoding="utf-8")
    archive = tmp_path / "release.tar"
    make_archive(archive, "g1", False)
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    real_write = update._write_swap_state

    def write_then_replace(path, state):
        real_write(path, state)
        if state.get("phase") == "pending":
            provider.rename(tmp_path / "moved")
            provider.mkdir()
            (provider / "generation").write_text("impostor", encoding="utf-8")

    monkeypatch.setattr(update, "_write_swap_state", write_then_replace)
    with pytest.raises(update.ProviderStateError, match="refusing to publish"):
        update._extract_and_swap(archive, provider)
    assert (tmp_path / "moved/generation").read_text(encoding="utf-8") == "g0"
    assert not (tmp_path / ".cn_data_prev").exists()


def test_nested_shared_sessions_reuse_the_reader(tmp_path):
    import ashare_lab.data.provider_lock as lock_module

    provider = tmp_path / "cn_data"
    provider.mkdir()
    with lock_module.provider_lock(provider, exclusive=False) as outer:
        with lock_module.provider_lock(provider, exclusive=False) as inner:
            assert inner == outer


def test_a_replaced_predecessor_is_not_adopted(tmp_path, monkeypatch):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    legacy = tmp_path / "cn_data_prev"
    legacy.mkdir()
    (legacy / "generation").write_text("old", encoding="utf-8")
    (legacy / "calendars").mkdir()
    (legacy / "calendars" / "day.txt").write_text("2026-11-20\n", encoding="utf-8")
    (legacy / "features").mkdir()
    state, adopt, stale = update._read_swap_state(provider, adopt=True)
    assert adopt
    legacy.rename(tmp_path / "saved")
    legacy.mkdir()
    with pytest.raises(update.ProviderStateError, match="predecessor changed"):
        update._finish_swap_state(provider, state, adopt, stale)
    assert legacy.is_dir() and not (tmp_path / ".cn_data_prev").exists()


def test_dump_refuses_a_feature_directory_that_leaks_outside_the_store(tmp_path):
    import struct

    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    calendar = provider / "calendars" / "day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2026-11-20\n2026-11-26\n", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    # A slot 0 entry, so the append below has somewhere to go.
    (outside / "close.day.bin").write_bytes(struct.pack("<ff", 0.0, 1.0))
    (provider / "features").mkdir()
    (provider / "features" / "sh600000").symlink_to(outside, target_is_directory=True)
    (provider / "instruments").mkdir()
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    (csv_dir / "SH600000.csv").write_text(
        "date,open,high,low,close,volume,factor,change\n"
        "2026-11-26,1,1,1,2,1,1,1\n"
        "2026-11-27,1,1,1,2,1,1,1\n", encoding="utf-8")
    before = (outside / "close.day.bin").read_bytes()

    with pytest.raises(RuntimeError, match="linked feature directory|outside the provider store"):
        fallback._dump_bin_update(csv_dir, provider)
    assert (outside / "close.day.bin").read_bytes() == before




def test_dump_refuses_a_linked_provider_root(tmp_path):
    from ashare_lab.data import fallback

    real = tmp_path / "real_store"
    (real / "calendars").mkdir(parents=True)
    (real / "calendars" / "day.txt").write_text("2026-11-20\n", encoding="utf-8")
    (real / "features").mkdir()
    (real / "instruments").mkdir()
    provider = tmp_path / "cn_data"
    provider.symlink_to(real, target_is_directory=True)
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    (csv_dir / "SH600000.csv").write_text(
        "date,open,high,low,close,volume,factor,change\n"
        "2026-11-26,1,1,1,2,1,1,1\n", encoding="utf-8")

    # The in-place writer is handed an already-validated directory; a link that
    # replaces it mid-flight must be refused by the store check itself.
    with pytest.raises(RuntimeError, match="linked provider store"):
        fallback._dump_bin_update_locked(csv_dir, provider)
    assert (real / "calendars" / "day.txt").read_text(encoding="utf-8") == "2026-11-20\n"


def test_backfill_refuses_a_linked_calendar_before_writing(tmp_path, monkeypatch):
    from datetime import date

    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    (provider / "features").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "day.txt").write_text("2026-11-20\n", encoding="utf-8")
    (provider / "calendars").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(fallback, "find_missing_dates", lambda *a, **k: [])

    with pytest.raises(RuntimeError, match="outside the provider store"):
        fallback.backfill_missing_dates(date(2026, 11, 24), date(2026, 11, 26), provider)
    assert (outside / "day.txt").read_text(encoding="utf-8") == "2026-11-20\n"


def test_dump_refuses_a_non_regular_bin_file(tmp_path):
    import os

    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    calendar = provider / "calendars" / "day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2026-11-20\n2026-11-26\n", encoding="utf-8")
    features = provider / "features" / "sh600000"
    features.mkdir(parents=True)
    # A fifo would block the append instead of failing it.
    (features / "close.day.bin").unlink(missing_ok=True)
    os.mkfifo(features / "close.day.bin")
    (provider / "instruments").mkdir()
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    (csv_dir / "SH600000.csv").write_text(
        "date,open,high,low,close,volume,factor,change\n"
        "2026-11-26,1,1,1,2,1,1,1\n"
        "2026-11-27,1,1,1,2,1,1,1\n", encoding="utf-8")

    outcome = {}
    try:
        run_with_timeout(lambda: fallback._dump_bin_update(csv_dir, provider))
    except RuntimeError as exc:
        outcome["error"] = exc
    assert isinstance(outcome.get("error"), RuntimeError)
    assert "non-regular bin file" in str(outcome["error"])


def test_dump_refuses_a_linked_bin_file(tmp_path):
    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    calendar = provider / "calendars" / "day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2026-11-20\n2026-11-26\n", encoding="utf-8")
    features = provider / "features" / "sh600000"
    features.mkdir(parents=True)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"\x00" * 8)
    (features / "close.day.bin").symlink_to(outside)
    (provider / "instruments").mkdir()
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    (csv_dir / "SH600000.csv").write_text(
        "date,open,high,low,close,volume,factor,change\n"
        "2026-11-26,1,1,1,2,1,1,1\n"
        "2026-11-27,1,1,1,2,1,1,1\n", encoding="utf-8")
    before = outside.read_bytes()

    with pytest.raises(RuntimeError, match="non-regular bin file|outside the provider store"):
        fallback._dump_bin_update(csv_dir, provider)
    assert outside.read_bytes() == before


def test_dump_refuses_a_bin_link_that_stays_inside_the_store(tmp_path):
    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    calendar = provider / "calendars" / "day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2026-11-20\n2026-11-26\n", encoding="utf-8")
    features = provider / "features" / "sh600000"
    features.mkdir(parents=True)
    target = features / "open.day.bin"
    target.write_bytes(b"\x00" * 8)
    (features / "close.day.bin").symlink_to(target)
    (provider / "instruments").mkdir()
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    (csv_dir / "SH600000.csv").write_text(
        "date,open,high,low,close,volume,factor,change\n"
        "2026-11-26,1,1,1,2,1,1,1\n"
        "2026-11-27,1,1,1,2,1,1,1\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="non-regular bin file"):
        fallback._dump_bin_update(csv_dir, provider)
    # The link is still a link and its target kept its single point.
    assert (features / "close.day.bin").is_symlink()
    assert target.read_bytes() == b"\x00" * 8


def test_dump_refuses_a_linked_instrument_file(tmp_path):
    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars" / "day.txt").write_text("2026-11-26\n", encoding="utf-8")
    (provider / "features" / "sh600000").mkdir(parents=True)
    instruments = provider / "instruments"
    instruments.mkdir()
    target = tmp_path / "all.txt"
    target.write_text("SH600000\t2026-11-20\t2026-11-20\n", encoding="utf-8")
    (instruments / "all.txt").symlink_to(target)
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    (csv_dir / "SH600000.csv").write_text(
        "date,open,high,low,close,volume,factor,change\n"
        "2026-11-26,1,1,1,2,1,1,1\n", encoding="utf-8")
    before = target.read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match="non-regular instrument file"):
        run_with_timeout(lambda: fallback._dump_bin_update(csv_dir, provider))
    assert (instruments / "all.txt").is_symlink()
    assert target.read_text(encoding="utf-8") == before


def test_read_field_returns_none_for_a_fifo(tmp_path):
    import os

    from ashare_lab.data import store_state

    provider = tmp_path / "cn_data"
    features = provider / "features" / "sh600000"
    features.mkdir(parents=True)
    os.mkfifo(features / "close.day.bin")
    assert run_with_timeout(
        lambda: store_state.read_field(provider, "SH600000", "close")) is None


def test_a_group_writable_record_is_refused(tmp_path, monkeypatch):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    archive = tmp_path / "release.tar"
    make_archive(archive, "g1", False)
    record = tmp_path / ".cn_data_swap.json"
    record.write_text('{"phase": "ready"}\n', encoding="utf-8")
    record.chmod(0o664)
    monkeypatch.setattr(update.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=0))

    with pytest.raises(update.ProviderStateError, match="owned regular file"):
        update._extract_and_swap(archive, provider)
    assert record.read_text(encoding="utf-8") == '{"phase": "ready"}\n'
    assert (provider / "generation").read_text(encoding="utf-8") == "live"


def test_the_restore_path_syncs_the_parent_directory(tmp_path, monkeypatch):
    update = load_update()
    monkeypatch.setattr(update.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=0))
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    first = tmp_path / "first.tar"
    make_archive(first, "g1", False)
    update._extract_and_swap(first, provider)
    second = tmp_path / "second.tar"
    make_archive(second, "g2", False)
    synced = []
    monkeypatch.setattr(update, "_fsync_directory", lambda p: synced.append(Path(p)))
    real_write = update._write_swap_state

    def fail_after_landing(path, state):
        real_write(path, state)
        raise OSError(5, "input/output error")

    monkeypatch.setattr(update, "_write_swap_state", fail_after_landing)
    with pytest.raises(OSError):
        update._extract_and_swap(second, provider)

    # One sync for the record this attempt wrote, one for putting the previous
    # record back; the restore is the step a power loss would otherwise undo.
    assert synced.count(tmp_path) == 2


def test_a_group_writable_temporary_is_refused(tmp_path, monkeypatch):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    temp = tmp_path / (".cn_data_swap.json." + "a" * 32)
    temp.write_text("{}\n", encoding="utf-8")
    temp.chmod(0o664)
    archive = tmp_path / "release.tar"
    make_archive(archive, "g1", False)
    monkeypatch.setattr(update.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=0))

    with pytest.raises(update.ProviderStateError, match="unresolved provider artifact"):
        update._extract_and_swap(archive, provider)
    assert temp.exists() and (provider / "generation").read_text() == "live"



def test_a_non_ascii_digit_name_is_not_an_inflight_artifact(tmp_path, monkeypatch):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("live", encoding="utf-8")
    weird = tmp_path / ".cn_data_staging_١_abc123def456"
    weird.mkdir()
    archive = tmp_path / "release.tar"
    make_archive(archive, "g1", False)
    monkeypatch.setattr(update.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=0))

    update._extract_and_swap(archive, provider)

    assert weird.is_dir()
    assert (provider / "generation").read_text(encoding="utf-8") == "g1"


def test_the_record_writer_refuses_a_group_writable_record(tmp_path):
    update = load_update()
    record = tmp_path / ".cn_data_swap.json"
    record.write_text("{}\n", encoding="utf-8")
    record.chmod(0o664)

    with pytest.raises(update.ProviderStateError, match="owned regular file"):
        update._write_swap_state(record, {"schema": 1})
    assert record.read_text(encoding="utf-8") == "{}\n"


def test_a_fifo_calendar_is_refused_not_blocked(tmp_path):
    import os

    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    os.mkfifo(provider / "calendars" / "day.txt")
    (provider / "features").mkdir()
    (provider / "instruments").mkdir()
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    (csv_dir / "SH600000.csv").write_text(
        "date,open,high,low,close,volume,factor,change\n"
        "2026-11-26,1,1,1,2,1,1,1\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="non-regular calendar"):
        run_with_timeout(lambda: fallback._dump_bin_update(csv_dir, provider))


def test_the_record_restore_refuses_a_group_writable_record(tmp_path):
    update = load_update()
    record = tmp_path / ".cn_data_swap.json"
    record.write_text("{}\n", encoding="utf-8")
    record.chmod(0o664)

    with pytest.raises(update.ProviderStateError, match="owned regular file"):
        update._replace_record(record, b"{}\n")
    assert record.read_text(encoding="utf-8") == "{}\n"


def test_the_write_guard_refuses_a_busy_provider(tmp_path, monkeypatch):
    import threading

    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    real_lock = update.provider_lock
    monkeypatch.setattr(
        update, "provider_lock",
        lambda p, *, exclusive: real_lock(p, exclusive=exclusive, timeout=0.2))
    held, done = threading.Event(), threading.Event()

    def holder():
        with real_lock(provider, exclusive=True, timeout=5):
            held.set()
            done.wait(10)

    worker = threading.Thread(target=holder, daemon=True)
    worker.start()
    assert held.wait(5)
    try:
        with pytest.raises(update.ProviderStateError, match="provider busy"):
            with update.provider_write_guard(provider):
                raise AssertionError("the guard must not yield while the lock is held")
    finally:
        done.set()
        worker.join(5)


def test_dump_refuses_a_fifo_instrument_file(tmp_path):
    import os

    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars" / "day.txt").write_text("2026-11-26\n", encoding="utf-8")
    (provider / "features" / "sh600000").mkdir(parents=True)
    (provider / "instruments").mkdir()
    os.mkfifo(provider / "instruments" / "all.txt")
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    (csv_dir / "SH600000.csv").write_text(
        "date,open,high,low,close,volume,factor,change\n"
        "2026-11-26,1,1,1,2,1,1,1\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="non-regular instrument file"):
        run_with_timeout(lambda: fallback._dump_bin_update(csv_dir, provider))


def test_a_fifo_calendar_does_not_block_the_calendar_reader(tmp_path):
    import os

    from ashare_lab.data import store_state

    provider = tmp_path / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    os.mkfifo(provider / "calendars" / "day.txt")

    assert run_with_timeout(lambda: store_state.calendar(provider)) == ()


def test_reader_helpers_refuse_a_fifo_instead_of_blocking(tmp_path):
    import os

    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    os.mkfifo(provider / "calendars" / "day.txt")
    (provider / "instruments").mkdir()
    with pytest.raises(RuntimeError, match="non-regular calendar"):
        run_with_timeout(lambda: fallback._calendar_dates(provider))

    (provider / "calendars" / "day.txt").unlink()
    (provider / "calendars" / "day.txt").write_text("2026-11-26\n", encoding="utf-8")
    os.mkfifo(provider / "instruments" / "all.txt")
    with pytest.raises(RuntimeError, match="non-regular instrument file"):
        run_with_timeout(lambda: fallback._all_instruments(provider))


def test_a_linked_calendar_is_not_read_as_a_trading_day(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    outside = tmp_path / "other.txt"
    outside.write_text("2999-01-01\n", encoding="utf-8")
    (provider / "calendars" / "day.txt").symlink_to(outside)

    with pytest.raises(update.ProviderStateError, match="is a link"):
        update._read_calendar_last_date(provider)


def test_read_field_refuses_a_linked_bin(tmp_path):
    from ashare_lab.data import store_state

    provider = tmp_path / "cn_data"
    features = provider / "features" / "sh600000"
    features.mkdir(parents=True)
    outside = tmp_path / "other.day.bin"
    outside.write_bytes(b"\x00" * 12)
    (features / "close.day.bin").symlink_to(outside)

    assert store_state.read_field(provider, "SH600000", "close") is None


def test_backfill_refuses_a_calendar_swapped_under_the_lock(tmp_path, monkeypatch):
    from datetime import date

    from ashare_lab.data import fallback
    from ashare_lab.data import update as installed_update

    provider = tmp_path / "cn_data"
    calendar = provider / "calendars" / "day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2026-11-24\n", encoding="utf-8")
    real_guard = installed_update.provider_write_guard

    import contextlib

    inside = provider / "other.txt"
    inside.write_text("2026-11-24\n", encoding="utf-8")

    @contextlib.contextmanager
    def swapping_guard(path):
        # A link that stays inside the store: the escape check passes, so only
        # the regular-file recheck stands between it and the rewrite.
        calendar.unlink()
        calendar.symlink_to(inside)
        with real_guard(path) as guarded:
            yield guarded

    monkeypatch.setattr(installed_update, "provider_write_guard", swapping_guard)
    monkeypatch.setattr(fallback, "find_missing_dates", lambda *a, **k: [])

    with pytest.raises(RuntimeError, match="non-regular calendar"):
        fallback.backfill_missing_dates(date(2026, 11, 24), date(2026, 11, 25), provider)
    assert (provider / "other.txt").read_text(encoding="utf-8") == "2026-11-24\n"


def test_an_instrument_link_is_refused_before_any_bin_is_appended(tmp_path):
    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    calendar = provider / "calendars" / "day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2026-11-26\n", encoding="utf-8")
    features = provider / "features" / "sh600000"
    features.mkdir(parents=True)
    (features / "close.day.bin").write_bytes(b"\x00" * 8)
    instruments = provider / "instruments"
    instruments.mkdir()
    outside = tmp_path / "other.txt"
    outside.write_text("SH600000\t2026-11-20\t2026-11-20\n", encoding="utf-8")
    (instruments / "all.txt").symlink_to(outside)
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    (csv_dir / "SH600000.csv").write_text(
        "date,open,high,low,close,volume,factor,change\n"
        "2026-11-26,1,1,1,2,1,1,1\n"
        "2026-11-27,1,1,1,2,1,1,1\n", encoding="utf-8")
    before = (features / "close.day.bin").read_bytes()

    with pytest.raises(RuntimeError, match="non-regular instrument file"):
        run_with_timeout(lambda: fallback._dump_bin_update(csv_dir, provider))
    # The calendar still lacks the new date and the bin kept its single point.
    assert "2026-11-27" not in calendar.read_text(encoding="utf-8")
    assert (features / "close.day.bin").read_bytes() == before


def test_a_linked_calendar_directory_is_refused(tmp_path):
    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    provider.mkdir()
    outside = tmp_path / "outside_cal"
    outside.mkdir()
    (outside / "day.txt").write_text("2999-01-02\n", encoding="utf-8")
    (provider / "calendars").symlink_to(outside, target_is_directory=True)
    (provider / "features").mkdir()
    (provider / "instruments").mkdir()
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    (csv_dir / "SH600000.csv").write_text(
        "date,open,high,low,close,volume,factor,change\n"
        "2026-11-26,1,1,1,2,1,1,1\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="non-regular calendar"):
        run_with_timeout(lambda: fallback._calendar_dates(provider))
    # The writer may refuse it as an escape or as a non-regular file; either
    # way it must refuse before writing, and the outside calendar stays as is.
    with pytest.raises(RuntimeError, match="non-regular calendar|outside the provider store"):
        run_with_timeout(lambda: fallback._dump_bin_update(csv_dir, provider))
    assert (outside / "day.txt").read_text(encoding="utf-8") == "2999-01-02\n"


def test_a_linked_feature_directory_is_refused_before_any_write(tmp_path):
    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    calendar = provider / "calendars" / "day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2026-11-20\n2026-11-26\n", encoding="utf-8")
    features = provider / "features"
    other = features / "sh600000"
    other.mkdir(parents=True)
    (other / "close.day.bin").write_bytes(b"\x00" * 8)
    # sz000001 points at another symbol's directory, inside the store.
    (features / "sz000001").symlink_to(other, target_is_directory=True)
    (provider / "instruments").mkdir()
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    for sym in ("SH600000", "SZ000001"):
        (csv_dir / f"{sym}.csv").write_text(
            "date,open,high,low,close,volume,factor,change\n"
            "2026-11-26,1,1,1,2,1,1,1\n"
            "2026-11-27,1,1,1,2,1,1,1\n", encoding="utf-8")
    before = (other / "close.day.bin").read_bytes()

    with pytest.raises(RuntimeError, match="linked feature directory"):
        run_with_timeout(lambda: fallback._dump_bin_update(csv_dir, provider))
    assert (other / "close.day.bin").read_bytes() == before
    assert "2026-11-27" not in calendar.read_text(encoding="utf-8")


def test_one_symbols_bin_link_stops_the_whole_batch(tmp_path):
    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    calendar = provider / "calendars" / "day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2026-11-20\n2026-11-26\n", encoding="utf-8")
    features = provider / "features"
    good = features / "sh600000"
    good.mkdir(parents=True)
    (good / "close.day.bin").write_bytes(b"\x00" * 8)
    bad = features / "sz000001"
    bad.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"\x00" * 8)
    (bad / "close.day.bin").symlink_to(outside)
    (provider / "instruments").mkdir()
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    for sym in ("SH600000", "SZ000001"):
        (csv_dir / f"{sym}.csv").write_text(
            "date,open,high,low,close,volume,factor,change\n"
            "2026-11-26,1,1,1,2,1,1,1\n"
            "2026-11-27,1,1,1,2,1,1,1\n", encoding="utf-8")
    good_before = (good / "close.day.bin").read_bytes()

    with pytest.raises(RuntimeError, match="non-regular bin file"):
        run_with_timeout(lambda: fallback._dump_bin_update(csv_dir, provider))
    assert (good / "close.day.bin").read_bytes() == good_before
    assert outside.read_bytes() == b"\x00" * 8


def test_a_linked_feature_root_is_refused(tmp_path):
    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    calendar = provider / "calendars" / "day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2026-11-20\n2026-11-26\n", encoding="utf-8")
    elsewhere = provider / "features_real"
    (elsewhere / "sh600000").mkdir(parents=True)
    (elsewhere / "sh600000" / "close.day.bin").write_bytes(b"\x00" * 8)
    (provider / "features").symlink_to(elsewhere, target_is_directory=True)
    (provider / "instruments").mkdir()
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    (csv_dir / "SH600000.csv").write_text(
        "date,open,high,low,close,volume,factor,change\n"
        "2026-11-26,1,1,1,2,1,1,1\n"
        "2026-11-27,1,1,1,2,1,1,1\n", encoding="utf-8")
    before = (elsewhere / "sh600000" / "close.day.bin").read_bytes()

    with pytest.raises(RuntimeError, match="linked feature root"):
        run_with_timeout(lambda: fallback._dump_bin_update(csv_dir, provider))
    assert (elsewhere / "sh600000" / "close.day.bin").read_bytes() == before


def test_read_field_and_calendar_refuse_linked_roots(tmp_path):
    from ashare_lab.data import store_state

    provider = tmp_path / "cn_data"
    provider.mkdir()
    outside = tmp_path / "outside"
    (outside / "sh600000").mkdir(parents=True)
    (outside / "sh600000" / "close.day.bin").write_bytes(b"\x00" * 12)
    (provider / "features").symlink_to(outside, target_is_directory=True)
    assert store_state.read_field(provider, "SH600000", "close") is None

    (provider / "features").unlink()
    (provider / "features").mkdir()
    (provider / "calendars").symlink_to(outside, target_is_directory=True)
    (outside / "day.txt").write_text("2999-01-02\n", encoding="utf-8")
    assert store_state.calendar(provider) == ()


def test_an_instrument_refusal_comes_before_the_end_date_pass(tmp_path):
    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    calendar = provider / "calendars" / "day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2026-11-26\n", encoding="utf-8")
    (provider / "features" / "sh600000").mkdir(parents=True)
    instruments = provider / "instruments"
    instruments.mkdir()
    outside = tmp_path / "other.txt"
    outside.write_text("SH600000\t2026-11-20\t2026-11-20\n", encoding="utf-8")
    (instruments / "all.txt").symlink_to(outside)
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    # The calendar already holds the date, so the call takes the branch that
    # only extends instrument end dates; the refusal must still come first.
    (csv_dir / "SH600000.csv").write_text(
        "date,open,high,low,close,volume,factor,change\n"
        "2026-11-26,1,1,1,2,1,1,1\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="non-regular instrument file"):
        run_with_timeout(lambda: fallback._dump_bin_update(csv_dir, provider))
    assert outside.read_text(encoding="utf-8") == "SH600000\t2026-11-20\t2026-11-20\n"


def test_a_truncated_bin_stops_the_batch_before_writes(tmp_path):
    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    calendar = provider / "calendars" / "day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2026-11-20\n2026-11-26\n", encoding="utf-8")
    features = provider / "features"
    good = features / "sh600000"
    good.mkdir(parents=True)
    (good / "close.day.bin").write_bytes(b"\x00" * 8)
    bad = features / "sz000001"
    bad.mkdir()
    (bad / "close.day.bin").write_bytes(b"\x00" * 10)
    (provider / "instruments").mkdir()
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    for sym in ("SH600000", "SZ000001"):
        (csv_dir / f"{sym}.csv").write_text(
            "date,open,high,low,close,volume,factor,change\n"
            "2026-11-26,1,1,1,2,1,1,1\n"
            "2026-11-27,1,1,1,2,1,1,1\n", encoding="utf-8")
    good_before = (good / "close.day.bin").read_bytes()

    with pytest.raises(RuntimeError, match="truncated feature file"):
        run_with_timeout(lambda: fallback._dump_bin_update(csv_dir, provider))
    assert (good / "close.day.bin").read_bytes() == good_before
    assert (bad / "close.day.bin").read_bytes() == b"\x00" * 10


def test_the_instrument_refusal_precedes_the_end_date_rewrite(tmp_path):
    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    calendar = provider / "calendars" / "day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2026-11-26\n", encoding="utf-8")
    (provider / "features" / "sh600000").mkdir(parents=True)
    instruments = provider / "instruments"
    instruments.mkdir()
    # a.txt comes first in glob order and is a regular file the end-date pass
    # would rewrite; z.txt is the offender there.
    (instruments / "a.txt").write_text("SH600000\t2026-11-20\t2026-11-20\n", encoding="utf-8")
    (instruments / "a.txt").chmod(0o600)
    outside = tmp_path / "z.txt"
    outside.write_text("SH600000\t2026-11-20\t2026-11-20\n", encoding="utf-8")
    (instruments / "z.txt").symlink_to(outside)
    before = (instruments / "a.txt").read_bytes()
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    (csv_dir / "SH600000.csv").write_text(
        "date,open,high,low,close,volume,factor,change\n"
        "2026-11-26,1,1,1,2,1,1,1\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="non-regular instrument file"):
        run_with_timeout(lambda: fallback._dump_bin_update(csv_dir, provider))
    assert (instruments / "a.txt").read_bytes() == before


def test_a_feature_directory_swapped_mid_call_is_refused(tmp_path, monkeypatch):
    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    calendar = provider / "calendars" / "day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2026-11-20\n2026-11-26\n", encoding="utf-8")
    features = provider / "features"
    first = features / "sh600000"
    first.mkdir(parents=True)
    (first / "close.day.bin").write_bytes(b"\x00" * 8)
    second = features / "sz000001"
    second.mkdir()
    (second / "close.day.bin").write_bytes(b"\x00" * 8)
    (provider / "instruments").mkdir()
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    for sym in ("SH600000", "SZ000001"):
        (csv_dir / f"{sym}.csv").write_text(
            "date,open,high,low,close,volume,factor,change\n"
            "2026-11-26,1,1,1,2,1,1,1\n"
            "2026-11-27,1,1,1,2,1,1,1\n", encoding="utf-8")
    first_before = (first / "close.day.bin").read_bytes()
    real_next = fallback._bin_next_slot
    state = {"swapped": False}

    def swapping_next(path):
        if not state["swapped"] and path.parent == first:
            # After the pre-scan saw both directories, point the second symbol
            # at the first one: a link the containment check would allow.
            state["swapped"] = True
            second.rename(tmp_path / "second_real")
            second.symlink_to(first, target_is_directory=True)
        return real_next(path)

    monkeypatch.setattr(fallback, "_bin_next_slot", swapping_next)
    with pytest.raises(RuntimeError, match="linked feature directory"):
        run_with_timeout(lambda: fallback._dump_bin_update(csv_dir, provider))
    assert state["swapped"]
    assert (first / "close.day.bin").read_bytes() == first_before


def test_a_calendar_swapped_mid_call_is_refused(tmp_path, monkeypatch):
    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    calendar = provider / "calendars" / "day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2026-11-20\n2026-11-26\n", encoding="utf-8")
    (provider / "features" / "sh600000").mkdir(parents=True)
    (provider / "features" / "sh600000" / "close.day.bin").write_bytes(b"\x00" * 8)
    (provider / "instruments").mkdir()
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    (csv_dir / "SH600000.csv").write_text(
        "date,open,high,low,close,volume,factor,change\n"
        "2026-11-26,1,1,1,2,1,1,1\n"
        "2026-11-27,1,1,1,2,1,1,1\n", encoding="utf-8")
    import os

    other = provider / "other_day.txt"
    os.mkfifo(other)
    real_next = fallback._bin_next_slot
    state = {"swapped": False}

    def swapping_next(path):
        if not state["swapped"]:
            state["swapped"] = True
            calendar.unlink()
            calendar.symlink_to(other)
        return real_next(path)

    monkeypatch.setattr(fallback, "_bin_next_slot", swapping_next)
    with pytest.raises(RuntimeError, match="non-regular calendar"):
        run_with_timeout(lambda: fallback._dump_bin_update(csv_dir, provider))


def test_a_negative_bin_header_is_refused(tmp_path):
    import struct

    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    calendar = provider / "calendars" / "day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2026-11-20\n2026-11-26\n", encoding="utf-8")
    features = provider / "features" / "sh600000"
    features.mkdir(parents=True)
    (features / "close.day.bin").write_bytes(struct.pack("<ff", -3.0, 1.0))
    (provider / "instruments").mkdir()
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    (csv_dir / "SH600000.csv").write_text(
        "date,open,high,low,close,volume,factor,change\n"
        "2026-11-26,1,1,1,2,1,1,1\n"
        "2026-11-27,1,1,1,2,1,1,1\n", encoding="utf-8")
    before = (features / "close.day.bin").read_bytes()

    with pytest.raises(RuntimeError, match="invalid bin header"):
        run_with_timeout(lambda: fallback._dump_bin_update(csv_dir, provider))
    assert (features / "close.day.bin").read_bytes() == before
    assert "2026-11-27" not in calendar.read_text(encoding="utf-8")


def test_a_sub_header_bin_is_refused_not_skipped(tmp_path):
    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    calendar = provider / "calendars" / "day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2026-11-20\n2026-11-26\n", encoding="utf-8")
    features = provider / "features"
    bad = features / "sh600000"
    bad.mkdir(parents=True)
    (bad / "close.day.bin").write_bytes(b"\x00\x00")
    (provider / "instruments").mkdir()
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    (csv_dir / "SH600000.csv").write_text(
        "date,open,high,low,close,volume,factor,change\n"
        "2026-11-26,1,1,1,2,1,1,1\n"
        "2026-11-27,1,1,1,2,1,1,1\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="truncated feature file"):
        run_with_timeout(lambda: fallback._dump_bin_update(csv_dir, provider))
    assert "2026-11-27" not in calendar.read_text(encoding="utf-8")


@pytest.mark.parametrize("header", [float("nan"), float("inf")])
def test_a_non_finite_bin_header_is_refused(tmp_path, header):
    import struct

    from ashare_lab.data import fallback

    provider = tmp_path / "cn_data"
    calendar = provider / "calendars" / "day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2026-11-20\n2026-11-26\n", encoding="utf-8")
    features = provider / "features" / "sh600000"
    features.mkdir(parents=True)
    (features / "close.day.bin").write_bytes(struct.pack("<ff", header, 1.0))
    (provider / "instruments").mkdir()
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    (csv_dir / "SH600000.csv").write_text(
        "date,open,high,low,close,volume,factor,change\n"
        "2026-11-26,1,1,1,2,1,1,1\n"
        "2026-11-27,1,1,1,2,1,1,1\n", encoding="utf-8")
    before = (features / "close.day.bin").read_bytes()

    with pytest.raises(RuntimeError, match="invalid bin header"):
        run_with_timeout(lambda: fallback._dump_bin_update(csv_dir, provider))
    assert (features / "close.day.bin").read_bytes() == before



def _pending_record(tmp_path, provider, *, current, incoming, backup=".cn_data_prev_1_abc123def456",
                    staging=".cn_data_staging_1_abc123def456",
                    retired=".cn_data_staged_1_abc123def456", previous=None):
    record = tmp_path / ".cn_data_swap.json"
    payload = {"schema": 1, "provider": str(provider), "phase": "pending",
               "current": current, "previous": previous, "incoming": incoming,
               "staging": staging, "backup": backup, "retired": retired}
    record.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    record.chmod(0o600)
    return record


def _old_generation(tmp_path, update):
    backup = tmp_path / ".cn_data_prev_1_abc123def456"
    backup.mkdir()
    (backup / "generation").write_text("old", encoding="utf-8")
    incoming_dir = tmp_path / ".cn_data_staging_1_abc123def456"
    incoming_dir.mkdir()
    (incoming_dir / "generation").write_text("new", encoding="utf-8")
    return backup, update._directory_id(backup), update._directory_id(incoming_dir)


def test_recovery_restores_the_generation_a_crash_left_in_backup(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    backup, current, incoming = _old_generation(tmp_path, update)
    _pending_record(tmp_path, provider, current=current, incoming=incoming)

    action = update.recover_pending(provider)

    assert "restored" in action
    assert (provider / "generation").read_text(encoding="utf-8") == "old"
    ready = json.loads((tmp_path / ".cn_data_swap.json").read_text(encoding="utf-8"))
    assert ready["phase"] == "ready" and ready["current"] == current
    # The interrupted run's staging copy must not survive, or the next scan refuses.
    assert not (tmp_path / ".cn_data_staging_1_abc123def456").exists()


def test_recovery_keeps_the_predecessor_the_interrupted_run_inherited(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    backup, current, incoming = _old_generation(tmp_path, update)
    kept = tmp_path / ".cn_data_prev"
    kept.mkdir()
    (kept / "generation").write_text("older", encoding="utf-8")
    predecessor = update._directory_id(kept)
    _pending_record(tmp_path, provider, current=current, incoming=incoming, previous=predecessor)

    update.recover_pending(provider)

    ready = json.loads((tmp_path / ".cn_data_swap.json").read_text(encoding="utf-8"))
    assert ready["previous"] == predecessor
    assert (kept / "generation").read_text(encoding="utf-8") == "older"



def test_recovery_refuses_a_previous_the_disk_does_not_hold(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    backup, current, incoming = _old_generation(tmp_path, update)
    _pending_record(tmp_path, provider, current=current, incoming=incoming, previous=[1, 2])

    with pytest.raises(update.ProviderStateError, match="not the one on disk"):
        update.recover_pending(provider)
    # Refused before anything moves.
    assert not provider.exists()
    assert (backup / "generation").read_text(encoding="utf-8") == "old"



def test_recovery_refuses_a_backup_whose_identity_is_not_current(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    backup, current, incoming = _old_generation(tmp_path, update)
    _pending_record(tmp_path, provider, current=[9, 9], incoming=incoming, backup=backup.name)

    with pytest.raises(update.ProviderStateError, match="not the generation the record calls current"):
        update.recover_pending(provider)
    assert not provider.exists()
    assert (backup / "generation").read_text(encoding="utf-8") == "old"


def test_recovery_refuses_while_another_writer_holds_the_lock(tmp_path, monkeypatch):
    import threading

    update = load_update()
    provider = tmp_path / "cn_data"
    backup, current, incoming = _old_generation(tmp_path, update)
    _pending_record(tmp_path, provider, current=current, incoming=incoming)
    real_lock = update.provider_lock
    monkeypatch.setattr(
        update, "provider_lock",
        lambda p, *, exclusive: real_lock(p, exclusive=exclusive, timeout=0.2))
    held, done = threading.Event(), threading.Event()

    def holder():
        with real_lock(provider, exclusive=True, timeout=5):
            held.set()
            done.wait(10)

    worker = threading.Thread(target=holder, daemon=True)
    worker.start()
    assert held.wait(5)
    try:
        with pytest.raises(update.ProviderStateError, match="provider busy"):
            update.recover_pending(provider)
    finally:
        done.set()
        worker.join(5)
    assert not provider.exists()



def test_recovery_clears_a_staging_container_with_a_top_directory(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    backup = tmp_path / ".cn_data_prev_1_abc123def456"
    backup.mkdir()
    (backup / "generation").write_text("old", encoding="utf-8")
    staging = tmp_path / ".cn_data_staging_1_abc123def456"
    inner = staging / "qlib_bin"
    inner.mkdir(parents=True)
    (inner / "generation").write_text("new", encoding="utf-8")
    _pending_record(tmp_path, provider, current=update._directory_id(backup),
                    incoming=update._directory_id(inner))

    action = update.recover_pending(provider)

    assert "restored" in action
    assert not staging.exists()


def test_recovery_keeps_a_staging_container_it_does_not_own(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    backup, current, incoming = _old_generation(tmp_path, update)
    stranger = tmp_path / ".cn_data_staging_1_abc123def456" / "other"
    stranger.mkdir(parents=True)
    _pending_record(tmp_path, provider, current=current, incoming=[7, 7])

    action = update.recover_pending(provider)
    # A container that does not hold the incoming generation is left in place.
    assert "restored" in action
    assert stranger.exists()



def test_recovery_refuses_a_previous_whose_inode_is_not_the_one_recorded(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    backup, current, incoming = _old_generation(tmp_path, update)
    kept = tmp_path / ".cn_data_prev"
    kept.mkdir()
    (kept / "generation").write_text("older", encoding="utf-8")
    # The directory is present, but it is not the generation the record names.
    _pending_record(tmp_path, provider, current=current, incoming=incoming, previous=[3, 4])

    with pytest.raises(update.ProviderStateError, match="not the one on disk"):
        update.recover_pending(provider)
    assert not provider.exists()
    assert (kept / "generation").read_text(encoding="utf-8") == "older"


def test_recovery_keeps_a_nested_staging_container_with_the_wrong_inode(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    backup = tmp_path / ".cn_data_prev_1_abc123def456"
    backup.mkdir()
    (backup / "generation").write_text("old", encoding="utf-8")
    # One child directory, and it is not the generation the record names.
    staging = tmp_path / ".cn_data_staging_1_abc123def456"
    inner = staging / "qlib_bin"
    inner.mkdir(parents=True)
    (inner / "generation").write_text("stranger", encoding="utf-8")
    _pending_record(tmp_path, provider, current=update._directory_id(backup), incoming=[5, 6])

    action = update.recover_pending(provider)

    assert "restored" in action
    assert (inner / "generation").read_text(encoding="utf-8") == "stranger"



def test_recovery_refuses_a_null_previous_while_the_predecessor_remains(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    backup, current, incoming = _old_generation(tmp_path, update)
    kept = tmp_path / ".cn_data_prev"
    kept.mkdir()
    (kept / "generation").write_text("older", encoding="utf-8")
    _pending_record(tmp_path, provider, current=current, incoming=incoming, previous=None)

    with pytest.raises(update.ProviderStateError, match="still on disk"):
        update.recover_pending(provider)
    assert not provider.exists()
    assert (kept / "generation").read_text(encoding="utf-8") == "older"


def test_recovery_refuses_a_protocol_name_with_non_ascii_digits(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    weird = tmp_path / ".cn_data_prev_١٢٣_abc123def456"
    weird.mkdir()
    (weird / "generation").write_text("foreign", encoding="utf-8")
    staging = tmp_path / ".cn_data_staging_1_abc123def456"
    staging.mkdir()
    _pending_record(tmp_path, provider, current=update._directory_id(weird),
                    incoming=update._directory_id(staging), backup=weird.name)

    with pytest.raises(update.ProviderStateError, match="refusing to recover"):
        update.recover_pending(provider)
    assert not provider.exists()
    assert (weird / "generation").read_text(encoding="utf-8") == "foreign"


def test_recovery_leaves_a_symlinked_staging_container(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    backup, current, incoming = _old_generation(tmp_path, update)
    real = tmp_path / "real-staging"
    real.mkdir()
    (real / "generation").write_text("keep", encoding="utf-8")
    link = tmp_path / ".cn_data_staging_9_abc123def456"
    link.symlink_to(real.name, target_is_directory=True)
    _pending_record(tmp_path, provider, current=current, incoming=update._directory_id(real), staging=link.name)

    action = update.recover_pending(provider)

    assert "restored" in action
    assert link.is_symlink()
    assert (real / "generation").read_text(encoding="utf-8") == "keep"


def test_recovery_writes_exactly_the_ready_keys(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    backup, current, incoming = _old_generation(tmp_path, update)
    _pending_record(tmp_path, provider, current=current, incoming=incoming)

    update.recover_pending(provider)

    ready = json.loads((tmp_path / ".cn_data_swap.json").read_text(encoding="utf-8"))
    assert set(ready) == {"schema", "provider", "phase", "current", "previous"}


def test_recovery_refuses_a_dangling_record_link(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    record = tmp_path / ".cn_data_swap.json"
    record.symlink_to(tmp_path / "missing-record")

    with pytest.raises(update.ProviderStateError, match="cannot be a link"):
        update.recover_pending(provider)
    assert not provider.exists()
    assert record.is_symlink()



def test_recovery_keeps_a_staging_container_owned_by_someone_else(tmp_path, monkeypatch):
    update = load_update()
    provider = tmp_path / "cn_data"
    backup = tmp_path / ".cn_data_prev_1_abc123def456"
    backup.mkdir()
    (backup / "generation").write_text("old", encoding="utf-8")
    staging = tmp_path / ".cn_data_staging_1_abc123def456"
    inner = staging / "qlib_bin"
    inner.mkdir(parents=True)
    (inner / "generation").write_text("new", encoding="utf-8")
    real = update._safe_directory_id

    def foreign_container(path):
        if path == staging:
            return None
        return real(path)

    monkeypatch.setattr(update, "_safe_directory_id", foreign_container)
    _pending_record(tmp_path, provider, current=update._directory_id(backup),
                    incoming=update._directory_id(inner))

    action = update.recover_pending(provider)

    assert "restored" in action
    assert (inner / "generation").read_text(encoding="utf-8") == "new"


def test_recovery_leaves_a_symlinked_staging_whose_child_is_incoming(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    backup = tmp_path / ".cn_data_prev_1_abc123def456"
    backup.mkdir()
    (backup / "generation").write_text("old", encoding="utf-8")
    real = tmp_path / "real-staging"
    inner = real / "qlib_bin"
    inner.mkdir(parents=True)
    (inner / "generation").write_text("keep", encoding="utf-8")
    link = tmp_path / ".cn_data_staging_9_abc123def456"
    link.symlink_to(real.name, target_is_directory=True)
    _pending_record(tmp_path, provider, current=update._directory_id(backup),
                    incoming=update._directory_id(inner), staging=link.name)

    action = update.recover_pending(provider)

    assert "restored" in action
    assert link.is_symlink()
    assert (inner / "generation").read_text(encoding="utf-8") == "keep"


def test_recovery_refuses_a_finished_publish_instead_of_guessing(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("new", encoding="utf-8")
    backup, current, incoming = _old_generation(tmp_path, update)
    _pending_record(tmp_path, provider, current=current, incoming=incoming)

    with pytest.raises(update.ProviderStateError, match="nothing to restore"):
        update.recover_pending(provider)
    assert (provider / "generation").read_text(encoding="utf-8") == "new"
    assert backup.exists()


def test_recovery_refuses_a_backup_the_record_does_not_name(tmp_path):
    update = load_update()
    provider = tmp_path / "cn_data"
    backup, current, incoming = _old_generation(tmp_path, update)
    other = tmp_path / ".cn_data_prev_9_ffffffffffff"
    other.write_text("x", encoding="utf-8")
    _pending_record(tmp_path, provider, current=[1, 2], incoming=incoming,
                    backup=other.name)

    with pytest.raises(update.ProviderStateError, match="refusing to recover"):
        update.recover_pending(provider)
    assert not provider.exists() and backup.exists()


@pytest.mark.parametrize("bad", ["", "..", "/tmp", "other_name", ".cn_data_prev", ".cn_data_prev_1_abc"])
def test_recovery_refuses_a_record_whose_names_escape_the_protocol(tmp_path, bad):
    update = load_update()
    provider = tmp_path / "cn_data"
    backup, current, incoming = _old_generation(tmp_path, update)
    _pending_record(tmp_path, provider, current=current, incoming=incoming, backup=bad)

    with pytest.raises(update.ProviderStateError, match="refusing to recover"):
        update.recover_pending(provider)
    assert not provider.exists() and backup.exists()
