"""Real-file swap isolation, refused recovery and operation rollback."""

from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
import os
from pathlib import Path
import subprocess

from tests.swap_state import within
import sys
import tarfile
import time

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "ashare_lab/data/update.py"
CHILD_DEADLINE = 15
# Children load the module by path, but its absolute imports must resolve to the
# same tree the test lives in -- never to a stale installed copy.
CHILD_ENV = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}


# This child tests sibling isolation only; Qlib validation has its own real-path
# test. Tar extraction, state records, locks, renames and rollback remain real.
CHILD = r'''
import importlib.util
import sys, time
from pathlib import Path
module_file, tar, provider, ready, release, deadline = sys.argv[1:]
spec = importlib.util.spec_from_file_location('swap_subject', module_file)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module._validate_provider = lambda *a: None
real_rename = Path.rename


def rename(source, target):
    if str(target) == provider and '_prev_' not in source.name:
        Path(ready).write_text('paused-after-backup')
        while not Path(release).exists():
            if time.monotonic() > float(deadline):
                raise RuntimeError('parent did not release')
            time.sleep(0.01)
        raise OSError('injected final publish failure')
    return real_rename(source, target)

Path.rename = rename
try:
    module._extract_and_swap(Path(tar), Path(provider))
except OSError as error:
    assert str(error) == 'injected final publish failure'
else:
    raise AssertionError('publish failure was not reached')
'''


def _load_update():
    spec = spec_from_file_location("swap_subject_under_test", MODULE)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    # External Qlib availability only. Readability failures are exercised in
    # test_update_retention; this file targets filesystem and lock behavior.
    setattr(module, "_validate_provider", lambda *a: None)
    return module


def make_tar(path, files, nested):
    prefix = "cn_data/" if nested else ""
    with tarfile.open(path, "w") as stream:
        for name, text in files.items():
            raw = text.encode()
            item = tarfile.TarInfo(prefix + name)
            item.size = len(raw)
            stream.addfile(item, io.BytesIO(raw))


def make_provider(root, marker):
    root.mkdir(parents=True)
    (root / "generation").write_text(marker)


def leftovers(parent):
    return sorted(p.name for p in parent.iterdir() if p.name.startswith(".") and any(
        kind in p.name for kind in ("_staging_", "_staged_", "_prev_")
    ))


def record_artifacts(parent):
    """The swap record and its temporaries; a refusal must leave none behind."""
    return sorted(p.name for p in parent.iterdir()
                  if "_swap.json" in p.name)


def snapshot(parent):
    # The protocol may create its stable lock before inspecting state. Every
    # other entry participates: file bytes and permission bits, directory names
    # and modes, symlink targets. A structural side effect cannot slip past a
    # refusal assertion.
    seen = {}
    for path in parent.rglob("*"):
        rel = str(path.relative_to(parent))
        if path.name == ".cn_data.lock":
            continue
        if path.is_symlink():
            seen[rel] = f"link:{os.readlink(path)}"
        elif path.is_dir():
            seen[rel] = f"dir:{path.stat().st_mode:o}"
        else:
            seen[rel] = (path.read_bytes(), path.stat().st_mode & 0o777)
    return seen


@pytest.mark.parametrize("nested", [False, True])
def test_failed_publish_restores_its_own_provider(tmp_path, nested):
    a, b = tmp_path / "a", tmp_path / "b"
    make_provider(a, "old-a")
    make_provider(b, "old-b")
    tar_a, tar_b = tmp_path / "a.tar", tmp_path / "b.tar"
    make_tar(tar_a, {"generation": "new-a"}, nested)
    make_tar(tar_b, {"generation": "new-b"}, nested)
    ready, release = tmp_path / "ready", tmp_path / "release"
    proc = subprocess.Popen(
        [sys.executable, "-B", "-c", CHILD, str(MODULE), str(tar_a), str(a),
         str(ready), str(release), str(time.monotonic() + 2 * CHILD_DEADLINE)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=CHILD_ENV,
        cwd=str(tmp_path),
    )
    try:
        deadline = time.monotonic() + 2 * CHILD_DEADLINE
        while not ready.exists():
            assert proc.poll() is None, "child exited before backup checkpoint"
            assert time.monotonic() < deadline, "child never paused after backup"
            time.sleep(0.01)
        backups = [p for p in tmp_path.iterdir() if "_prev_" in p.name]
        assert len(backups) == 1
        with within(CHILD_DEADLINE):
            _load_update()._extract_and_swap(tar_b, b)
    finally:
        release.touch()
        try:
            stdout, stderr = proc.communicate(timeout=CHILD_DEADLINE)
        except subprocess.TimeoutExpired:
            proc.terminate()
            stdout, stderr = proc.communicate(timeout=5)
    assert proc.returncode == 0, (stdout, stderr)
    assert (a / "generation").read_text() == "old-a"
    assert (b / "generation").read_text() == "new-b"
    assert (tmp_path / ".b_prev/generation").read_text() == "old-b"
    assert not (tmp_path / ".a_prev").exists()
    assert leftovers(tmp_path) == []
    # A rollback that restored files but left the record pending would pass every
    # assertion above, so check the record itself.
    own = tmp_path / ".a_swap.json"
    assert own.exists(), "the rolled-back provider must keep its own record"
    assert json.loads(own.read_text())["phase"] == "ready"
    assert (tmp_path / ".b_swap.json").exists()


def test_concurrent_siblings_in_one_process_keep_separate_staging(tmp_path):
    update = _load_update()
    roots = {key: tmp_path / key for key in ("a", "b")}
    tars = {}
    for key, root in roots.items():
        make_provider(root, f"old-{key}")
        tars[key] = tmp_path / f"{key}.tar"
        make_tar(tars[key], {"generation": f"new-{key}"}, False)
    with ThreadPoolExecutor(max_workers=2) as pool:
        with within(120):
            list(pool.map(lambda key: update._extract_and_swap(tars[key], roots[key]), roots))
    for key, root in roots.items():
        assert (root / "generation").read_text() == f"new-{key}"
        assert (tmp_path / f".{key}_prev/generation").read_text() == f"old-{key}"
    assert leftovers(tmp_path) == []


def test_concurrent_refresh_of_one_provider_never_corrupts_or_leaks(tmp_path):
    update = _load_update()
    provider = tmp_path / "cn_data"
    make_provider(provider, "old")
    tars = {}
    for marker in ("new-1", "new-2"):
        tars[marker] = tmp_path / f"{marker}.tar"
        make_tar(tars[marker], {"generation": marker}, False)
    with ThreadPoolExecutor(max_workers=2) as pool:
        with within(120):
            list(pool.map(lambda key: update._extract_and_swap(tars[key], provider), tars))
    actual = {(provider / "generation").read_text(), (tmp_path / ".cn_data_prev/generation").read_text()}
    assert actual == {"new-1", "new-2"}
    assert leftovers(tmp_path) == []
    record_path = next(tmp_path.rglob(".cn_data_swap.json"))
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["phase"] == "ready"
    assert record["current"] == update._directory_id(provider)
    assert record["previous"] == update._directory_id(tmp_path / ".cn_data_prev")


@pytest.mark.parametrize("nested", [False, True])
def test_success_preserves_unrelated_files_and_reclaims_space(tmp_path, nested):
    provider = tmp_path / "cn_data"
    make_provider(provider, "old")
    (tmp_path / "unrelated.txt").write_text("keep")
    tar = tmp_path / "new.tar"
    make_tar(tar, {"generation": "new"}, nested)
    _load_update()._extract_and_swap(tar, provider)
    assert (provider / "generation").read_text() == "new"
    assert (tmp_path / "unrelated.txt").read_text() == "keep"
    assert (tmp_path / ".cn_data_prev/generation").read_text() == "old"
    assert leftovers(tmp_path) == []


@pytest.mark.parametrize("site", ["backup", "publish"])
def test_failed_rename_restores_provider_and_cleans_owned_staging(tmp_path, monkeypatch, site):
    provider = tmp_path / "cn_data"
    make_provider(provider, "old")
    tar = tmp_path / "new.tar"
    make_tar(tar, {"generation": "new"}, False)
    update = _load_update()
    real_rename = Path.rename

    def rename(source, target):
        if (site == "backup" and "_prev_" in Path(target).name) or (
            site == "publish" and Path(target) == provider and "_staging_" in source.name
        ):
            raise OSError("injected rename failure")
        return real_rename(source, target)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(OSError, match="injected rename"):
        update._extract_and_swap(tar, provider)
    assert (provider / "generation").read_text() == "old"
    assert leftovers(tmp_path) == []
    assert json.loads((tmp_path / ".cn_data_swap.json").read_text())["phase"] == "ready"


@pytest.mark.parametrize("missing", [False, True])
def test_unknown_backup_blocks_refresh_even_when_old_or_provider_is_missing(tmp_path, missing):
    provider = tmp_path / "cn_data"
    if not missing:
        make_provider(provider, "current")
    backup = tmp_path / ".cn_data_prev_999999_abcdef012345"
    make_provider(backup, "only-copy" if missing else "abandoned")
    old = time.time() - 5 * 24 * 60 * 60
    os.utime(backup, (old, old))
    tar = tmp_path / "new.tar"
    make_tar(tar, {"generation": "new"}, False)
    before = snapshot(tmp_path)
    with pytest.raises(RuntimeError, match="unresolved"):
        _load_update()._extract_and_swap(tar, provider)
    assert snapshot(tmp_path) == before
    assert provider.exists() is not missing


def test_failed_promotion_keeps_the_recovery_copy_and_refuses_reuse(tmp_path, monkeypatch):
    provider = tmp_path / "cn_data"
    make_provider(provider, "old")
    tar = tmp_path / "new.tar"
    make_tar(tar, {"generation": "new"}, False)
    update = _load_update()
    real_rename = Path.rename

    def rename(source, target):
        if Path(target).name == ".cn_data_prev":
            raise OSError("cannot publish the previous generation")
        return real_rename(source, target)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(OSError, match="cannot publish"):
        update._extract_and_swap(tar, provider)
    assert (provider / "generation").read_text() == "new"
    backups = list(tmp_path.glob(".cn_data_prev_*"))
    assert len(backups) == 1 and (backups[0] / "generation").read_text() == "old"
    before = snapshot(tmp_path)
    with pytest.raises(RuntimeError, match="unresolved"):
        update._extract_and_swap(tar, provider)
    assert snapshot(tmp_path) == before


def test_publish_failure_after_another_writer_never_overwrites_either_copy(tmp_path, monkeypatch):
    provider = tmp_path / "cn_data"
    make_provider(provider, "old")
    tar = tmp_path / "new.tar"
    make_tar(tar, {"generation": "new"}, False)
    update = _load_update()
    real_rename = Path.rename

    def rename(source, target):
        if Path(target) == provider and "_staging_" in source.name:
            make_provider(provider, "other")
            raise OSError("publish failed")
        return real_rename(source, target)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(OSError, match="publish failed"):
        update._extract_and_swap(tar, provider)
    assert (provider / "generation").read_text() == "other"
    copies = sorted(p.read_text() for p in tmp_path.rglob("generation"))
    assert copies == ["new", "old", "other"]
    pending = json.loads((tmp_path / ".cn_data_swap.json").read_text())
    assert pending["phase"] == "pending"
    # The intent names the tree it was about to publish; without it a recovery
    # cannot tell which directory the record is pending on.
    assert isinstance(pending["incoming"], list) and len(pending["incoming"]) == 2
    assert pending["staging"] and pending["backup"] and pending["retired"]


def test_sibling_with_extended_name_is_not_claimed_or_blocked(tmp_path):
    sibling = tmp_path / ".cn_data_staging_999999_staging_4242_cafebabe0011"
    make_provider(sibling, "sibling")
    provider = tmp_path / "cn_data"
    make_provider(provider, "old")
    tar = tmp_path / "new.tar"
    make_tar(tar, {"generation": "new"}, False)
    _load_update()._extract_and_swap(tar, provider)
    assert (sibling / "generation").read_text() == "sibling"
    assert (provider / "generation").read_text() == "new"
    assert set(leftovers(tmp_path)) == {sibling.name}


@pytest.mark.parametrize("suffix", ["orphan.keep", "orphan.old", "previous.keep", "previous.old"])
def test_legacy_recovery_slots_refuse_new_rotation_without_deleting(tmp_path, suffix):
    provider = tmp_path / "cn_data"
    make_provider(provider, "current")
    make_provider(tmp_path / f".cn_data_{suffix}", "recover")
    tar = tmp_path / "new.tar"
    make_tar(tar, {"generation": "new"}, False)
    before = snapshot(tmp_path)
    with pytest.raises(RuntimeError, match="unresolved"):
        _load_update()._extract_and_swap(tar, provider)
    assert snapshot(tmp_path) == before


def test_swap_creates_a_missing_parent_directory(tmp_path):
    update = _load_update()
    provider = tmp_path / "nested" / "deeper" / "cn_data"
    tar = tmp_path / "new.tar"
    make_tar(tar, {"generation": "new"}, False)

    update._extract_and_swap(tar, provider)

    assert (provider / "generation").read_text() == "new"
    record_path = provider.parent / ".cn_data_swap.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["phase"] == "ready"
    assert record["current"] == update._directory_id(provider)
    assert record["previous"] is None
    assert Path(record["provider"]) == provider
    protocol_leftovers = [p.name for p in tmp_path.rglob("*")
                          if "staging" in p.name or "backup" in p.name]
    assert protocol_leftovers == []


def test_empty_archive_is_refused(tmp_path):
    provider = tmp_path / "cn_data"
    make_provider(provider, "old")
    tar = tmp_path / "empty.tar"
    with tarfile.open(tar, "w"):
        pass
    with pytest.raises(RuntimeError, match="no files"):
        _load_update()._extract_and_swap(tar, provider)
    assert (provider / "generation").read_text() == "old"
    assert leftovers(tmp_path) == []
    assert record_artifacts(tmp_path) == []
