"""Download identity, release selection and refused recovery states."""

from importlib.util import module_from_spec, spec_from_file_location
import hashlib
import io
import json
import re
from pathlib import Path
import subprocess
import tarfile
from types import SimpleNamespace

import pytest
import requests
from tests.swap_state import ready_state

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "ashare_lab/data/update.py"


def load():
    spec = spec_from_file_location("update_paths_under_test", MODULE)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Response:
    def __init__(self, *, status_code=200, payload=b"", headers=None, body=None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        self._body = body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size):
        for start in range(0, len(self._payload), chunk_size):
            yield self._payload[start:start + chunk_size]

    def json(self):
        return self._body

    def close(self):
        pass


def manifest_for(body, tag="2026-11-20"):
    return {"release_tag": tag, "target_trade_date": tag,
            "archive_size_bytes": len(body),
            "archive_sha256": "sha256:" + hashlib.sha256(body).hexdigest()}


def test_release_tag_prefers_the_authenticated_cli(monkeypatch):
    update = load()
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout="2026-11-20\n")

    monkeypatch.setattr(update.subprocess, "run", fake_run)
    monkeypatch.setattr(update.requests, "get", lambda *a, **k: pytest.fail("API used"))
    assert update._latest_release_tag("owner/repo") == "2026-11-20"
    assert calls and calls[0][:2] == ["gh", "api"]


@pytest.mark.parametrize("failure", [FileNotFoundError(), subprocess.TimeoutExpired("gh", 30)])
def test_release_tag_falls_back_to_the_api(monkeypatch, failure):
    update = load()

    def fake_run(argv, **kwargs):
        raise failure

    monkeypatch.setattr(update.subprocess, "run", fake_run)
    monkeypatch.setattr(update.requests, "get", lambda *a, **k: Response(body={"tag_name": "2026-11-21"}))
    assert update._latest_release_tag("owner/repo") == "2026-11-21"


def test_release_tag_reports_none_on_rate_limit(monkeypatch):
    update = load()
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout=""))
    monkeypatch.setattr(update.requests, "get", lambda *a, **k: Response(status_code=403))
    assert update._latest_release_tag("owner/repo") is None


def test_release_tag_reports_none_on_request_error(monkeypatch):
    update = load()
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout=""))

    def boom(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(update.requests, "get", boom)
    assert update._latest_release_tag("owner/repo") is None


def test_download_url_names_the_release_asset():
    assert load()._download_url("owner/repo", "2026-11-20") == (
        "https://github.com/owner/repo/releases/download/2026-11-20/qlib_bin.tar.gz"
    )


def test_download_writes_the_whole_body(tmp_path, monkeypatch):
    update = load()
    monkeypatch.setattr(update.requests, "get", lambda *a, **k: Response(
        payload=b"x" * 10, headers={"Content-Length": "10"}))
    out = update._download_tarball("https://example.invalid/a.tar.gz", tmp_path)
    assert out == tmp_path / "qlib_bin.tar.gz" and out.read_bytes() == b"x" * 10


def test_download_resumes_from_an_existing_file(tmp_path, monkeypatch):
    update = load()
    out = tmp_path / "qlib_bin.tar.gz"
    out.write_bytes(b"head")
    seen = []

    def fake_get(url, headers=None, **kwargs):
        seen.append(headers)
        return Response(status_code=206, payload=b"tail",
                        headers={"Content-Length": "4", "Content-Range": "bytes 4-7/8"})

    monkeypatch.setattr(update.requests, "get", fake_get)
    update._download_tarball("https://example.invalid/a.tar.gz", tmp_path)
    assert seen == [{"Range": "bytes=4-"}]
    assert out.read_bytes() == b"headtail"


def test_download_accepts_a_complete_file_for_later_manifest_verification(tmp_path, monkeypatch):
    update = load()
    out = tmp_path / "qlib_bin.tar.gz"
    out.write_bytes(b"whole")
    monkeypatch.setattr(update.requests, "get", lambda *a, **k: Response(status_code=416))
    monkeypatch.setattr(update.requests, "head", lambda *a, **k: Response(headers={"Content-Length": "5"}))
    assert update._download_tarball("https://example.invalid/a.tar.gz", tmp_path) == out
    assert out.read_bytes() == b"whole"


def test_download_refuses_a_truncated_body(tmp_path, monkeypatch):
    update = load()
    monkeypatch.setattr(update.requests, "get", lambda *a, **k: Response(
        payload=b"short", headers={"Content-Length": "99"}))
    with pytest.raises(RuntimeError, match="incomplete download"):
        update._download_tarball("https://example.invalid/a.tar.gz", tmp_path)
    assert not (tmp_path / "qlib_bin.tar.gz").exists()


@pytest.mark.parametrize("name", [
    ".cn_data_staging_999999_deadbeef0011", ".cn_data_staging_0_deadbeef0011",
    ".cn_data_staging_99999999999999999999_abcdef012345",
])


def test_unknown_pid_names_never_authorize_deletion_or_signal_a_process(tmp_path, name):
    update = load()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    unknown = tmp_path / name
    unknown.mkdir()
    (unknown / "original").write_text("keep")

    with pytest.raises(update.ProviderStateError, match="unresolved"):
        ready_state(update, provider)
    assert (unknown / "original").read_text() == "keep"
    # Nothing was renamed away or created beside it either.
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(["cn_data", name])


def test_file_that_matches_a_swap_directory_refuses_adoption(tmp_path):
    update = load()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    decoy = tmp_path / ".cn_data_staging_999999_deadbeef0011"
    decoy.write_text("not a directory")
    with pytest.raises(update.ProviderStateError, match="unresolved"):
        ready_state(update, provider)
    assert decoy.read_text() == "not a directory"


def test_enumeration_failure_refuses_without_changing_provider(tmp_path, monkeypatch):
    update = load()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("old")
    real_iterdir = Path.iterdir

    def unreadable(path):
        if path == tmp_path:
            raise OSError("cannot enumerate parent")
        yield from real_iterdir(path)

    monkeypatch.setattr(Path, "iterdir", unreadable)
    with pytest.raises(OSError, match="cannot enumerate"):
        ready_state(update, provider)
    assert (provider / "generation").read_text() == "old"


def test_failed_rollback_keeps_original_at_pending_transaction_path(tmp_path, monkeypatch):
    update = load()
    monkeypatch.setattr(update, "_validate_provider", lambda *a: None)
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "generation").write_text("old")
    tarball = tmp_path / "new.tar"
    with tarfile.open(tarball, "w") as stream:
        item = tarfile.TarInfo("generation")
        item.size = 3
        stream.addfile(item, io.BytesIO(b"new"))
    original_rename = Path.rename

    def rename(source, target):
        if Path(target) == provider:
            raise OSError("publish and rollback both fail")
        return original_rename(source, target)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(OSError, match="publish and rollback"):
        update._extract_and_swap(tarball, provider)
    state = json.loads((tmp_path / ".cn_data_swap.json").read_text())
    assert state["phase"] == "pending" and not provider.exists()
    assert (tmp_path / state["backup"] / "generation").read_text() == "old"
    with pytest.raises(update.ProviderStateError, match="unresolved"):
        update._extract_and_swap(tarball, provider)


@pytest.mark.parametrize("entry", ["bootstrap", "refresh"])
def test_release_entry_verifies_identity_before_swap(tmp_path, monkeypatch, entry):
    update = load()
    from datetime import date
    calls = []
    body = b"whole downloaded archive"
    monkeypatch.setattr(update, "_latest_release_tag", lambda repo: "2026-11-20")
    monkeypatch.setattr(update, "latest_trading_day", lambda: date(2026, 11, 20))
    monkeypatch.setattr(update.requests, "get", lambda *a, **k: Response(body=manifest_for(body)))
    downloads = []

    def download(url, dest):
        downloads.append((url, dest))
        path = dest / update.ASSET_NAME
        path.write_bytes(body)
        return path

    verified = []
    events = []

    def verify(path, manifest):
        verified.append((path.read_bytes(), manifest["archive_sha256"]))
        events.append("verified")

    def swap(tar, uri, expected):
        calls.append((tar.read_bytes(), uri, expected))
        events.append("swap")

    monkeypatch.setattr(update, "_download_tarball", download)
    monkeypatch.setattr(update, "_verify_archive_identity", verify)
    monkeypatch.setattr(update, "_extract_and_swap", swap)
    provider = tmp_path / "cn_data"
    if entry == "bootstrap":
        assert update.bootstrap(provider) == provider
    else:
        assert update.daily_refresh(provider) == 0
    assert calls == [(body, provider, "2026-11-20")]
    assert verified == [(body, manifest_for(body)["archive_sha256"])]
    assert events == ["verified", "swap"]  # the name promises this order
    url, dest = downloads[0]
    assert "2026-11-20" in url and url.endswith(update.ASSET_NAME)


def test_bootstrap_returns_an_expanded_path(tmp_path, monkeypatch):
    update = load()
    home = tmp_path / "home"
    provider = home / "cn_data"
    provider.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(update, "_latest_release_tag", lambda repo: "2026-11-20")
    monkeypatch.setattr(update, "_release_manifest",
                        lambda repo, tag: {"archive_sha256": "0" * 64,
                                           "target_trade_date": "2026-11-20"})
    monkeypatch.setattr(update, "_download_url", lambda repo, tag: "https://example/x")
    monkeypatch.setattr(update, "_download_tarball",
                        lambda url, dest: (dest / "a.tar").write_bytes(b"") or dest / "a.tar")
    monkeypatch.setattr(update, "_verify_archive_identity", lambda path, manifest: None)
    monkeypatch.setattr(update, "_extract_and_swap", lambda tar, uri, date: None)
    monkeypatch.setattr(update, "_read_calendar_last_date", lambda uri: "2026-11-20")

    assert update.bootstrap(Path("~/cn_data")) == provider


def test_bootstrap_rejects_a_missing_release(tmp_path, monkeypatch):
    update = load()
    monkeypatch.setattr(update, "_latest_release_tag", lambda repo: None)
    with pytest.raises(RuntimeError, match="cannot determine latest release"):
        update.bootstrap(tmp_path / "cn_data")


def test_refresh_skips_when_data_is_current(tmp_path, monkeypatch):
    from datetime import date
    update = load()
    provider = tmp_path / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars/day.txt").write_text("2026-11-20\n")
    monkeypatch.setattr(update, "latest_trading_day", lambda: date(2026, 11, 20))
    monkeypatch.setattr(update, "_latest_release_tag", lambda repo: pytest.fail("tag fetched"))
    assert update.daily_refresh(provider) == 0


@pytest.mark.parametrize("tag", [None, "2026-11-19"])
def test_refresh_returns_stale_without_a_current_release(tmp_path, monkeypatch, tag):
    from datetime import date
    update = load()
    monkeypatch.setattr(update, "latest_trading_day", lambda: date(2026, 11, 20))
    monkeypatch.setattr(update, "_latest_release_tag", lambda repo: tag)
    assert update.daily_refresh(tmp_path / "cn_data") == 1


def test_manifest_target_behind_expected_day_skips_like_a_behind_tag(tmp_path, monkeypatch, caplog):
    from datetime import date
    update = load()
    monkeypatch.setattr(update, "latest_trading_day", lambda: date(2026, 11, 20))
    monkeypatch.setattr(update, "_latest_release_tag", lambda repo: "2026-11-20")
    manifest = dict(manifest_for(b"x"), target_trade_date="2026-11-19")
    monkeypatch.setattr(update.requests, "get", lambda *a, **k: Response(body=manifest))
    calls = []
    monkeypatch.setattr(update, "_download_tarball", lambda *a: calls.append(a))
    with caplog.at_level("WARNING"):
        assert update.daily_refresh(tmp_path / "cn_data") == 1
    assert calls == []
    assert "behind expected" in caplog.text


def test_remote_size_failure_is_not_a_completion_proof(tmp_path, monkeypatch):
    update = load()
    out = tmp_path / "qlib_bin.tar.gz"
    out.write_bytes(b"stale")

    def head_fails(*args, **kwargs):
        raise requests.ConnectionError("HEAD unavailable")

    calls = []

    def fake_get(url, headers=None, **kwargs):
        calls.append(headers)
        if headers:
            return Response(status_code=416)
        return Response(payload=b"FRESH", headers={"Content-Length": "5"})

    monkeypatch.setattr(update.requests, "head", head_fails)
    monkeypatch.setattr(update.requests, "get", fake_get)
    update._download_tarball("https://example.invalid/x.tar.gz", tmp_path)
    assert out.read_bytes() == b"FRESH"
    assert len(calls) == 2 and calls[1] is None


def test_out_of_range_without_a_remote_length_refetches(tmp_path, monkeypatch):
    update = load()
    out = tmp_path / "qlib_bin.tar.gz"
    out.write_bytes(b"stale")
    calls = []

    def fake_get(url, headers=None, **kwargs):
        calls.append(headers)
        if headers:
            return Response(status_code=416)
        return Response(payload=b"FRESH", headers={"Content-Length": "5"})

    monkeypatch.setattr(update.requests, "head", lambda *a, **k: Response(headers={}))
    monkeypatch.setattr(update.requests, "get", fake_get)
    update._download_tarball("https://example.invalid/x.tar.gz", tmp_path)
    assert out.read_bytes() == b"FRESH"
    assert len(calls) == 2 and calls[1] is None


@pytest.mark.parametrize("bad,expected", [
    ("[]", "unresolved provider state; recovery required"),
    ("{", "unreadable provider state; recovery required"),
    ('{"phase":"pending"}', "unresolved provider state; recovery required"),
    ('{"schema":1}', "unresolved provider state; recovery required"),
])
def test_unreadable_or_incomplete_state_is_not_treated_as_new_install(tmp_path, bad, expected):
    update = load()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    state = tmp_path / ".cn_data_swap.json"
    state.write_text(bad)
    state.chmod(0o600)
    with pytest.raises(RuntimeError, match=re.escape(expected)):
        ready_state(update, provider)
    assert state.read_text() == bad


def test_download_restarts_when_the_server_ignores_range(tmp_path, monkeypatch):
    update = load()
    out = tmp_path / "qlib_bin.tar.gz"
    out.write_bytes(b"head")
    seen = []

    def fake_get(url, headers=None, **kwargs):
        seen.append(dict(headers or {}))
        return Response(payload=b"whole", headers={"Content-Length": "5"})

    monkeypatch.setattr(update.requests, "get", fake_get)
    update._download_tarball("https://example.invalid/a.tar.gz", tmp_path)
    assert out.read_bytes() == b"whole" and seen == [{"Range": "bytes=4-"}]


@pytest.mark.parametrize("body", ["rate limited", None, [], 42, {}, {"tag_name": 123}])
def test_release_tag_reports_none_for_an_invalid_body(monkeypatch, body):
    update = load()
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout=""))
    monkeypatch.setattr(update.requests, "get", lambda *a, **k: Response(body=body))
    assert update._latest_release_tag("owner/repo") is None


def test_release_tag_falls_back_when_gh_succeeds_with_empty_output(monkeypatch):
    update = load()
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=" \n"))
    seen = []

    def fake_get(url, **kwargs):
        seen.append(url)
        return Response(body={"tag_name": "2026-11-24"})

    monkeypatch.setattr(update.requests, "get", fake_get)
    assert update._latest_release_tag("owner/repo") == "2026-11-24"
    assert "releases/latest" in seen[0]


def test_unparsable_length_is_not_used_as_an_integrity_proof(monkeypatch, tmp_path):
    update = load()
    monkeypatch.setattr(update.requests, "get", lambda *a, **k: Response(
        payload=b"PARTIAL", headers={"Content-Length": "not-a-number"}))
    out = update._download_tarball("https://example.invalid/x.tar.gz", tmp_path)
    with pytest.raises(RuntimeError, match="identity"):
        update._verify_archive_identity(out, manifest_for(b"complete input"))


def test_corrupt_tarball_leaves_provider_and_cleans_staging(tmp_path):
    update = load()
    provider = tmp_path / "cn_data"
    provider.mkdir()
    (provider / "marker").write_text("previous")
    tar = tmp_path / "qlib_bin.tar.gz"
    tar.write_bytes(b"not a tarball")
    with pytest.raises(tarfile.TarError):
        update._extract_and_swap(tar, provider)
    assert (provider / "marker").read_text() == "previous"
    assert not list(tmp_path.glob(".cn_data_staging_*"))


@pytest.mark.parametrize("headers", [
    {"Content-Length": "10", "Content-Range": "bytes 4-6/10"},
    {"Content-Range": "bytes 4-6/10"},
])


def test_truncated_resume_is_rejected(tmp_path, monkeypatch, headers):
    update = load()
    out = tmp_path / "qlib_bin.tar.gz"
    out.write_bytes(b"head")

    def fake_get(url, headers=None, **kwargs):
        assert headers == {"Range": "bytes=4-"}
        return response

    response = Response(status_code=206, payload=b"tai", headers=headers)
    monkeypatch.setattr(update.requests, "get", fake_get)
    with pytest.raises(RuntimeError, match="incomplete download"):
        update._download_tarball("https://example.invalid/a.tar.gz", tmp_path)
    assert not out.exists()


@pytest.mark.parametrize("content_range", ["bytes 2-5/6", None])
def test_invalid_resume_range_refetches_the_whole_asset(tmp_path, monkeypatch, content_range):
    update = load()
    out = tmp_path / "qlib_bin.tar.gz"
    out.write_bytes(b"head")
    calls = []

    def fake_get(url, headers=None, **kwargs):
        calls.append(headers)
        if headers:
            reply_headers = {"Content-Length": "4"}
            if content_range:
                reply_headers["Content-Range"] = content_range
            return Response(status_code=206, payload=b"WHOL", headers=reply_headers)
        return Response(payload=b"WHOLE", headers={"Content-Length": "5"})

    monkeypatch.setattr(update.requests, "get", fake_get)
    update._download_tarball("https://example.invalid/a.tar.gz", tmp_path)
    assert out.read_bytes() == b"WHOLE"
    assert len(calls) == 2 and calls[1] is None


def test_out_of_range_resume_refetches_from_scratch(tmp_path, monkeypatch):
    update = load()
    out = tmp_path / "qlib_bin.tar.gz"
    out.write_bytes(b"x" * 100)
    calls = []

    def fake_get(url, headers=None, **kwargs):
        calls.append(headers)
        return Response(status_code=416) if headers else Response(payload=b"GOOD", headers={"Content-Length": "4"})

    monkeypatch.setattr(update.requests, "head", lambda *a, **k: Response(headers={"Content-Length": "4"}))
    monkeypatch.setattr(update.requests, "get", fake_get)
    update._download_tarball("https://example.invalid/a.tar.gz", tmp_path)
    assert out.read_bytes() == b"GOOD"
    assert len(calls) == 2 and calls[1] is None


@pytest.mark.parametrize("tag", ["v1.2.3", "../../etc/passwd", "2026-1-1", "20261124"])
def test_malformed_release_tags_never_reach_a_url(monkeypatch, tag):
    update = load()
    requested = []
    monkeypatch.setattr(update.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=0, stdout=tag))

    def refuse(*args, **kwargs):
        requested.append(args)
        raise AssertionError("a malformed tag must not reach a request")

    monkeypatch.setattr(update.requests, "get", refuse)
    assert update._latest_release_tag("owner/repo") is None
    assert requested == []


def test_partial_content_at_offset_zero_is_aborted(tmp_path, monkeypatch):
    update = load()

    class Response:
        status_code = 206
        headers = {"Content-Range": "bytes 0-3/100"}

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=1):
            yield b"abcd"

    calls = []

    def get(*args, **kwargs):
        calls.append(args)
        return Response()

    monkeypatch.setattr(update.requests, "get", get)
    dest = tmp_path / "asset.tar.gz"
    with pytest.raises(RuntimeError, match="whole asset"):
        update._download_tarball("https://example.invalid/a.tar.gz", dest)
    # One exchange only: a second request would be a resume the partial body
    # cannot support.
    assert len(calls) == 1
    assert [p.name for p in tmp_path.iterdir()] == []


def test_manifest_decode_failure_stays_a_request_error(monkeypatch):
    update = load()
    import requests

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
            raise requests.exceptions.JSONDecodeError("truncated manifest", "", 0)

    monkeypatch.setattr(update.requests, "get", lambda *a, **k: Response())
    with pytest.raises(requests.exceptions.RequestException):
        update._release_manifest("chenditc/investment_data", "v1")


def test_restart_that_answers_with_partial_content_is_refused(tmp_path, monkeypatch):
    update = load()
    dest = tmp_path / "download"
    dest.mkdir()
    out = dest / update.ASSET_NAME
    out.write_bytes(b"x" * 4)

    calls = []

    class Response:
        def __init__(self, status, headers):
            self.status_code = status
            self.headers = headers

        def raise_for_status(self):
            return None

        def close(self):
            return None

        def iter_content(self, chunk_size):
            yield b"x" * 4

    def fake_get(url, headers=None, **kwargs):
        calls.append(dict(headers or {}))
        if len(calls) == 1:
            return Response(206, {"Content-Range": "bytes 9-12/13"})
        return Response(206, {"Content-Range": "bytes 0-3/4"})

    monkeypatch.setattr(update.requests, "get", fake_get)
    with pytest.raises(RuntimeError, match="cannot obtain the whole asset"):
        update._download_tarball("https://example.invalid/cn_data.tar.gz", dest)
    assert calls[1] == {}


def test_a_complete_body_is_written_to_the_destination(tmp_path, monkeypatch):
    update = load()

    class Response:
        status_code = 200
        headers = {}

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=1):
            yield b"abcd"

    monkeypatch.setattr(update.requests, "get", lambda *a, **k: Response())
    dest = tmp_path / "assets"
    dest.mkdir()
    update._download_tarball("https://example.invalid/a.tar.gz", dest)
    assert (dest / "qlib_bin.tar.gz").read_bytes() == b"abcd"
