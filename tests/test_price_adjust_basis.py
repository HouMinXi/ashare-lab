"""The daily write must keep one adjustment basis, not append a second one."""

from __future__ import annotations

import struct

import pandas as pd
import pytest

from ashare_lab.data.adjust import (
    PrevState,
    adjusted_return,
    next_factor,
    scale_prices,
    systemic_break,
)
from ashare_lab.data.fetcher import _apply_store_basis

# Real values from the store on 2026-10-08 and the raw tape on 2026-10-09,
# when the daily writer appended raw prices with factor 1.0.
PUDONG = PrevState(close=9.70 * 0.679638, factor=0.679638)
PUDONG_RAW_1008 = 9.70
PUDONG_RAW_1009 = 9.54


def _write_bin(path, first_slot: int, values: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = struct.pack("<f", float(first_slot))
    payload += b"".join(struct.pack("<f", float(v)) for v in values)
    path.write_bytes(payload)


def _provider(tmp_path, symbols: dict[str, tuple[float, float]], dates: list[str]):
    """A store holding one close/factor row per symbol on the last date."""
    root = tmp_path / "cn_data"
    cal = root / "calendars"
    cal.mkdir(parents=True, exist_ok=True)
    (cal / "day.txt").write_text("\n".join(dates) + "\n", encoding="utf-8")
    for symbol, (close, factor) in symbols.items():
        for field, value in (("close", close), ("factor", factor)):
            _write_bin(root / "features" / symbol.lower() / f"{field}.day.bin", 0, [value])
    return root


def _row(open_, high, low, close, pre_close):
    return pd.DataFrame(
        [
            {
                "date": "2026-10-09",
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": 1.0,
                "factor": 1.0,
                "change": 0.0,
                "pre_close": pre_close,
            }
        ]
    )


@pytest.mark.parametrize("factor", [0.0010101208, 0.5, 1.0])
def test_index_backfill_preserves_the_stored_price_scale(tmp_path, monkeypatch, factor):
    from ashare_lab.data.fallback import backfill_stale_indexes

    root = _provider(tmp_path, {"SH000852": (6505.3462 * factor, factor)}, ["2026-11-06"])
    for field in ("open", "high", "low"):
        _write_bin(root / "features/sh000852" / f"{field}.day.bin", 0, [6505.3462 * factor])
    _write_bin(root / "features/sh000852/volume.day.bin", 0, [90.0])
    before = {p.name: p.read_bytes() for p in (root / "features/sh000852").glob("*.bin")}
    (root / "instruments").mkdir()
    (root / "instruments/all.txt").write_text("SH000852\t2005-01-04\t2026-11-06\n")
    rows = pd.DataFrame([
        {"date": "2026-11-09", "open": 6580.1660, "high": 6612.0239,
         "low": 6499.7427, "close": 6499.7427, "volume": 100.0,
         "factor": 1.0, "change": -0.00086135},
        {"date": "2026-11-10", "open": 6590.4023, "high": 6625.5225,
         "low": 6560.5874, "close": 6579.3560, "volume": 110.0,
         "factor": 1.0, "change": 0.01224862},
    ])
    def fetch(symbols, start, end, session_size, *, index):
        assert (symbols, start, end, session_size, index) == (
            ["SH000852"], "2026-11-07", "2026-11-10", 1, True
        )
        return {"SH000852": rows}

    monkeypatch.setattr("ashare_lab.data.fallback._fetch_all_with_deadline", fetch)

    assert backfill_stale_indexes("2026-11-10", root) == ["SH000852"]

    from ashare_lab.data.store_state import read_field

    for field in ("open", "high", "low", "close"):
        stored = read_field(root, "SH000852", field)
        assert stored is not None
        _, values = stored
        assert values == pytest.approx(
            [6505.3462 * factor, *(rows[field].to_numpy() * factor)], rel=2e-7
        )
    stored = read_field(root, "SH000852", "factor")
    assert stored is not None
    assert stored[1] == pytest.approx([factor] * 3, rel=2e-7)
    volumes = read_field(root, "SH000852", "volume")
    assert volumes is not None
    assert volumes[1] == pytest.approx([90.0, 100.0, 110.0])
    for name, original in before.items():
        assert (root / "features/sh000852" / name).read_bytes().startswith(original)
    stored = read_field(root, "SH000852", "close")
    assert stored is not None
    closes = stored[1]
    assert closes[-2] / closes[-3] - 1 == pytest.approx(-0.00086135, abs=2e-7)


def test_index_backfill_continues_when_end_date_metadata_lags(tmp_path, monkeypatch):
    from ashare_lab.data.fallback import backfill_stale_indexes
    from ashare_lab.data.store_state import last_state, read_field

    root = _provider(tmp_path, {"SH000852": (6.5, 0.001)}, ["2026-11-06"])
    dates = root / "calendars/day.txt"
    dates.write_text("2026-11-06\n2026-11-09\n2026-11-10\n", encoding="utf-8")
    (root / "instruments").mkdir()
    metadata = "SH000852\t2005-01-04\t2026-11-06\nSZ000001\t2005-01-04\t2026-11-10\n"
    (root / "instruments/all.txt").write_text(metadata, encoding="utf-8")
    rows = _row(6500, 6500, 6500, 6500, 6500)
    rows["date"] = "2026-11-09"
    more = _row(6600, 6600, 6600, 6600, 6500)
    more["date"] = "2026-11-10"
    answers = iter([rows, pd.concat([rows, more], ignore_index=True)])
    calls = []

    def fetch(symbols, start, end, session_size, *, index):
        calls.append((symbols, start, end, session_size, index))
        return {"SH000852": next(answers)}

    monkeypatch.setattr("ashare_lab.data.fallback._fetch_all_with_deadline", fetch)

    assert backfill_stale_indexes("2026-11-09", root) == ["SH000852"]
    assert (root / "instruments/all.txt").read_text(encoding="utf-8") == metadata
    first = last_state(root, "SH000852")
    assert first is not None
    assert first[1] == "2026-11-09"

    assert backfill_stale_indexes("2026-11-10", root) == ["SH000852"]
    assert (root / "instruments/all.txt").read_text(encoding="utf-8") == metadata
    assert calls == [
        (["SH000852"], "2026-11-07", "2026-11-09", 1, True),
        (["SH000852"], "2026-11-07", "2026-11-10", 1, True),
    ]
    latest = last_state(root, "SH000852")
    closes = read_field(root, "SH000852", "close")
    factors = read_field(root, "SH000852", "factor")
    assert latest is not None and closes is not None and factors is not None
    assert latest[1] == "2026-11-10"
    assert closes[1] == pytest.approx([6.5, 6.5, 6.6])
    assert factors[1] == pytest.approx([0.001] * 3)


def test_index_backfill_refuses_unanchored_prices_before_writing(tmp_path, monkeypatch):
    from ashare_lab.data.fallback import backfill_stale_indexes

    root = tmp_path / "cn_data"
    (root / "instruments").mkdir(parents=True)
    (root / "instruments/all.txt").write_text("SH000852\t2005-01-04\t2026-11-06\n")
    monkeypatch.setattr("ashare_lab.data.fallback._fetch_all_with_deadline",
                        lambda *a, **kw: {"SH000852": _row(1, 1, 1, 1, 1)})
    monkeypatch.setattr("ashare_lab.data.fallback._dump_bin_update",
                        lambda *a, **kw: pytest.fail("wrote unanchored prices"))
    with pytest.raises(ValueError, match="SH000852: no stored close/factor"):
        backfill_stale_indexes("2026-11-10", root)


@pytest.mark.parametrize("case", ["unexpected", "stale-date", "old-rows"])
def test_index_backfill_checks_the_anchor_before_writing(tmp_path, monkeypatch, case):
    from ashare_lab.data.fallback import backfill_stale_indexes

    root = _provider(tmp_path, {"SH000852": (6.5, 0.001)}, ["2026-11-05", "2026-11-06"])
    (root / "instruments").mkdir()
    end = "2026-11-06" if case == "stale-date" else "2026-11-05"
    (root / "instruments/all.txt").write_text(f"SH000852\t2005-01-04\t{end}\n")
    rows = _row(6500, 6500, 6500, 6500, 6500)
    rows["date"] = "2026-11-05" if case == "old-rows" else "2026-11-09"
    symbol = "SH000300" if case == "unexpected" else "SH000852"
    monkeypatch.setattr("ashare_lab.data.fallback._fetch_all_with_deadline",
                        lambda *a, **kw: {symbol: rows})
    monkeypatch.setattr("ashare_lab.data.fallback._dump_bin_update",
                        lambda *a, **kw: pytest.fail("wrote invalid backfill"))
    if case == "old-rows":
        assert backfill_stale_indexes("2026-11-10", root) == []
    else:
        message = "unexpected index" if case == "unexpected" else "stored price date"
        with pytest.raises(ValueError, match=message):
            backfill_stale_indexes("2026-11-10", root)


# --- the arithmetic ---------------------------------------------------------


def test_no_corporate_action_leaves_the_factor_alone():
    assert next_factor(PUDONG, PUDONG_RAW_1008) == pytest.approx(PUDONG.factor, rel=1e-9)


def test_a_dividend_is_absorbed_by_the_factor():
    dividend = 0.44
    factor = next_factor(PUDONG, PUDONG_RAW_1008 - dividend)
    # The factor must move by exactly the ex-dividend ratio, so that the
    # adjusted series shows no drop on the ex date.
    assert factor == pytest.approx(PUDONG.factor * PUDONG_RAW_1008 / (PUDONG_RAW_1008 - dividend))
    assert factor > PUDONG.factor


def test_non_positive_inputs_are_refused():
    with pytest.raises(ValueError):
        next_factor(PrevState(close=1.0, factor=0.0), 1.0)
    with pytest.raises(ValueError):
        next_factor(PUDONG, 0.0)


def test_scale_prices_covers_every_price_field():
    scaled = scale_prices({"open": 9.7, "high": 9.74, "low": 9.54, "close": 9.54}, 0.679638)
    assert scaled["close"] == pytest.approx(6.4837, abs=1e-4)
    assert scaled["high"] > scaled["close"]
    assert scaled["low"] <= scaled["close"]


# --- the defect this change exists to remove --------------------------------


def test_the_day_after_a_basis_change_is_not_a_forty_percent_move(tmp_path):
    """2026-10-09 as it should be written: continuity, not a fake rally."""
    root = _provider(tmp_path, {"SH600000": (PUDONG.close, PUDONG.factor)}, ["2026-10-08"])
    rows = {"SH600000": _row(9.70, 9.74, 9.54, PUDONG_RAW_1009, PUDONG_RAW_1008)}

    out = _apply_store_basis(rows, "2026-10-09", root)
    written = out["SH600000"].iloc[0]

    assert written["factor"] == pytest.approx(PUDONG.factor)
    assert written["close"] == pytest.approx(PUDONG_RAW_1009 * PUDONG.factor, abs=1e-4)
    move = adjusted_return(PUDONG, float(written["close"]))
    assert abs(move) < 0.05, f"the written row still jumps {move:.2%}"

    # The old behaviour, kept as the reference the assertion above rules out.
    old_move = PUDONG_RAW_1009 / PUDONG.close - 1
    assert old_move > 0.40


def test_a_new_symbol_starts_its_own_series(tmp_path):
    root = _provider(tmp_path, {}, ["2026-10-08"])
    rows = {"SH600999": _row(10.0, 10.2, 9.9, 10.1, 10.0)}

    out = _apply_store_basis(rows, "2026-10-09", root)

    assert out["SH600999"].iloc[0]["factor"] == 1.0
    assert out["SH600999"].iloc[0]["close"] == 10.1


def test_a_rerun_writes_nothing_for_a_stored_day(tmp_path):
    """The day is already in the store; returning the raw row would rewrite it."""
    root = _provider(tmp_path, {"SH600000": (6.4837, PUDONG.factor)}, ["2026-10-09"])
    rows = {"SH600000": _row(9.70, 9.74, 9.54, 9.54, 9.70)}

    out = _apply_store_basis(rows, "2026-10-09", root)

    assert out == {}, "a stored day must not be handed back to the writer"


# --- the guard --------------------------------------------------------------


def test_systemic_break_flags_a_market_wide_fault():
    returns = {f"SH{600000 + i}": 0.45 for i in range(100)}
    assert len(systemic_break(returns)) == 100


def test_systemic_break_tolerates_a_single_outlier():
    returns = {f"SH{600000 + i}": 0.01 for i in range(5000)}
    returns["SH600000"] = 0.8
    assert systemic_break(returns) == []


def test_systemic_break_ignores_samples_too_small_to_judge():
    assert systemic_break({"SH600000": 0.9, "SH600001": 0.9}) == []


def test_a_broken_batch_is_refused_before_it_is_written(tmp_path):
    symbols = {f"SH{600000 + i:06d}": (10.0, 0.68) for i in range(100)}
    root = _provider(tmp_path, symbols, ["2026-10-08"])
    rows = {
        sym: _row(10.0, 10.0, 10.0, 20.0, 10.0) for sym in symbols
    }

    with pytest.raises(RuntimeError, match="refusing to write"):
        _apply_store_basis(rows, "2026-10-09", root)

# --- the closed paths the first review asked for ----------------------------


def test_a_nan_pre_close_is_refused_not_written(tmp_path):
    root = _provider(tmp_path, {"SH600000": (PUDONG.close, PUDONG.factor)}, ["2026-10-08"])
    rows = {"SH600000": _row(9.70, 9.74, 9.54, 9.54, float("nan"))}

    # The message names the input: the factor check downstream would also catch
    # a NaN, and a test that accepts either would not notice the first guard
    # being removed.
    with pytest.raises(ValueError, match="pre_close must be finite"):
        _apply_store_basis(rows, "2026-10-09", root)


def test_unreadable_history_is_refused_not_treated_as_new(tmp_path):
    """Files exist but hold nothing usable: guessing factor 1.0 is the defect."""
    root = tmp_path / "cn_data"
    (root / "calendars").mkdir(parents=True)
    (root / "calendars" / "day.txt").write_text("2026-10-08\n", encoding="utf-8")
    _write_bin(root / "features" / "sh600000" / "close.day.bin", 0, [float("nan")])
    _write_bin(root / "features" / "sh600000" / "factor.day.bin", 0, [PUDONG.factor])
    rows = {"SH600000": _row(9.70, 9.74, 9.54, 9.54, 9.70)}

    with pytest.raises(RuntimeError, match="no readable row"):
        _apply_store_basis(rows, "2026-10-09", root)


def test_a_truncated_bin_is_not_read_as_a_price(tmp_path):
    root = tmp_path / "cn_data"
    (root / "calendars").mkdir(parents=True)
    (root / "calendars" / "day.txt").write_text("2026-10-08\n", encoding="utf-8")
    field = root / "features" / "sh600000" / "close.day.bin"
    field.parent.mkdir(parents=True)
    field.write_bytes(struct.pack("<f", 0.0) + struct.pack("<f", 6.59) + b"\x00\x00")
    _write_bin(root / "features" / "sh600000" / "factor.day.bin", 0, [PUDONG.factor])

    from ashare_lab.data.store_state import last_state

    assert last_state(root, "SH600000") is None


def test_last_state_honours_a_non_zero_first_slot(tmp_path):
    root = tmp_path / "cn_data"
    (root / "calendars").mkdir(parents=True)
    (root / "calendars" / "day.txt").write_text(
        "\n".join(["2026-09-01", "2026-09-02", "2026-09-03"]) + "\n", encoding="utf-8"
    )
    _write_bin(root / "features" / "sh601318" / "close.day.bin", 2, [3.71])
    _write_bin(root / "features" / "sh601318" / "factor.day.bin", 2, [0.0704])

    from ashare_lab.data.store_state import last_state

    state, date = last_state(root, "SH601318")
    assert date == "2026-09-03"
    assert state.close == pytest.approx(3.71, abs=1e-6)


def test_field_drift_pairs_on_the_shared_slot(tmp_path):
    """A short factor file must not be paired with a later close value."""
    root = tmp_path / "cn_data"
    (root / "calendars").mkdir(parents=True)
    (root / "calendars" / "day.txt").write_text("2026-10-08\n2026-10-09\n", encoding="utf-8")
    _write_bin(root / "features" / "sh600000" / "close.day.bin", 0, [6.59, 6.90])
    _write_bin(root / "features" / "sh600000" / "factor.day.bin", 0, [0.679638])

    from ashare_lab.data.store_state import last_state

    state, date = last_state(root, "SH600000")
    assert date == "2026-10-08"
    assert state.close == pytest.approx(6.59, abs=1e-6)


def test_every_price_field_moves_with_the_factor(tmp_path):
    root = _provider(tmp_path, {"SH600000": (PUDONG.close, PUDONG.factor)}, ["2026-10-08"])
    rows = {"SH600000": _row(9.70, 9.74, 9.54, 9.54, 9.70)}

    written = _apply_store_basis(rows, "2026-10-09", root)["SH600000"].iloc[0]

    for field, raw in (("open", 9.70), ("high", 9.74), ("low", 9.54), ("close", 9.54)):
        assert written[field] == pytest.approx(raw * PUDONG.factor, abs=1e-4), field
    assert written["high"] >= written["close"] >= written["low"]


def test_no_corporate_action_keeps_the_factor_bit_identical():
    """The paper pipeline records a corporate action when the factor differs.

    Rounding in a real pre_close moves the ratio by a few 1e-8 every day. Without
    the tolerance those no-action days read as corporate actions and the paper
    book records one daily for every position it holds.
    """
    assert next_factor(PUDONG, PUDONG.raw_close) == PUDONG.factor
    nudged = PUDONG.raw_close * (1 + 3e-8)
    assert next_factor(PUDONG, nudged) == PUDONG.factor
    # A real action, two orders of magnitude larger, must still move it.
    assert next_factor(PUDONG, PUDONG.raw_close * 0.99) != PUDONG.factor


def test_guard_thresholds_are_pinned():
    from ashare_lab.data.adjust import (
        BREAK_RETURN,
        BREAK_SHARE,
        MIN_SYMBOLS_FOR_BREAK,
    )

    assert BREAK_RETURN == 0.30
    assert BREAK_SHARE == 0.05
    assert MIN_SYMBOLS_FOR_BREAK == 50

    # 4% of the market at 40%: under the share threshold, so it passes.
    soft = {f"SH{600000 + i}": 0.40 if i < 200 else 0.01 for i in range(5000)}
    assert systemic_break(soft) == []
    # 6% at 40%: a broken write.
    hard = {f"SH{600000 + i}": 0.40 if i < 300 else 0.01 for i in range(5000)}
    assert len(systemic_break(hard)) == 300
    # One name cannot trip it however extreme.
    assert systemic_break({"SH600000": 5.0, **{f"SZ{i:06d}": 0.0 for i in range(4999)}}) == []


# --- holes and re-runs (second review round) --------------------------------


def test_a_gap_behind_today_is_skipped_not_absorbed(tmp_path):
    """The store stopped at 11.02; the market moved to 11.00 by 11.05.

    Writing this row would fold three sessions of return into the factor. One
    symbol lagging is a suspension or a hole and is skipped with a warning; the
    market-wide version of the same shape is refused below.
    """
    root = _provider(tmp_path, {"SH600000": (10.00 * 0.5, 0.5)}, ["2026-11-02"])
    cal = root / "calendars" / "day.txt"
    cal.write_text("2026-11-02\n2026-11-03\n2026-11-04\n2026-11-05\n2026-11-06\n", encoding="utf-8")
    rows = {"SH600000": _row(11.05, 11.05, 11.05, 11.05, 11.00)}

    assert _apply_store_basis(rows, "2026-11-06", root) == {}


def test_a_suspended_stock_resuming_is_not_a_gap(tmp_path):
    """pre_close is the last price it traded, so the ratio is one."""
    root = _provider(tmp_path, {"SH600000": (10.00 * 0.5, 0.5)}, ["2026-11-02"])
    cal = root / "calendars" / "day.txt"
    cal.write_text("2026-11-02\n2026-11-03\n2026-11-04\n2026-11-05\n2026-11-06\n", encoding="utf-8")
    rows = {"SH600000": _row(10.05, 10.05, 10.05, 10.05, 10.00)}

    written = _apply_store_basis(rows, "2026-11-06", root)["SH600000"].iloc[0]

    assert written["factor"] == pytest.approx(0.5, abs=1e-9)
    assert written["close"] == pytest.approx(5.025, abs=1e-4)


def test_a_day_already_stored_for_every_symbol_returns_nothing(tmp_path):
    """A re-run must be a no-op the caller can skip, not an empty write."""
    root = _provider(tmp_path, {"SH600000": (6.4837, PUDONG.factor)}, ["2026-10-09"])
    rows = {"SH600000": _row(9.70, 9.74, 9.54, 9.54, 9.70)}

    assert _apply_store_basis(rows, "2026-10-09", root) == {}


def test_a_nan_bin_header_is_not_a_date(tmp_path):
    root = tmp_path / "cn_data"
    (root / "calendars").mkdir(parents=True)
    (root / "calendars" / "day.txt").write_text("2026-10-08\n", encoding="utf-8")
    for field, value in (("close", 6.59), ("factor", 0.68)):
        path = root / "features" / "sh600000" / f"{field}.day.bin"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(struct.pack("<f", float("nan")) + struct.pack("<f", value))

    from ashare_lab.data.store_state import last_state

    assert last_state(root, "SH600000") is None


# --- round three: the guard must fire on the path production takes -----------


def test_a_store_calendar_behind_the_exchange_is_refused(tmp_path):
    """On a first run the date is not in the calendar yet; the guard must still fire."""
    root = _provider(tmp_path, {"SH600000": (10.00 * 0.5, 0.5)}, ["2026-11-04"])
    rows = {"SH600000": _row(10.10, 10.10, 10.10, 10.10, 10.05)}

    with pytest.raises(RuntimeError, match="backfill the hole before appending"):
        _apply_store_basis(rows, "2026-11-06", root)


def test_a_symbol_suspended_across_sessions_is_still_written(tmp_path):
    root = _provider(tmp_path, {"SH600000": (10.00 * 0.5, 0.5)}, ["2026-11-02"])
    cal = root / "calendars" / "day.txt"
    cal.write_text("2026-11-02\n2026-11-03\n2026-11-04\n2026-11-05\n", encoding="utf-8")
    rows = {"SH600000": _row(10.05, 10.05, 10.05, 10.05, 10.00)}

    written = _apply_store_basis(rows, "2026-11-05", root)["SH600000"].iloc[0]

    assert written["factor"] == pytest.approx(0.5, abs=1e-9)


def test_an_implausible_corporate_action_is_refused():
    from ashare_lab.data.adjust import next_factor

    with pytest.raises(ValueError, match="implausible"):
        next_factor(PUDONG, PUDONG.raw_close * 0.4)


def test_a_nan_price_is_refused_before_it_reaches_the_bin(tmp_path):
    root = _provider(tmp_path, {"SH600000": (PUDONG.close, PUDONG.factor)}, ["2026-10-08"])
    rows = {"SH600000": _row(9.70, 9.74, 9.54, float("nan"), 9.70)}

    with pytest.raises(ValueError, match="not a usable price"):
        _apply_store_basis(rows, "2026-10-09", root)


def test_a_small_batch_of_laggards_does_not_abort_the_run(tmp_path):
    """Three suspended names out of twenty must not stop the other seventeen.

    The share is taken over the whole fetch and only judged on a full-market
    batch: a targeted backfill carries laggards by design, so a share computed
    over survivors would read as "the market is holed" every time.
    """
    symbols = {f"SH{600000 + i:06d}": (10.0 * 0.5, 0.5) for i in range(20)}
    root = _provider(tmp_path, symbols, ["2026-11-02"])
    cal = root / "calendars" / "day.txt"
    cal.write_text(
        "\n".join(["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05"]) + "\n",
        encoding="utf-8",
    )
    names = list(symbols)
    rows = {
        s: (_row(11.0, 11.0, 11.0, 11.0, 11.0) if i < 3 else _row(10.05, 10.05, 10.05, 10.05, 10.00))
        for i, s in enumerate(names)
    }

    written = _apply_store_basis(rows, "2026-11-05", root)

    assert len(written) == 17, "the laggards must be skipped, not folded in"
    assert not any(s in written for s in names[:3])


def test_a_market_wide_lag_is_still_refused(tmp_path):
    symbols = {f"SH{600000 + i:06d}": (10.0 * 0.5, 0.5) for i in range(1200)}
    root = _provider(tmp_path, symbols, ["2026-11-02"])
    cal = root / "calendars" / "day.txt"
    cal.write_text(
        "\n".join(["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05"]) + "\n",
        encoding="utf-8",
    )
    # 10% of the market traded at 10.9 yesterday after the store stopped at
    # 10.0: the store never saw the move, so pre_close is yesterday's 10.9.
    rows = {
        s: _row(10.9, 10.9, 10.9, 10.9, 10.9) if i < 120 else _row(10.05, 10.05, 10.05, 10.05, 10.00)
        for i, s in enumerate(symbols)
    }

    with pytest.raises(RuntimeError, match="lag the calendar"):
        _apply_store_basis(rows, "2026-11-05", root)
