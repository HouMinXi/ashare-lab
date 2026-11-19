"""Unit tests for ashare_lab.research.metrics.

All tests run without a qlib runtime. Covers daily_rank_ic() and
aggregate_window_metrics() with 7 test cases.
"""

from __future__ import annotations

import pandas as pd
import pytest

from ashare_lab.research.metrics import (
    CELL_SCHEMA_KEYS,
    aggregate_window_metrics,
    compute_max_drawdown,
    daily_rank_ic,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_multiindex_series(dates, instruments, values):
    """Build a MultiIndex (datetime, instrument) Series from parallel lists."""
    idx = pd.MultiIndex.from_tuples(
        [(pd.Timestamp(d), sym) for d, sym in zip(dates, instruments)],
        names=["datetime", "instrument"],
    )
    return pd.Series(values, index=idx, dtype=float)


def _make_portfolio_df(dates, returns):
    """Build a portfolio DataFrame with DatetimeIndex and 'return' column."""
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d in dates])
    return pd.DataFrame({"return": returns}, index=idx)


def _make_bench_close(dates, closes):
    """Build a benchmark close Series with DatetimeIndex."""
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d in dates])
    return pd.Series(closes, index=idx, dtype=float)


# ---------------------------------------------------------------------------
# Tests for compute_max_drawdown and CELL_SCHEMA_KEYS
# ---------------------------------------------------------------------------


def test_compute_max_drawdown():
    """Known return series produces correct max drawdown."""
    # [0.1, -0.2, 0.05, -0.15]:
    # cumulative: 1.1, 0.88, 0.924, 0.7854
    # running_max: 1.1, 1.1, 1.1, 1.1
    # drawdown: 0, -0.2, -0.16, -0.286
    df = _make_portfolio_df(
        ["2023-01-03", "2023-01-04", "2023-01-05", "2023-01-06"],
        [0.1, -0.2, 0.05, -0.15],
    )
    result = compute_max_drawdown(df)
    assert result < 0, "Max drawdown should be negative"
    # Hand-calculated: (0.7854 - 1.1) / 1.1 = -0.286
    assert result == pytest.approx(-0.286, abs=0.001)


def test_maxdd_empty():
    """Empty DataFrame returns 0.0."""
    df = pd.DataFrame({"return": []}, index=pd.DatetimeIndex([]))
    assert compute_max_drawdown(df) == 0.0


def test_maxdd_all_positive():
    """All-positive returns means no drawdown -> 0.0."""
    df = _make_portfolio_df(
        ["2023-01-03", "2023-01-04", "2023-01-05"],
        [0.01, 0.02, 0.03],
    )
    assert compute_max_drawdown(df) == 0.0


def test_maxdd_total_loss():
    """Return of -1.0 (total loss) returns -1.0, not NaN."""
    df = _make_portfolio_df(["2023-01-03"], [-1.0])
    result = compute_max_drawdown(df)
    assert result == -1.0


def test_cell_schema_keys():
    """CELL_SCHEMA_KEYS contains exactly the 6 expected keys."""
    assert CELL_SCHEMA_KEYS == ["model", "window", "ic", "excess", "maxdd", "completed_at"]


# ---------------------------------------------------------------------------
# Tests for daily_rank_ic
# ---------------------------------------------------------------------------

class TestDailyRankIc:
    def test_perfect_positive_correlation(self):
        """Identical rank order -> IC near 1.0 on each date."""
        dates = ["2023-01-03"] * 5 + ["2023-01-04"] * 5
        syms = ["A", "B", "C", "D", "E"] * 2
        scores = [1.0, 2.0, 3.0, 4.0, 5.0] * 2
        labels = [0.1, 0.2, 0.3, 0.4, 0.5] * 2
        pred = _make_multiindex_series(dates, syms, scores)
        label = _make_multiindex_series(dates, syms, labels)
        result = daily_rank_ic(pred, label)
        assert result.name == "rank_ic"
        assert len(result) == 2
        assert (result > 0.99).all(), f"Expected near-1.0 IC, got {result.tolist()}"

    def test_perfect_anticorrelation(self):
        """Reverse rank order -> IC near -1.0."""
        dates = ["2023-01-03"] * 5
        syms = ["A", "B", "C", "D", "E"]
        scores = [5.0, 4.0, 3.0, 2.0, 1.0]
        labels = [0.1, 0.2, 0.3, 0.4, 0.5]
        pred = _make_multiindex_series(dates, syms, scores)
        label = _make_multiindex_series(dates, syms, labels)
        result = daily_rank_ic(pred, label)
        assert result.name == "rank_ic"
        assert len(result) == 1
        assert result.iloc[0] < -0.99, f"Expected near -1.0 IC, got {result.iloc[0]}"

    def test_fewer_than_5_instruments_skipped(self):
        """Dates with < 5 common instruments are excluded from result."""
        dates = ["2023-01-03"] * 4  # only 4 instruments -> skip
        syms = ["A", "B", "C", "D"]
        scores = [1.0, 2.0, 3.0, 4.0]
        labels = [0.1, 0.2, 0.3, 0.4]
        pred = _make_multiindex_series(dates, syms, scores)
        label = _make_multiindex_series(dates, syms, labels)
        result = daily_rank_ic(pred, label)
        assert result.name == "rank_ic"
        assert len(result) == 0, f"Expected empty result, got {result}"

    def test_empty_pred_returns_empty_series(self):
        """Empty pred -> empty Series with name='rank_ic' and dtype=float."""
        pred = pd.Series([], dtype=float)
        pred.index = pd.MultiIndex.from_tuples([], names=["datetime", "instrument"])
        label = _make_multiindex_series(["2023-01-03"] * 5, list("ABCDE"), [0.1] * 5)
        result = daily_rank_ic(pred, label)
        assert result.name == "rank_ic"
        assert result.dtype == float
        assert len(result) == 0

    def test_empty_label_returns_empty_series(self):
        """Empty label -> empty Series with name='rank_ic' and dtype=float."""
        pred = _make_multiindex_series(["2023-01-03"] * 5, list("ABCDE"), [1.0] * 5)
        label = pd.Series([], dtype=float)
        label.index = pd.MultiIndex.from_tuples([], names=["datetime", "instrument"])
        result = daily_rank_ic(pred, label)
        assert result.name == "rank_ic"
        assert len(result) == 0

    def test_zero_variance_date_skipped(self):
        """Date where all predictions are identical -> NaN IC -> skipped."""
        # Date 1: all same score (zero variance -> NaN spearman) -> skip
        # Date 2: normal -> should appear
        dates = ["2023-01-03"] * 5 + ["2023-01-04"] * 5
        syms = list("ABCDE") * 2
        scores = [1.0] * 5 + [1.0, 2.0, 3.0, 4.0, 5.0]
        labels = [0.1, 0.2, 0.3, 0.4, 0.5] * 2
        pred = _make_multiindex_series(dates, syms, scores)
        label = _make_multiindex_series(dates, syms, labels)
        result = daily_rank_ic(pred, label)
        # Zero-variance date -> NaN -> skipped; date 2 should appear
        assert result.name == "rank_ic"
        assert len(result) == 1
        assert pd.Timestamp("2023-01-04") in result.index


# ---------------------------------------------------------------------------
# Tests for aggregate_window_metrics
# ---------------------------------------------------------------------------

class TestAggregateWindowMetrics:
    def _basic_rank_ic(self):
        """A simple 3-date IC series for reuse."""
        return pd.Series(
            [0.05, 0.03, 0.04],
            index=pd.DatetimeIndex(
                [pd.Timestamp("2023-01-03"), pd.Timestamp("2023-01-04"), pd.Timestamp("2023-01-05")]
            ),
            name="rank_ic",
            dtype=float,
        )

    def test_benchmark_scale_break_is_rejected(self):
        # Actual stored SH000852 closes at the 2026-11-09 boundary.
        benchmark = _make_bench_close(
            ["2026-11-06", "2026-11-09"], [6.5711855888, 6499.7426757812]
        )
        portfolio = _make_portfolio_df(["2026-11-09"], [0.001])
        with pytest.raises(ValueError, match="benchmark.*2026-11-09"):
            aggregate_window_metrics(self._basic_rank_ic(), portfolio, benchmark, 11, 0)

    @pytest.mark.parametrize("closes", [[100, 0], [100, float("nan")], [100, float("inf")], [100, 1]])
    def test_invalid_benchmark_prices_are_rejected(self, closes):
        benchmark = _make_bench_close(["2026-11-06", "2026-11-09"], closes)
        portfolio = _make_portfolio_df(["2026-11-09"], [0.001])
        with pytest.raises(ValueError, match="benchmark"):
            aggregate_window_metrics(self._basic_rank_ic(), portfolio, benchmark, 11, 0)

    def test_shared_excess_helper_rejects_the_same_scale_break(self):
        from ashare_lab.research.supplementary import _compute_cumulative_excess

        benchmark = _make_bench_close(["2026-11-06", "2026-11-09"], [6.5711855888, 6499.7426757812])
        portfolio = _make_portfolio_df(["2026-11-09"], [0.001])
        with pytest.raises(ValueError, match="benchmark.*2026-11-09"):
            _compute_cumulative_excess(portfolio, benchmark)

    def test_valid_active_return_matches_hand_calculation(self):
        benchmark = _make_bench_close(["2026-11-06", "2026-11-09", "2026-11-10"], [100, 101, 103.02])
        portfolio = _make_portfolio_df(["2026-11-09", "2026-11-10"], [0.03, 0.01])
        result = aggregate_window_metrics(self._basic_rank_ic(), portfolio, benchmark, 11, 0)
        # (1 + .03 - .01) * (1 + .01 - .02) - 1 = .0098.
        assert result["cumulative_excess_return"] == pytest.approx(0.0098)

    @pytest.mark.parametrize(
        "value", [0.300001, -0.300001, 0.30 + 1e-10, -0.30 - 1e-10, 1.0, -0.40, 1_000_000.0],
    )
    def test_large_portfolio_daily_move_requires_verification(self, value):
        from ashare_lab.research.metrics import BacktestDataError

        benchmark = _make_bench_close(["2026-11-06", "2026-11-09"], [100, 100])
        portfolio = _make_portfolio_df(["2026-11-09"], [value])
        original = portfolio.copy(deep=True)
        with pytest.raises(BacktestDataError, match="portfolio") as caught:
            aggregate_window_metrics(self._basic_rank_ic(), portfolio, benchmark, 11, 0)
        assert type(caught.value).__name__ == "BacktestVerificationRequired"
        assert "2026-11-09" in str(caught.value)
        assert "verification" in str(caught.value)
        pd.testing.assert_frame_equal(portfolio, original)

    @pytest.mark.parametrize("value", [0.30, -0.30, 0.30 - 1e-10, -0.30 + 1e-10])
    @pytest.mark.parametrize("source", ["portfolio", "benchmark"])
    def test_daily_return_at_or_inside_trial_boundary_is_allowed(self, value, source):
        # pct_change(100 -> 130) rounds to 0.30000000000000004.
        benchmark = _make_bench_close(
            ["2026-11-06", "2026-11-09"], [100, 100 * (1 + value) if source == "benchmark" else 100]
        )
        portfolio = _make_portfolio_df(["2026-11-09"], [value if source == "portfolio" else 0.0])
        result = aggregate_window_metrics(self._basic_rank_ic(), portfolio, benchmark, 11, 0)
        expected = value if source == "portfolio" else -value
        assert result["cumulative_excess_return"] == pytest.approx(expected)
        assert result["is_positive_excess"] is (expected > 0)

    @pytest.mark.parametrize("value", [0.30 + 1e-10, -0.30 - 1e-10, 0.50, -0.50])
    def test_large_benchmark_daily_move_requires_verification(self, value):
        from ashare_lab.research.metrics import BacktestVerificationRequired

        benchmark = _make_bench_close(["2026-11-06", "2026-11-09"], [100, 100 * (1 + value)])
        portfolio = _make_portfolio_df(["2026-11-09"], [0.0])
        original = benchmark.copy(deep=True)
        with pytest.raises(BacktestVerificationRequired, match="benchmark.*2026-11-09.*verification"):
            aggregate_window_metrics(self._basic_rank_ic(), portfolio, benchmark, 11, 0)
        pd.testing.assert_series_equal(benchmark, original)

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), -1.01])
    def test_invalid_portfolio_returns_remain_data_errors(self, value):
        from ashare_lab.research.metrics import BacktestDataError, BacktestVerificationRequired

        benchmark = _make_bench_close(["2026-11-06", "2026-11-09"], [100, 100])
        portfolio = _make_portfolio_df(["2026-11-09"], [value])
        with pytest.raises(BacktestDataError, match="portfolio returns") as caught:
            aggregate_window_metrics(self._basic_rank_ic(), portfolio, benchmark, 11, 0)
        assert not isinstance(caught.value, BacktestVerificationRequired)

    @pytest.mark.parametrize("daily_return", [0.300001, -0.300001])
    def test_empty_portfolio_does_not_bypass_benchmark_verification(self, daily_return):
        from ashare_lab.research.metrics import BacktestVerificationRequired

        portfolio = _make_portfolio_df([], [])
        benchmark = _make_bench_close(
            ["2026-11-06", "2026-11-09"], [100, 100 * (1 + daily_return)]
        )
        with pytest.raises(BacktestVerificationRequired, match="benchmark"):
            aggregate_window_metrics(self._basic_rank_ic(), portfolio, benchmark, 11, 0)

    @pytest.mark.parametrize("source", ["portfolio", "benchmark"])
    def test_trial_checks_daily_moves_not_cumulative_return(self, source):
        dates = ["2026-11-06", "2026-11-09", "2026-11-10", "2026-11-11"]
        benchmark = _make_bench_close(dates, [100, 120, 144, 172.8] if source == "benchmark" else [100] * 4)
        portfolio = _make_portfolio_df(dates[1:], [0.20] * 3 if source == "portfolio" else [0.0] * 3)
        result = aggregate_window_metrics(self._basic_rank_ic(), portfolio, benchmark, 11, 0)
        expected = 1.2 ** 3 - 1 if source == "portfolio" else 0.8 ** 3 - 1
        assert result["cumulative_excess_return"] == pytest.approx(expected)

    def test_missing_benchmark_date_is_not_silently_dropped(self):
        benchmark = _make_bench_close(["2026-11-06", "2026-11-10"], [100, 101])
        portfolio = _make_portfolio_df(["2026-11-09"], [0.01])
        with pytest.raises(ValueError, match="benchmark does not cover"):
            aggregate_window_metrics(self._basic_rank_ic(), portfolio, benchmark, 11, 0)

    def test_disjoint_benchmark_dates_are_not_treated_as_cash(self):
        benchmark = _make_bench_close(["2026-11-10", "2026-11-11"], [100, 101])
        portfolio = _make_portfolio_df(["2026-11-06"], [0.01])
        with pytest.raises(ValueError, match="benchmark does not cover"):
            aggregate_window_metrics(self._basic_rank_ic(), portfolio, benchmark, 11, 0)

    @pytest.mark.parametrize("dates", [[], ["2026-11-09", "2026-11-06"], ["2026-11-06", "2026-11-06"]])
    def test_invalid_benchmark_date_sequences_are_rejected(self, dates):
        benchmark = _make_bench_close(dates, [100.0] * len(dates))
        portfolio = _make_portfolio_df(["2026-11-09"], [0.001])
        with pytest.raises(ValueError, match="benchmark prices"):
            aggregate_window_metrics(self._basic_rank_ic(), portfolio, benchmark, 11, 0)

    @pytest.mark.parametrize("dates", [["2026-11-10", "2026-11-09"], ["2026-11-09", "2026-11-09"]])
    def test_invalid_portfolio_date_sequences_are_rejected(self, dates):
        portfolio = _make_portfolio_df(dates, [0.01, 0.01])
        benchmark = _make_bench_close(["2026-11-06", "2026-11-09", "2026-11-10"], [100, 101, 102])
        with pytest.raises(ValueError, match="portfolio dates"):
            aggregate_window_metrics(self._basic_rank_ic(), portfolio, benchmark, 11, 0)

    def test_positive_excess_return(self):
        """Portfolio outperforms benchmark -> is_positive_excess=True."""
        rank_ic = self._basic_rank_ic()
        portfolio_df = _make_portfolio_df(
            ["2023-01-04", "2023-01-05"],
            [0.02, 0.01],
        )
        bench_close = _make_bench_close(
            ["2023-01-03", "2023-01-04", "2023-01-05"],
            [100.0, 100.5, 101.0],
        )
        result = aggregate_window_metrics(rank_ic, portfolio_df, bench_close, 1, 3)
        assert result["window_id"] == 1
        assert result["mean_rank_ic"] == pytest.approx(0.04, rel=1e-6)
        assert result["is_positive_excess"] is True
        assert result["cumulative_excess_return"] > 0
        assert result["lot_skip_count"] == 3

    def test_negative_excess_return(self):
        """Portfolio underperforms benchmark -> is_positive_excess=False."""
        rank_ic = self._basic_rank_ic()
        portfolio_df = _make_portfolio_df(
            ["2023-01-04", "2023-01-05"],
            [0.002, 0.001],
        )
        bench_close = _make_bench_close(
            ["2023-01-03", "2023-01-04", "2023-01-05"],
            [100.0, 102.0, 104.0],
        )
        result = aggregate_window_metrics(rank_ic, portfolio_df, bench_close, 2, 0)
        assert result["is_positive_excess"] is False
        assert result["cumulative_excess_return"] < 0

    def test_lot_skip_count_passthrough(self):
        """lot_skip_count=None is passed through unchanged."""
        rank_ic = self._basic_rank_ic()
        portfolio_df = _make_portfolio_df(["2023-01-04"], [0.01])
        bench_close = _make_bench_close(["2023-01-03", "2023-01-04"], [100.0, 101.0])
        result = aggregate_window_metrics(rank_ic, portfolio_df, bench_close, 3, None)
        assert result["lot_skip_count"] is None

    def test_nan_ic_series_mean_is_none(self):
        """All-NaN IC series -> mean_rank_ic=None (not NaN)."""
        rank_ic = pd.Series([float("nan"), float("nan")], name="rank_ic", dtype=float)
        portfolio_df = _make_portfolio_df(["2023-01-04"], [0.01])
        bench_close = _make_bench_close(["2023-01-03", "2023-01-04"], [100.0, 100.5])
        result = aggregate_window_metrics(rank_ic, portfolio_df, bench_close, 1, 0)
        assert result["mean_rank_ic"] is None

    def test_empty_portfolio_df_edge_case(self):
        """Empty portfolio_df -> cumulative_excess=0.0, is_positive=False."""
        rank_ic = self._basic_rank_ic()
        portfolio_df = pd.DataFrame({"return": []}, index=pd.DatetimeIndex([]))
        bench_close = _make_bench_close(["2023-01-03", "2023-01-04"], [100.0, 101.0])
        result = aggregate_window_metrics(rank_ic, portfolio_df, bench_close, 4, 0)
        assert result["cumulative_excess_return"] == 0.0
        assert result["is_positive_excess"] is False
        assert result["window_id"] == 4
        # mean_rank_ic still computed from rank_ic_series
        assert result["mean_rank_ic"] == pytest.approx(0.04, rel=1e-6)

    def test_zero_excess_is_not_positive(self):
        """Cumulative excess of exactly 0.0 -> is_positive_excess=False (strict > 0 rule)."""
        rank_ic = self._basic_rank_ic()
        # Portfolio return matches benchmark return exactly: excess = 0.0.
        # bench pct_change([100.0, 100.5]) = [0.005]; portfolio return = 0.005.
        portfolio_df = _make_portfolio_df(["2023-01-04"], [0.005])
        bench_close = _make_bench_close(["2023-01-03", "2023-01-04"], [100.0, 100.5])
        result = aggregate_window_metrics(rank_ic, portfolio_df, bench_close, 5, 0)
        # Verify actual computed values -- do not mutate result before asserting.
        assert result["cumulative_excess_return"] == pytest.approx(0.0, abs=1e-10)
        assert result["is_positive_excess"] is False  # strict: 0.0 > 0 is False
