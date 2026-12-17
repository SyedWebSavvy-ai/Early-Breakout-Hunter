"""Unit tests for Layer 4 feature engineering and Layer 1/5 trap filters."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from config import ScanConfig
from features import compute_btc_context, compute_features
from trap_filters import (
    SoftPenalty,
    btc_dump_gate,
    churn,
    insufficient_history,
    late_pump,
    long_upper_wick,
    low_taker_buy,
    overextended,
    resistance_overhead,
    rolling_over,
    run_all_filters,
    single_candle_spike,
    wash_trading,
)


def _build_ohlcv(
    n_bars: int,
    interval_minutes: int,
    *,
    base_price: float = 100.0,
    drift_per_bar: float = 0.0,
    osc_amp: float = 0.14,
    wick_pad: float = 0.22,
    base_volume: float = 1000.0,
    base_trades: int = 100,
    taker_ratio: float = 0.54,
    end_time: datetime | None = None,
) -> pd.DataFrame:
    end = end_time or datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    start = end - timedelta(minutes=interval_minutes * n_bars)

    rows: list[dict[str, object]] = []
    prev_close = base_price
    for i in range(n_bars):
        open_dt = start + timedelta(minutes=interval_minutes * i)
        close_dt = open_dt + timedelta(minutes=interval_minutes) - timedelta(milliseconds=1)
        osc = osc_amp if (i % 2 == 0) else -osc_amp * 0.9
        op = prev_close
        cl = max(0.01, base_price + drift_per_bar * i + osc)
        hi = max(op, cl) + wick_pad
        lo = max(0.005, min(op, cl) - wick_pad)
        vol = base_volume * (1.0 + 0.04 * ((i % 5) - 2))
        trades = int(round(base_trades * (vol / max(base_volume, 1.0))))
        tb = vol * taker_ratio
        rows.append(
            {
                "open_time": open_dt,
                "open": op,
                "high": hi,
                "low": lo,
                "close": cl,
                "volume": vol,
                "close_time": close_dt,
                "num_trades": trades,
                "taker_buy_base": tb,
                "taker_buy_quote": tb * cl,
            }
        )
        prev_close = cl
    return pd.DataFrame(rows)


def _make_clean_breakout_bundle() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build synthetic 1m, 5m, 15m, and BTC 15m frames representing a clean early breakout."""
    end = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    df_btc_15m = _build_ohlcv(
        80,
        15,
        base_price=60_000.0,
        drift_per_bar=25.0,
        osc_amp=15.0,
        wick_pad=60.0,
        base_volume=500.0,
        base_trades=5000,
        taker_ratio=0.55,
        end_time=end,
    )

    df1m = _build_ohlcv(
        180,
        1,
        base_price=99.8,
        drift_per_bar=0.006,
        osc_amp=0.04,
        wick_pad=0.06,
        base_volume=220.0,
        base_trades=25,
        taker_ratio=0.56,
        end_time=end,
    )

    df15m = _build_ohlcv(
        90,
        15,
        base_price=97.0,
        drift_per_bar=0.043,
        osc_amp=0.06,
        wick_pad=0.12,
        base_volume=3000.0,
        base_trades=300,
        taker_ratio=0.55,
        end_time=end,
    )
    # Ensure final 15m bars sit cleanly at breakout close without creating overhead swing resistance.
    df15m.loc[df15m.index[-1], ["open", "high", "low", "close"]] = [100.62, 100.96, 100.56, 100.90]

    df5m = _build_ohlcv(
        120,
        5,
        base_price=100.0,
        drift_per_bar=0.001,
        osc_amp=0.14,
        wick_pad=0.22,
        base_volume=1000.0,
        base_trades=100,
        taker_ratio=0.52,
        end_time=end,
    )
    # Shape last 5 closed 5m bars into a controlled multi-bar early breakout with rising taker buy & volume.
    breakout_bars = [
        (-5, 100.05, 100.28, 99.98, 100.20, 1400.0, 140, 0.55),
        (-4, 100.20, 100.26, 100.05, 100.12, 1200.0, 120, 0.54),
        (-3, 100.12, 100.42, 100.08, 100.38, 2200.0, 220, 0.58),
        (-2, 100.38, 100.68, 100.34, 100.62, 2800.0, 280, 0.61),
        (-1, 100.62, 100.96, 100.56, 100.90, 3500.0, 350, 0.65),
    ]
    for offset, op, hi, lo, cl, vol, tr, tb_ratio in breakout_bars:
        idx = df5m.index[offset]
        df5m.loc[idx, "open"] = op
        df5m.loc[idx, "high"] = hi
        df5m.loc[idx, "low"] = lo
        df5m.loc[idx, "close"] = cl
        df5m.loc[idx, "volume"] = vol
        df5m.loc[idx, "num_trades"] = tr
        df5m.loc[idx, "taker_buy_base"] = vol * tb_ratio
        df5m.loc[idx, "taker_buy_quote"] = vol * tb_ratio * cl

    return df1m, df5m, df15m, df_btc_15m


def test_clean_breakout_computes_features_and_passes_all_traps() -> None:
    cfg = ScanConfig()
    df1m, df5m, df15m, df_btc = _make_clean_breakout_bundle()
    btc_ctx = compute_btc_context(df_btc, cfg)
    assert btc_ctx["btc_available"] is True
    assert btc_ctx["btc_dump_blocked"] is False

    feats = compute_features(df1m, df5m, df15m, btc_ctx, cfg)
    assert feats["is_n_candle_breakout_5m"] is True
    assert feats["close_in_top_30pct"] is True
    assert feats["vol_zscore_5m"] > 2.0
    assert feats["vol_expanded_count_3"] == 3
    assert feats["taker_buy_ratio_mean_3"] > 0.58
    assert feats["taker_buy_slope_5m"] > 0.0
    assert feats["trend_state_15m"] == "UPTREND"
    assert 0.0 <= feats["early_score"] <= 100.0
    assert sum(feats["score_breakdown"].values()) == pytest.approx(feats["early_score"], abs=0.05)

    passed, reasons, soft = run_all_filters(
        feats,
        cfg,
        ticker_info={"price_change_24h_pct": 4.5, "spread_pct": 0.05},
    )
    assert passed is True, f"Expected clean breakout to pass, got rejections: {reasons}"
    assert reasons == []
    assert isinstance(soft, list)
    assert all(isinstance(item, SoftPenalty) for item in soft)


def test_single_candle_spike_trap_rejected() -> None:
    cfg = ScanConfig()
    df1m, df5m, df15m, df_btc = _make_clean_breakout_bundle()
    # Keep bars -5..-2 flat and cram the entire breakout into one vertical bar.
    for offset in (-5, -4, -3, -2):
        idx = df5m.index[offset]
        df5m.loc[idx, ["open", "high", "low", "close"]] = [100.00, 100.10, 99.95, 100.02]
    idx_last = df5m.index[-1]
    df5m.loc[idx_last, ["open", "high", "low", "close"]] = [100.02, 102.60, 100.00, 102.50]

    btc_ctx = compute_btc_context(df_btc, cfg)
    feats = compute_features(df1m, df5m, df15m, btc_ctx, cfg)

    ok, reason = single_candle_spike(feats, cfg)
    assert ok is False
    assert "single_candle_spike" in reason
    passed, reasons, _ = run_all_filters(feats, cfg)
    assert passed is False
    assert any("single_candle_spike" in r for r in reasons)


def test_long_upper_wick_trap_rejected() -> None:
    cfg = ScanConfig()
    df1m, df5m, df15m, df_btc = _make_clean_breakout_bundle()
    idx_last = df5m.index[-1]
    # Wick from 100.75 up to 102.20 on range 100.58..102.20 (~89.5% upper wick).
    df5m.loc[idx_last, ["open", "high", "low", "close"]] = [100.62, 102.20, 100.58, 100.75]

    btc_ctx = compute_btc_context(df_btc, cfg)
    feats = compute_features(df1m, df5m, df15m, btc_ctx, cfg)

    ok, reason = long_upper_wick(feats, cfg)
    assert ok is False
    assert "long_upper_wick" in reason
    passed, reasons, _ = run_all_filters(feats, cfg)
    assert passed is False
    assert any("long_upper_wick" in r for r in reasons)


def test_churn_trap_rejected() -> None:
    cfg = ScanConfig()
    df1m, df5m, df15m, df_btc = _make_clean_breakout_bundle()
    # Flat prior 3 bars and huge volume doji on the last bar with near-zero progress.
    for offset in (-4, -3, -2):
        idx = df5m.index[offset]
        df5m.loc[idx, ["open", "high", "low", "close"]] = [100.10, 100.25, 99.98, 100.12]
    idx_last = df5m.index[-1]
    df5m.loc[idx_last, ["open", "high", "low", "close", "volume", "num_trades"]] = [
        100.12,
        100.40,
        99.90,
        100.15,
        4500.0,
        450,
    ]
    df5m.loc[idx_last, "taker_buy_base"] = 4500.0 * 0.56

    btc_ctx = compute_btc_context(df_btc, cfg)
    feats = compute_features(df1m, df5m, df15m, btc_ctx, cfg)

    ok, reason = churn(feats, cfg)
    assert ok is False
    assert "churn" in reason


def test_low_taker_buy_trap_rejected() -> None:
    cfg = ScanConfig()
    df1m, df5m, df15m, df_btc = _make_clean_breakout_bundle()
    for offset in (-3, -2, -1):
        idx = df5m.index[offset]
        vol = float(df5m.loc[idx, "volume"])
        df5m.loc[idx, "taker_buy_base"] = vol * 0.38

    btc_ctx = compute_btc_context(df_btc, cfg)
    feats = compute_features(df1m, df5m, df15m, btc_ctx, cfg)

    ok, reason = low_taker_buy(feats, cfg)
    assert ok is False
    assert "low_taker_buy" in reason


def test_wash_trading_trap_rejected() -> None:
    cfg = ScanConfig()
    df1m, df5m, df15m, df_btc = _make_clean_breakout_bundle()
    idx_last = df5m.index[-1]
    # Huge 6x volume spike executed in only 12 giant prints.
    df5m.loc[idx_last, "volume"] = 6000.0
    df5m.loc[idx_last, "num_trades"] = 12
    df5m.loc[idx_last, "taker_buy_base"] = 6000.0 * 0.60

    btc_ctx = compute_btc_context(df_btc, cfg)
    feats = compute_features(df1m, df5m, df15m, btc_ctx, cfg)

    ok, reason = wash_trading(feats, cfg)
    assert ok is False
    assert "wash_trading" in reason
    passed, reasons, _ = run_all_filters(feats, cfg)
    assert passed is False
    assert any("wash_trading" in r for r in reasons)


def test_overextended_trap_rejected() -> None:
    cfg = ScanConfig()
    df1m, df5m, df15m, df_btc = _make_clean_breakout_bundle()
    # Uninterrupted 10-bar vertical ramp with no RSI pullback and extreme VWAP/EMA21 stretch.
    px = 100.0
    for k in range(10):
        idx = df5m.index[-10 + k]
        op = px
        cl = px + 0.55
        df5m.loc[idx, ["open", "high", "low", "close"]] = [op, cl + 0.05, op - 0.02, cl]
        px = cl

    btc_ctx = compute_btc_context(df_btc, cfg)
    feats = compute_features(df1m, df5m, df15m, btc_ctx, cfg)

    ok, reason = overextended(feats, cfg)
    assert ok is False
    assert "overextended" in reason


def test_late_pump_trap_rejected() -> None:
    cfg = ScanConfig()
    df1m, df5m, df15m, df_btc = _make_clean_breakout_bundle()
    btc_ctx = compute_btc_context(df_btc, cfg)
    feats = compute_features(df1m, df5m, df15m, btc_ctx, cfg)

    passed, reasons, _ = run_all_filters(
        feats,
        cfg,
        ticker_info={"price_change_24h_pct": 24.5, "spread_pct": 0.05},
    )
    assert passed is False
    assert any("late_pump" in r for r in reasons)

    ok, reason = late_pump({**feats, "price_change_24h_pct": 24.5}, cfg)
    assert ok is False
    assert "late_pump" in reason


def test_rolling_over_trap_rejected() -> None:
    cfg = ScanConfig()
    df1m, df5m, df15m, df_btc = _make_clean_breakout_bundle()
    # Spike peak 3 bars ago followed by 3 consecutive lower highs.
    sequence = [
        (-4, 100.10, 102.20, 100.05, 101.90),
        (-3, 101.90, 101.85, 101.20, 101.40),
        (-2, 101.40, 101.50, 100.90, 101.05),
        (-1, 101.05, 101.15, 100.60, 100.75),
    ]
    for offset, op, hi, lo, cl in sequence:
        idx = df5m.index[offset]
        df5m.loc[idx, ["open", "high", "low", "close"]] = [op, hi, lo, cl]

    btc_ctx = compute_btc_context(df_btc, cfg)
    feats = compute_features(df1m, df5m, df15m, btc_ctx, cfg)

    ok, reason = rolling_over(feats, cfg)
    assert ok is False
    assert "rolling_over" in reason
    passed, reasons, _ = run_all_filters(feats, cfg)
    assert passed is False
    assert any("rolling_over" in r for r in reasons)


def test_resistance_overhead_trap_rejected() -> None:
    cfg = ScanConfig()
    df1m, df5m, df15m, df_btc = _make_clean_breakout_bundle()
    # Inject a confirmed 3-bar fractal swing high on 15m at 101.20 (<1.5 ATR above 100.90).
    pivot = df15m.index[-20]
    for offset in (-3, -2, -1, 1, 2, 3):
        df15m.loc[pivot + offset, "high"] = 100.20
    df15m.loc[pivot, "high"] = 101.20

    btc_ctx = compute_btc_context(df_btc, cfg)
    feats = compute_features(df1m, df5m, df15m, btc_ctx, cfg)

    ok, reason = resistance_overhead(feats, cfg)
    assert ok is False
    assert "resistance_overhead" in reason


def test_btc_dump_gate_rejected() -> None:
    cfg = ScanConfig()
    df1m, df5m, df15m, df_btc = _make_clean_breakout_bundle()
    idx_last = df_btc.index[-1]
    prev_close = float(df_btc.loc[df_btc.index[-2], "close"])
    dump_close = prev_close * 0.980  # -2.0% 15m dump
    df_btc.loc[idx_last, ["open", "high", "low", "close"]] = [
        prev_close,
        prev_close,
        dump_close,
        dump_close,
    ]

    btc_ctx = compute_btc_context(df_btc, cfg)
    assert btc_ctx["btc_dump_blocked"] is True
    feats = compute_features(df1m, df5m, df15m, btc_ctx, cfg)

    ok, reason = btc_dump_gate(feats, cfg)
    assert ok is False
    assert "btc_dump_gate" in reason


def test_insufficient_history_rejected() -> None:
    cfg = ScanConfig()
    df1m, df5m, df15m, df_btc = _make_clean_breakout_bundle()
    btc_ctx = compute_btc_context(df_btc, cfg)
    feats = compute_features(df1m.tail(15), df5m.tail(20), df15m.tail(15), btc_ctx, cfg)

    ok, reason = insufficient_history(feats, cfg)
    assert ok is False
    assert "insufficient_history" in reason
    passed, reasons, _ = run_all_filters(feats, cfg)
    assert passed is False
    assert any("insufficient_history" in r for r in reasons)


def test_straight_parabolic_rsi_ramp_rejected_without_pullback() -> None:
    cfg = ScanConfig()
    df1m, df5m, df15m, df_btc = _make_clean_breakout_bundle()
    # Build a 6-bar straight vertical ramp (+1.35/bar, no red bar, no RSI dip) pushing 5m RSI(14) > 80 (~86.6).
    px = float(df5m.loc[df5m.index[-7], "close"])
    for offset in range(-6, 0):
        idx = df5m.index[offset]
        op = px
        cl = px + 1.35
        df5m.loc[idx, ["open", "high", "low", "close"]] = [op, cl + 0.05, op - 0.01, cl]
        px = cl

    btc_ctx = compute_btc_context(df_btc, cfg)
    feats = compute_features(df1m, df5m, df15m, btc_ctx, cfg)
    assert feats["rsi_5m"] > cfg.traps.max_rsi_overextended
    assert feats["has_recent_rsi_pullback"] is False

    ok, reason = overextended(feats, cfg)
    assert ok is False
    assert "overextended" in reason
    assert "no recent pullback" in reason


def test_rolling_over_with_minor_inside_wiggle_and_weak_close_rejected() -> None:
    cfg = ScanConfig()
    df1m, df5m, df15m, df_btc = _make_clean_breakout_bundle()
    # Spike peak 4 bars ago, lower highs with a tiny 1-tick inside bounce on bar -2, closing weak.
    sequence = [
        (-5, 100.10, 102.40, 100.05, 102.00),
        (-4, 102.00, 101.85, 101.30, 101.50),
        (-3, 101.50, 101.60, 101.00, 101.20),
        (-2, 101.20, 101.62, 100.90, 101.05),
        (-1, 101.05, 101.20, 100.40, 100.50),
    ]
    for offset, op, hi, lo, cl in sequence:
        idx = df5m.index[offset]
        df5m.loc[idx, ["open", "high", "low", "close"]] = [op, hi, lo, cl]

    btc_ctx = compute_btc_context(df_btc, cfg)
    feats = compute_features(df1m, df5m, df15m, btc_ctx, cfg)

    ok_roll, _ = rolling_over(feats, cfg)
    ok_wick, _ = long_upper_wick(feats, cfg)
    assert ok_roll is False
    assert ok_wick is False


def test_modest_breakout_candle_is_not_flagged_as_spike() -> None:
    cfg = ScanConfig()
    df1m, df5m, df15m, df_btc = _make_clean_breakout_bundle()
    # Keep bars -5..-2 flat and print a modest ~1.4x ATR breakout bar where >70% of the move is on that bar.
    for offset in (-5, -4, -3, -2):
        idx = df5m.index[offset]
        df5m.loc[idx, ["open", "high", "low", "close"]] = [100.00, 100.10, 99.95, 100.02]
    idx_last = df5m.index[-1]
    df5m.loc[idx_last, ["open", "high", "low", "close"]] = [100.02, 100.80, 100.00, 100.75]

    btc_ctx = compute_btc_context(df_btc, cfg)
    feats = compute_features(df1m, df5m, df15m, btc_ctx, cfg)

    assert feats["move_3_6_max_atr"] >= cfg.traps.min_move_atr_for_spike_check
    assert feats["single_candle_move_share"] > cfg.traps.max_single_candle_move_share
    assert feats["last_candle_atr_ratio"] < cfg.traps.spike_min_candle_atr

    ok, reason = single_candle_spike(feats, cfg)
    assert ok is True
    assert reason == ""

