"""Unit tests for Stage 6 candle_patterns, candle_stop, features integration, and pattern_research."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import pytest

from candle_patterns import (
    ALL_PATTERN_NAMES,
    bullish_engulfing,
    candle_context,
    candle_stop,
    failed_breakout_wick,
    inside_bar_breakout,
    pin_bar_rejection,
    strong_close_breakout,
)
from config import CandlePatternConfig, ScanConfig
from features import compute_btc_context, compute_features
from pattern_research import format_research_table, run_pattern_research


def _make_range_bars(
    n_bars: int = 40,
    *,
    base_price: float = 100.0,
    osc_amp: float = 0.25,
    wick_pad: float = 0.15,
    base_volume: float = 1000.0,
    taker_ratio: float = 0.55,
    start: datetime | None = None,
) -> pd.DataFrame:
    t0 = start or datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    rows: list[dict[str, Any]] = []
    prev_close = base_price
    for i in range(n_bars):
        ot = t0 + timedelta(minutes=5 * i)
        ct = ot + timedelta(minutes=5) - timedelta(milliseconds=1)
        op = prev_close
        cl = base_price + (osc_amp if i % 2 == 0 else -osc_amp)
        hi = max(op, cl) + wick_pad
        lo = min(op, cl) - wick_pad
        vol = base_volume * (1.0 + 0.03 * ((i % 4) - 1.5))
        rows.append(
            {
                "open_time": ot,
                "open": op,
                "high": hi,
                "low": lo,
                "close": cl,
                "volume": vol,
                "close_time": ct,
                "num_trades": 100,
                "taker_buy_base": vol * taker_ratio,
                "taker_buy_quote": vol * taker_ratio * cl,
            }
        )
        prev_close = cl
    return pd.DataFrame(rows)


def test_bullish_engulfing_positive_and_negative() -> None:
    df = _make_range_bars(10, base_price=100.0, osc_amp=0.10, wick_pad=0.05)
    # Positive case at last bar (-1): bearish bar -2 engulfed by larger bullish bar -1.
    df.loc[df.index[-2], ["open", "high", "low", "close"]] = [100.30, 100.35, 99.95, 100.00]
    df.loc[df.index[-1], ["open", "high", "low", "close"]] = [99.95, 100.55, 99.90, 100.50]

    sig = bullish_engulfing(df)
    assert bool(sig.iloc[-1]) is True

    # Negative case: tiny bullish candle inside prior bearish body -> False.
    df_neg = df.copy()
    df_neg.loc[df_neg.index[-1], ["open", "high", "low", "close"]] = [100.02, 100.20, 100.00, 100.18]
    assert bool(bullish_engulfing(df_neg).iloc[-1]) is False


def test_pin_bar_rejection_positive_and_negative() -> None:
    df = _make_range_bars(10, base_price=100.0)
    # Long lower wick (99.00 -> 100.20), close in top 30% (100.35 / range 1.40 = 96%).
    df.loc[df.index[-1], ["open", "high", "low", "close"]] = [100.20, 100.40, 99.00, 100.35]
    assert bool(pin_bar_rejection(df).iloc[-1]) is True

    # Negative case: weak close in bottom half despite lower wick -> False.
    df_neg = df.copy()
    df_neg.loc[df_neg.index[-1], ["open", "high", "low", "close"]] = [100.20, 100.40, 99.00, 99.45]
    assert bool(pin_bar_rejection(df_neg).iloc[-1]) is False


def test_inside_bar_breakout_positive_and_negative() -> None:
    df = _make_range_bars(10, base_price=100.0)
    # Bar -3 mother: 99.60..100.60; Bar -2 inside: 99.80..100.40; Bar -1 breakout close 100.90 > 100.60.
    df.loc[df.index[-3], ["open", "high", "low", "close"]] = [99.80, 100.60, 99.60, 100.40]
    df.loc[df.index[-2], ["open", "high", "low", "close"]] = [100.30, 100.40, 99.80, 100.10]
    df.loc[df.index[-1], ["open", "high", "low", "close"]] = [100.15, 101.00, 100.10, 100.90]
    assert bool(inside_bar_breakout(df).iloc[-1]) is True

    # Negative case: bar -2 violates mother high (not an inside bar) -> False.
    df_neg = df.copy()
    df_neg.loc[df_neg.index[-2], "high"] = 100.75
    assert bool(inside_bar_breakout(df_neg).iloc[-1]) is False


def test_strong_close_breakout_and_failed_breakout_wick() -> None:
    df = _make_range_bars(30, base_price=100.0, osc_amp=0.15, wick_pad=0.10)
    # Prior 20-bar high is ~100.25.
    # Positive strong_close_breakout: closes strongly above 100.25 in top 30% with strong body.
    df_strong = df.copy()
    df_strong.loc[df_strong.index[-1], ["open", "high", "low", "close"]] = [100.10, 101.20, 100.05, 101.10]
    assert bool(strong_close_breakout(df_strong).iloc[-1]) is True
    assert bool(failed_breakout_wick(df_strong).iloc[-1]) is False

    # Positive failed_breakout_wick (trap): spikes above 100.25 to 101.60, then rejects back to 100.10.
    df_trap = df.copy()
    df_trap.loc[df_trap.index[-1], ["open", "high", "low", "close"]] = [100.05, 101.60, 100.00, 100.10]
    assert bool(failed_breakout_wick(df_trap).iloc[-1]) is True
    assert bool(strong_close_breakout(df_trap).iloc[-1]) is False


def test_candle_context_gates_location_volume_and_taker_buy() -> None:
    # Build range 99.8..100.3, then break out on bar -3 and retest breakout zone on bar -1 with pin bar.
    df = _make_range_bars(35, base_price=100.0, osc_amp=0.15, wick_pad=0.15, base_volume=1000.0, taker_ratio=0.53)
    # Bar -3 breaks above ~100.30.
    df.loc[df.index[-3], ["open", "high", "low", "close", "volume", "taker_buy_base"]] = [
        100.10,
        100.85,
        100.05,
        100.75,
        2200.0,
        2200.0 * 0.60,
    ]
    # Bar -2 slight pullback staying above breakout zone.
    df.loc[df.index[-2], ["open", "high", "low", "close", "volume", "taker_buy_base"]] = [
        100.75,
        100.80,
        100.40,
        100.55,
        1200.0,
        1200.0 * 0.54,
    ]
    # Bar -1 retests 100.30 zone with high-volume high-taker-buy pin bar rejection.
    df.loc[df.index[-1], ["open", "high", "low", "close", "volume", "taker_buy_base"]] = [
        100.60,
        100.85,
        100.22,
        100.80,
        2500.0,
        2500.0 * 0.64,
    ]

    ctx_ok = candle_context(df)
    assert bool(ctx_ok["raw_pin_bar_rejection"].iloc[-1]) is True
    assert bool(ctx_ok["at_breakout_retest_zone"].iloc[-1]) is True
    assert bool(ctx_ok["volume_ok"].iloc[-1]) is True
    assert bool(ctx_ok["taker_buy_ok"].iloc[-1]) is True
    assert bool(ctx_ok["pin_bar_rejection"].iloc[-1]) is True

    # 1. Fail RVOL gate -> contextual pattern must NOT fire.
    df_low_vol = df.copy()
    df_low_vol.loc[df_low_vol.index[-1], ["volume", "taker_buy_base"]] = [700.0, 700.0 * 0.64]
    ctx_lv = candle_context(df_low_vol)
    assert bool(ctx_lv["raw_pin_bar_rejection"].iloc[-1]) is True
    assert bool(ctx_lv["volume_ok"].iloc[-1]) is False
    assert bool(ctx_lv["pin_bar_rejection"].iloc[-1]) is False

    # 2. Fail taker buy gate -> contextual pattern must NOT fire.
    df_low_tb = df.copy()
    df_low_tb.loc[df_low_tb.index[-1], "taker_buy_base"] = 2500.0 * 0.40
    ctx_ltb = candle_context(df_low_tb)
    assert bool(ctx_ltb["taker_buy_ok"].iloc[-1]) is False
    assert bool(ctx_ltb["pin_bar_rejection"].iloc[-1]) is False

    # 3. Fail location gate (standalone pin bar in mid-air far away from support & resistance).
    df_mid = _make_range_bars(35, base_price=100.0, osc_amp=0.10, wick_pad=0.08, base_volume=1000.0, taker_ratio=0.55)
    # Create an isolated resistance spike at 106.0 (idx 20, close <= range high so no breakout)
    # and a confirmed swing low at 94.0 (idx 26), then float near 100.0 far from both 94.0 and 106.0.
    df_mid.loc[df_mid.index[20], ["open", "high", "low", "close"]] = [99.90, 106.0, 99.85, 99.95]
    df_mid.loc[df_mid.index[26], ["open", "high", "low", "close"]] = [99.90, 100.0, 94.0, 99.85]
    df_mid.loc[df_mid.index[-1], ["open", "high", "low", "close", "volume", "taker_buy_base"]] = [
        100.10,
        100.20,
        99.30,
        100.15,
        2600.0,
        2600.0 * 0.65,
    ]
    ctx_mid = candle_context(df_mid)
    assert bool(ctx_mid["raw_pin_bar_rejection"].iloc[-1]) is True
    assert bool(ctx_mid["at_context_zone"].iloc[-1]) is False
    assert bool(ctx_mid["pin_bar_rejection"].iloc[-1]) is False


def test_candle_stop_helper_valid_noise_and_oversized() -> None:
    df = _make_range_bars(15, base_price=100.0, osc_amp=0.10, wick_pad=0.10)
    atr = 1.0
    cfg = CandlePatternConfig(stop_base_lookback=3, stop_atr_buffer=0.35, min_stop_atr=0.60, max_stop_atr=3.00)

    # Normal setup: base low = 99.20, stop = 98.85, close = 100.20 -> distance = 1.35 ATR (approved).
    df.loc[df.index[-3], "low"] = 99.20
    df.loc[df.index[-1], ["low", "close"]] = [99.50, 100.20]
    ok_res = candle_stop(df, len(df) - 1, atr, cfg)
    assert ok_res.approved is True
    assert ok_res.stop_price == pytest.approx(99.20 - 0.35 * atr)
    assert ok_res.stop_distance_atr == pytest.approx(1.35)

    # Too tight (< min_stop_atr 0.60) -> rejected ("noise_zone").
    df_tight = df.copy()
    df_tight.loc[df_tight.index[-3:], "low"] = 100.05
    df_tight.loc[df_tight.index[-1], "close"] = 100.15  # stop=99.70 -> dist=0.45 ATR < 0.60
    tight_res = candle_stop(df_tight, len(df_tight) - 1, atr, cfg)
    assert tight_res.approved is False
    assert "noise_zone" in tight_res.reason

    # Too wide (> max_stop_atr 3.00) -> rejected ("rr_destroyed").
    df_wide = df.copy()
    df_wide.loc[df_wide.index[-2], "low"] = 96.00
    df_wide.loc[df_wide.index[-1], "close"] = 100.50  # stop=95.65 -> dist=4.85 ATR > 3.00
    wide_res = candle_stop(df_wide, len(df_wide) - 1, atr, cfg)
    assert wide_res.approved is False
    assert "rr_destroyed" in wide_res.reason


def test_no_in_progress_candle_or_future_data_leakage() -> None:
    df = _make_range_bars(40, base_price=100.0, osc_amp=0.15, wick_pad=0.10, base_volume=1000.0, taker_ratio=0.58)
    # Make bar 35 a strong close breakout.
    df.loc[df.index[35], ["open", "high", "low", "close", "volume", "taker_buy_base"]] = [
        100.00,
        101.10,
        99.95,
        101.00,
        3000.0,
        3000.0 * 0.65,
    ]
    cutoff = df["close_time"].iloc[36]

    # 1. Tampering future bars (37..39) must NOT change ANY detector or candle_context up to index 36.
    df_tampered = df.copy()
    df_tampered.loc[df_tampered.index[37:], ["high", "low", "close", "volume"]] = [9999.0, 1.0, 5000.0, 1e8]

    ctx_clean = candle_context(df.iloc[:37])
    ctx_tampered_cut = candle_context(df_tampered, now_utc=cutoff)
    for col in ALL_PATTERN_NAMES:
        pd.testing.assert_series_equal(
            ctx_clean[col].reset_index(drop=True),
            ctx_tampered_cut[col].iloc[:37].reset_index(drop=True),
            check_names=False,
        )
        # Future / unclosed rows (37..39) must strictly evaluate to False when now_utc=cutoff.
        assert bool(ctx_tampered_cut[col].iloc[37:].any()) is False

    # 2. Appending an in-progress candle with is_closed=False (e.g. a huge failed wick) must be ignored.
    df_with_open = df.iloc[:37].copy()
    df_with_open["is_closed"] = True
    open_bar = df_with_open.iloc[-1].copy()
    open_bar["open_time"] = df_with_open["open_time"].iloc[-1] + timedelta(minutes=5)
    open_bar["close_time"] = open_bar["open_time"] + timedelta(minutes=5) - timedelta(milliseconds=1)
    open_bar["high"] = 120.0
    open_bar["close"] = 99.0
    open_bar["is_closed"] = False
    df_with_open = pd.concat([df_with_open, pd.DataFrame([open_bar])], ignore_index=True)

    assert bool(failed_breakout_wick(df_with_open).iloc[-1]) is False
    assert bool(strong_close_breakout(df_with_open).iloc[-1]) is False
    ctx_open = candle_context(df_with_open)
    assert bool(ctx_open["failed_breakout_wick"].iloc[-1]) is False


def test_features_integration_default_off_and_optional_on() -> None:
    df5m = _make_range_bars(80, base_price=100.0, osc_amp=0.14, wick_pad=0.16, base_volume=1000.0, taker_ratio=0.56)
    df15m = _make_range_bars(70, base_price=98.0, osc_amp=0.10, wick_pad=0.12, base_volume=2500.0, taker_ratio=0.55)
    df1m = _make_range_bars(80, base_price=100.0, osc_amp=0.05, wick_pad=0.06, base_volume=200.0, taker_ratio=0.56)
    btc_15m = _make_range_bars(80, base_price=60_000.0, osc_amp=15.0, wick_pad=40.0, base_volume=500.0, taker_ratio=0.55)

    # Shape last 5m bar as a strong contextual breakout.
    df5m.loc[df5m.index[-1], ["open", "high", "low", "close", "volume", "taker_buy_base"]] = [
        100.10,
        101.10,
        100.05,
        101.00,
        3200.0,
        3200.0 * 0.66,
    ]

    cfg_off = ScanConfig()  # candle_patterns.enabled defaults to False
    assert cfg_off.candle_patterns.enabled is False
    btc_ctx = compute_btc_context(btc_15m, cfg_off)
    f_off = compute_features(df1m, df5m, df15m, btc_ctx, cfg_off)
    assert f_off["candle_patterns_enabled"] is False
    assert f_off["candle_pattern_bonus"] == 0.0
    assert f_off["candle_pattern_penalty"] == 0.0
    assert "candle_context_net" not in f_off["score_breakdown"]

    cfg_on = ScanConfig(candle_patterns=replace(cfg_off.candle_patterns, enabled=True))
    f_on = compute_features(df1m, df5m, df15m, btc_ctx, cfg_on)
    assert f_on["candle_patterns_enabled"] is True
    assert "strong_close_breakout" in f_on["candle_context_patterns"]
    assert f_on["candle_pattern_bonus"] > 0.0
    assert f_on["early_score"] >= f_off["early_score"]
    assert sum(f_on["score_breakdown"].values()) == pytest.approx(f_on["early_score"], abs=0.05)


def test_pattern_research_walk_forward_and_no_edge_flag(capsys: pytest.CaptureFixture[str]) -> None:
    start = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    sym_frames: dict[str, pd.DataFrame] = {}

    for sym_idx, sym in enumerate(("SOLUSDT", "AVAXUSDT")):
        df = _make_range_bars(260, base_price=100.0 + sym_idx * 5.0, osc_amp=0.14, wick_pad=0.14, base_volume=1000.0, taker_ratio=0.55, start=start)
        # Inject strong breakouts followed by clean rallies AND trap wicks followed by sell-offs in both IS and OOS.
        for trig in (50, 90, 180, 215):
            px_base = float(df["close"].iloc[trig - 1])
            df.loc[df.index[trig], ["open", "high", "low", "close", "volume", "taker_buy_base"]] = [
                px_base,
                px_base + 0.85,
                px_base - 0.05,
                px_base + 0.75,
                3200.0,
                3200.0 * 0.65,
            ]
            for j in range(1, 10):
                p = px_base + 0.75 + 0.35 * j
                df.loc[df.index[trig + j], ["open", "high", "low", "close"]] = [p - 0.1, p + 0.15, p - 0.15, p]
        # Inject a failed breakout wick trap in OOS that dumps to SL.
        trap_i = 235
        trap_base = float(df["high"].iloc[trap_i - 20 : trap_i].max())
        df.loc[df.index[trap_i], ["open", "high", "low", "close", "volume", "taker_buy_base"]] = [
            trap_base - 0.15,
            trap_base + 1.20,
            trap_base - 0.25,
            trap_base - 0.05,
            3000.0,
            3000.0 * 0.45,
        ]
        for j in range(1, 6):
            p = trap_base - 0.50 * j
            df.loc[df.index[trap_i + j], ["open", "high", "low", "close"]] = [p + 0.1, p + 0.2, p - 0.4, p]
        sym_frames[sym] = df

    res = run_pattern_research(sym_frames, ScanConfig(), print_table=True)
    captured = capsys.readouterr().out
    assert "Pattern" in captured
    assert "NO EDGE - disabled" in captured

    summary = res.summary
    assert set(summary["pattern"].tolist()) == set(ALL_PATTERN_NAMES)
    assert {"count", "win_rate", "avg_r", "expectancy", "profit_factor", "status"}.issubset(summary.columns)
    assert not hasattr(res, "in_sample_stats")

    # failed_breakout_wick is a trap (losing long expectancy / low count) -> must be flagged "NO EDGE - disabled".
    trap_row = summary.loc[summary["pattern"] == "failed_breakout_wick"].iloc[0]
    assert trap_row["status"] == "NO EDGE - disabled"
    assert isinstance(format_research_table(summary), str)
