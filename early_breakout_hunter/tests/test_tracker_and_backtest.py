"""Unit tests for SQLite SignalJournal, outcome evaluation, slice_as_of causality, and walk-forward backtest."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import pytest

from backtest import WalkForwardResult, run_walk_forward_backtest, slice_as_of
from config import BacktestConfig, ConfirmConfig, ScanConfig
from features import compute_btc_context, compute_features
from tracker import SignalJournal, evaluate_outcomes, evaluate_single_outcome


def _make_closed_5m_series(
    start: datetime,
    n_bars: int,
    *,
    base_price: float = 100.0,
    drift: float = 0.0,
    osc_amp: float = 0.14,
    wick_pad: float = 0.22,
    base_volume: float = 1000.0,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    prev_close = base_price
    for i in range(n_bars):
        ot = start + timedelta(minutes=5 * i)
        ct = ot + timedelta(minutes=5) - timedelta(milliseconds=1)
        osc = osc_amp if (i % 2 == 0) else -osc_amp * 0.9
        op = prev_close
        cl = max(0.01, base_price + drift * i + osc)
        hi = max(op, cl) + wick_pad
        lo = max(0.005, min(op, cl) - wick_pad)
        vol = base_volume * (1.0 + 0.04 * ((i % 5) - 2))
        tr = int(round(100 * (vol / max(base_volume, 1.0))))
        rows.append(
            {
                "open_time": ot,
                "open": op,
                "high": hi,
                "low": lo,
                "close": cl,
                "volume": vol,
                "close_time": ct,
                "num_trades": tr,
                "taker_buy_base": vol * 0.55,
                "taker_buy_quote": vol * 0.55 * cl,
            }
        )
        prev_close = cl
    return pd.DataFrame(rows)


def _resample_15m(df5m: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for i in range(0, len(df5m) - 2, 3):
        chunk = df5m.iloc[i : i + 3]
        rows.append(
            {
                "open_time": chunk["open_time"].iloc[0],
                "open": float(chunk["open"].iloc[0]),
                "high": float(chunk["high"].max()),
                "low": float(chunk["low"].min()),
                "close": float(chunk["close"].iloc[-1]),
                "volume": float(chunk["volume"].sum()),
                "close_time": chunk["close_time"].iloc[-1],
                "num_trades": int(chunk["num_trades"].sum()),
                "taker_buy_base": float(chunk["taker_buy_base"].sum()),
                "taker_buy_quote": float(chunk["taker_buy_quote"].sum()),
            }
        )
    return pd.DataFrame(rows)


def test_slice_as_of_leaks_zero_future_candles() -> None:
    start = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    df5m = _make_closed_5m_series(start, 90)

    # Choose an exact cutoff in the middle of bar index 70 (open_time < cutoff < close_time).
    in_progress_bar = df5m.iloc[70]
    cutoff = in_progress_bar["open_time"] + timedelta(minutes=2)

    sliced = slice_as_of(df5m, cutoff)
    # Only bars 0..69 (whose close_time <= cutoff) must remain; bar 70 (in-progress) and 71..89 must be excluded.
    assert len(sliced) == 70
    assert (sliced["close_time"] <= pd.Timestamp(cutoff)).all()
    assert sliced["open_time"].iloc[-1] == df5m["open_time"].iloc[69]

    # Mutate all future bars (>= index 70) violently; causal features as of `cutoff` must remain bit-identical.
    df5m_tampered = df5m.copy()
    df5m_tampered.loc[70:, ["high", "close", "volume"]] = [9999.0, 9999.0, 1e9]

    df15m = _resample_15m(df5m)
    df15m_tampered = _resample_15m(df5m_tampered)
    btc_15m = _resample_15m(_make_closed_5m_series(start, 90, base_price=60_000.0, drift=10.0, osc_amp=10.0, wick_pad=40.0))

    cfg = ScanConfig()
    btc_ctx = compute_btc_context(slice_as_of(btc_15m, cutoff), cfg)
    f_clean = compute_features(None, slice_as_of(df5m, cutoff), slice_as_of(df15m, cutoff), btc_ctx, cfg)
    f_tampered = compute_features(None, slice_as_of(df5m_tampered, cutoff), slice_as_of(df15m_tampered, cutoff), btc_ctx, cfg)

    assert f_clean["close_5m"] == f_tampered["close_5m"]
    assert f_clean["early_score"] == f_tampered["early_score"]
    assert f_clean["vol_zscore_5m"] == f_tampered["vol_zscore_5m"]


def test_tracker_journal_and_evaluate_outcomes_horizons_and_stats() -> None:
    cfg = ScanConfig()
    journal = SignalJournal(":memory:", cfg=cfg)
    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    # Signal 1: Winning trade hitting TP1 then TP2 with full 4h horizon data.
    # Entry=100.0, Stop=99.0 (1R = 1.0), TP1=101.5, TP2=102.5.
    journal.log_signal(
        symbol="WINUSDT",
        signal_type="BUY",
        timestamp=t0,
        price=100.0,
        early_score=86.0,
        net_score=84.0,
        grade="A",
        reasons_for=["Volume spike + breakout"],
        risks_against=["Crypto volatility"],
        filter_states={"filters_passed": True},
        trade_plan={
            "entry_low": 99.8,
            "entry_high": 100.2,
            "stop_price": 99.0,
            "tp1_price": 101.5,
            "tp2_price": 102.5,
            "grade": "A",
        },
    )

    # Signal 2: Losing trade hitting SL first.
    journal.log_signal(
        symbol="LOSSUSDT",
        signal_type="BUY",
        timestamp=t0,
        price=100.0,
        early_score=68.0,
        net_score=66.0,
        grade="B",
        reasons_for=["Breakout hold"],
        risks_against=["Range 15m"],
        filter_states={"filters_passed": True},
        trade_plan={
            "entry_low": 99.8,
            "entry_high": 100.2,
            "stop_price": 99.0,
            "tp1_price": 101.5,
            "tp2_price": 102.5,
            "grade": "B",
        },
    )

    # Signal 3: CONFIRMED log entry.
    journal.log_signal(
        symbol="WINUSDT",
        signal_type="CONFIRMED",
        timestamp=t0,
        price=100.0,
        early_score=86.0,
        reasons_for=["3 clean scans"],
        risks_against=[],
        filter_states={"state": "CONFIRMED"},
    )

    # Build 48 x 5m future bars (= 4 hours) for WINUSDT and LOSSUSDT.
    win_rows: list[dict[str, Any]] = []
    loss_rows: list[dict[str, Any]] = []
    for i in range(48):
        ot = t0 + timedelta(minutes=5 * i)
        ct = ot + timedelta(minutes=5) - timedelta(milliseconds=1)
        # WINUSDT climbs smoothly past TP1 (at bar 3 -> +15m..20m) and TP2 (at bar 10 -> +50m)
        px_w = 100.2 + 0.35 * min(i, 12)
        win_rows.append(
            {
                "open_time": ot,
                "open": px_w - 0.1,
                "high": px_w + 0.15,
                "low": max(99.7, px_w - 0.2),
                "close": px_w,
                "volume": 2000.0,
                "close_time": ct,
            }
        )
        # LOSSUSDT dips below stop (99.0) on bar 2 (+10m) before bouncing later
        px_l = 98.7 if i == 2 else 99.6
        loss_rows.append(
            {
                "open_time": ot,
                "open": 99.8,
                "high": 100.2 if i != 2 else 99.5,
                "low": 98.6 if i == 2 else 99.3,
                "close": px_l,
                "volume": 1800.0,
                "close_time": ct,
            }
        )

    outcomes_df, stats = evaluate_outcomes(
        journal,
        {"WINUSDT": pd.DataFrame(win_rows), "LOSSUSDT": pd.DataFrame(loss_rows)},
        cfg,
        signal_type="BUY",
    )
    assert len(outcomes_df) == 2

    win_row = outcomes_df.loc[outcomes_df["symbol"] == "WINUSDT"].iloc[0]
    loss_row = outcomes_df.loc[outcomes_df["symbol"] == "LOSSUSDT"].iloc[0]

    assert win_row["first_hit"] == "TP1"
    assert win_row["status"] == "TP2_AFTER_TP1"
    assert win_row["r_multiple"] > 1.5  # Net of slippage & taker fees
    assert pd.notna(win_row["mfe_15m_r"])
    assert pd.notna(win_row["mfe_30m_r"])
    assert pd.notna(win_row["mfe_60m_r"])
    assert pd.notna(win_row["mfe_4h_r"])
    assert win_row["mfe_4h_r"] >= win_row["mfe_15m_r"]

    assert loss_row["first_hit"] == "SL"
    assert loss_row["status"] == "SL_FIRST"
    assert loss_row["r_multiple"] < -1.0  # -1R plus taker fees & slippage

    assert stats["signal_count"] == 2
    assert stats["win_rate"] == pytest.approx(0.5)
    assert stats["profit_factor"] > 1.0
    assert stats["max_drawdown_r"] >= 0.0
    bucket_map = {b["bucket"]: b for b in stats["score_bucket_breakdown"]}
    assert bucket_map["85-100"]["signal_count"] == 1
    assert bucket_map["65-75"]["signal_count"] == 1
    assert len(journal.get_signals("CONFIRMED")) == 1
    journal.close()


def test_evaluate_single_outcome_conservative_same_bar_sl_priority() -> None:
    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    # Single future bar touches BOTH stop (99.0) and TP1 (101.5): SL must win conservatively.
    fut = pd.DataFrame(
        [
            {
                "open_time": t0,
                "open": 100.0,
                "high": 102.0,
                "low": 98.5,
                "close": 101.8,
                "volume": 1000.0,
                "close_time": t0 + timedelta(minutes=5) - timedelta(milliseconds=1),
            }
        ]
    )
    res = evaluate_single_outcome(
        signal_time=t0,
        entry_price=100.0,
        stop_price=99.0,
        tp1_price=101.5,
        tp2_price=102.5,
        future_candles=fut,
    )
    assert res["first_hit"] == "SL"
    assert res["status"] == "SL_FIRST"
    assert res["r_multiple"] < -1.0


def test_walk_forward_backtest_reports_oos_only_and_executes_oos_breakout() -> None:
    start = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    n_bars = 300  # 60% IS = bars 0..179; 40% OOS = bars 180..299

    btc_5m = _make_closed_5m_series(start, n_bars, base_price=60_000.0, drift=8.0, osc_amp=10.0, wick_pad=45.0)
    btc_15m = _resample_15m(btc_5m)

    alt_5m = _make_closed_5m_series(start, n_bars, base_price=100.0, drift=0.002, osc_amp=0.14, wick_pad=0.22)
    # Inject a clean multi-bar breakout inside the OOS (last 40%) window at bars 210..215,
    # followed by sustained continuation for TP1/TP2 evaluation.
    breakout_seq = [
        (210, 100.25, 100.55, 100.18, 100.48, 2200.0, 220, 0.58),
        (211, 100.48, 100.78, 100.42, 100.72, 2700.0, 270, 0.61),
        (212, 100.72, 101.02, 100.66, 100.96, 3300.0, 330, 0.64),
        (213, 100.96, 101.28, 100.90, 101.22, 3600.0, 360, 0.66),
    ]
    for idx_i, op, hi, lo, cl, vol, tr, tb in breakout_seq:
        alt_5m.loc[idx_i, "open"] = op
        alt_5m.loc[idx_i, "high"] = hi
        alt_5m.loc[idx_i, "low"] = lo
        alt_5m.loc[idx_i, "close"] = cl
        alt_5m.loc[idx_i, "volume"] = vol
        alt_5m.loc[idx_i, "num_trades"] = tr
        alt_5m.loc[idx_i, "taker_buy_base"] = vol * tb
        alt_5m.loc[idx_i, "taker_buy_quote"] = vol * tb * cl

    for j in range(214, 260):
        px = 101.22 + 0.12 * (j - 213)
        alt_5m.loc[j, ["open", "high", "low", "close"]] = [px - 0.05, px + 0.12, px - 0.10, px]

    alt_15m = _resample_15m(alt_5m)

    cfg = ScanConfig(
        confirm=ConfirmConfig(confirm_scans=2, min_hold_closes=2, min_confirm_score=55.0),
        backtest=BacktestConfig(in_sample_ratio=0.60, tune_min_trades=99),
    )
    result: WalkForwardResult = run_walk_forward_backtest(
        ["SOLUSDT"],
        {"BTCUSDT": {"15m": btc_15m}, "SOLUSDT": {"5m": alt_5m, "15m": alt_15m}},
        cfg,
        tune_in_sample=True,
    )

    assert not hasattr(result, "in_sample_stats")
    assert result.oos_start_utc >= alt_5m["close_time"].iloc[180].to_pydatetime()
    assert isinstance(result.oos_stats, dict)
    if not result.oos_trades.empty:
        trade_times = pd.to_datetime(result.oos_trades["timestamp"], utc=True)
        assert (trade_times >= pd.Timestamp(result.oos_start_utc)).all()
        assert (trade_times <= pd.Timestamp(result.oos_end_utc)).all()


def test_unfilled_limit_order_expires_without_diluting_executed_stats() -> None:
    from tracker import compute_outcome_stats

    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    # Runaway price never pulls back to entry_mid (100.0) before expiry (+15m).
    fut = _make_closed_5m_series(t0, 48, base_price=101.0, drift=0.05, osc_amp=0.05, wick_pad=0.10)
    unfilled = evaluate_single_outcome(
        signal_time=t0,
        entry_price=100.0,
        entry_low=99.8,
        entry_high=100.2,
        stop_price=99.0,
        tp1_price=101.5,
        tp2_price=102.5,
        future_candles=fut,
        plan_expiry_time=t0 + timedelta(minutes=15),
    )
    assert unfilled["status"] == "UNFILLED_EXPIRED"
    assert unfilled["filled"] is False
    assert unfilled["r_multiple"] == 0.0
    assert unfilled["mfe_15m_r"] is None

    stats = compute_outcome_stats(
        [
            unfilled,
            {"status": "TP2_AFTER_TP1", "r_multiple": 1.65, "early_score": 82.0},
        ]
    )
    assert stats["total_signals"] == 2
    assert stats["filled_count"] == 1
    assert stats["unfilled_count"] == 1
    assert stats["fill_rate"] == pytest.approx(0.5)
    assert stats["signal_count"] == 1
    assert stats["win_rate"] == pytest.approx(1.0)


def test_limit_fill_never_credits_tp1_on_entry_bar_and_flags_conflict() -> None:
    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    fut = pd.DataFrame(
        [
            # Bar 0 fills limit at 100.0 (low=99.9) and also reaches tp1=101.5, MUST NOT credit TP1 on entry bar!
            {
                "open_time": t0,
                "open": 100.3,
                "high": 101.8,
                "low": 99.9,
                "close": 101.0,
                "volume": 2000.0,
                "close_time": t0 + timedelta(minutes=5) - timedelta(milliseconds=1),
            },
            # Bar 1 hits both SL (99.0) and TP1 (101.5) -> conservative SL_FIRST + same_bar_conflict=True
            {
                "open_time": t0 + timedelta(minutes=5),
                "open": 100.8,
                "high": 101.7,
                "low": 98.8,
                "close": 99.1,
                "volume": 2200.0,
                "close_time": t0 + timedelta(minutes=10) - timedelta(milliseconds=1),
            },
        ]
    )
    res = evaluate_single_outcome(
        signal_time=t0,
        entry_price=100.0,
        entry_low=99.8,
        entry_high=100.2,
        stop_price=99.0,
        tp1_price=101.5,
        tp2_price=102.5,
        future_candles=fut,
        require_limit_fill=True,
    )
    assert res["filled"] is True
    assert res["status"] == "SL_FIRST"
    assert res["first_hit"] == "SL"
    assert res["same_bar_conflict"] is True


def test_time_stop_breakout_and_vwap_invalidation_exits() -> None:
    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    # 1. Time stop: 12+ bars stall between 100.0 and 100.3 (< +0.5R where 1R = 1.0) above breakout_level=99.8
    flat_rows: list[dict[str, Any]] = []
    for i in range(20):
        ot = t0 + timedelta(minutes=5 * i)
        flat_rows.append(
            {
                "open_time": ot,
                "open": 100.0,
                "high": 100.25,
                "low": 99.95,
                "close": 100.15,
                "volume": 1000.0,
                "close_time": ot + timedelta(minutes=5) - timedelta(milliseconds=1),
            }
        )
    ts_res = evaluate_single_outcome(
        signal_time=t0,
        entry_price=100.0,
        entry_low=99.9,
        entry_high=100.1,
        stop_price=99.0,
        tp1_price=101.5,
        tp2_price=102.5,
        future_candles=pd.DataFrame(flat_rows),
        breakout_level=99.8,
    )
    assert ts_res["status"] == "TIME_STOP"

    # 2. Breakout-level close invalidation on bar 2 (before hitting SL=98.5)
    brk_df = pd.DataFrame(flat_rows[:5])
    brk_df.loc[2, "close"] = 99.6  # Below breakout_level=99.8, above SL=98.5
    brk_df.loc[2, "low"] = 99.5
    brk_res = evaluate_single_outcome(
        signal_time=t0,
        entry_price=100.0,
        entry_low=99.9,
        entry_high=100.1,
        stop_price=98.5,
        tp1_price=102.0,
        tp2_price=103.5,
        future_candles=brk_df,
        breakout_level=99.8,
    )
    assert brk_res["status"] == "INVALIDATED_BREAKOUT"

    # 3. VWAP close invalidation after warmup bars (close above breakout_level=99.5, above SL=98.5, below session VWAP)
    vwap_rows = list(flat_rows[:8])
    for i in range(6):
        vwap_rows[i] = {**vwap_rows[i], "open": 100.3, "high": 100.4, "low": 100.0 if i == 0 else 100.2, "close": 100.3, "volume": 5000.0}
    vwap_rows[7] = {**vwap_rows[7], "open": 100.2, "high": 100.25, "low": 99.65, "close": 99.7, "volume": 1000.0}
    vwap_res = evaluate_single_outcome(
        signal_time=t0,
        entry_price=100.0,
        entry_low=99.9,
        entry_high=100.1,
        stop_price=98.5,
        tp1_price=102.0,
        tp2_price=103.5,
        future_candles=pd.DataFrame(vwap_rows),
        breakout_level=99.5,
    )
    assert vwap_res["status"] == "INVALIDATED_VWAP"


def test_post_tp1_causal_atr_trailing_stop_captures_profit() -> None:
    start = datetime(2026, 6, 1, 10, 0, 0, tzinfo=timezone.utc)
    prior = _make_closed_5m_series(start, 24, base_price=99.0, drift=0.04, osc_amp=0.05, wick_pad=0.10)
    t0 = start + timedelta(minutes=5 * 24)
    # Fill at 100.0 on bar 0, hit TP1 (101.5) on bar 1, climb to 102.3 (below TP2=103.5) so causal ATR trail
    # rises well above breakeven (100.0), then retrace smoothly to trigger TRAILING_STOP_AFTER_TP1.
    fut_seq = [
        (100.0, 100.3, 99.95, 100.2),  # bar 0: limit fill at 100.0
        (100.2, 101.6, 100.1, 101.5),  # bar 1: hits TP1 (101.5)
        (101.5, 102.1, 101.4, 102.0),  # bar 2
        (102.0, 102.4, 101.9, 102.3),  # bar 3: peak close -> trailing stop locks profit above 101.5
        (102.3, 102.3, 100.9, 101.0),  # bar 4: triggers causal ATR / EMA21 trailing exit before TP2 (103.5)
    ]
    fut_rows = []
    for i, (op, hi, lo, cl) in enumerate(fut_seq):
        ot = t0 + timedelta(minutes=5 * i)
        fut_rows.append(
            {
                "open_time": ot,
                "open": op,
                "high": hi,
                "low": lo,
                "close": cl,
                "volume": 2000.0,
                "close_time": ot + timedelta(minutes=5) - timedelta(milliseconds=1),
            }
        )
    res = evaluate_single_outcome(
        signal_time=t0,
        entry_price=100.0,
        entry_low=99.8,
        entry_high=100.2,
        stop_price=99.0,
        tp1_price=101.5,
        tp2_price=103.5,
        future_candles=pd.DataFrame(fut_rows),
        prior_candles=prior,
        apply_plan_exits=True,
    )
    assert res["status"] == "TRAILING_STOP_AFTER_TP1"
    assert res["first_hit"] == "TP1"
    assert res["r_multiple"] > 1.0


def test_journal_buy_only_stats_and_preserves_completed_outcomes() -> None:
    cfg = ScanConfig()
    journal = SignalJournal(":memory:", cfg=cfg)
    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    journal.log_signal(
        symbol="SOLUSDT",
        signal_type="CONFIRMED",
        timestamp=t0,
        price=100.0,
        early_score=85.0,
        reasons_for=["3 clean scans"],
    )
    journal.log_signal(
        symbol="SOLUSDT",
        signal_type="BUY",
        timestamp=t0,
        price=100.0,
        early_score=85.0,
        grade="A",
        trade_plan={
            "entry_low": 99.8,
            "entry_high": 100.2,
            "stop_price": 99.0,
            "tp1_price": 101.5,
            "tp2_price": 102.5,
            "grade": "A",
            "expiry_utc": (t0 + timedelta(minutes=15)).isoformat(),
        },
    )

    win_rows = [
        {
            "open_time": t0 + timedelta(minutes=5 * i),
            "open": 100.2 + 0.35 * min(i, 12) - 0.1,
            "high": 100.2 + 0.35 * min(i, 12) + 0.15,
            "low": max(99.7, 100.2 + 0.35 * min(i, 12) - 0.2),
            "close": 100.2 + 0.35 * min(i, 12),
            "volume": 2000.0,
            "close_time": t0 + timedelta(minutes=5 * (i + 1)) - timedelta(milliseconds=1),
        }
        for i in range(48)
    ]

    # Default evaluation evaluates BUY only and default get_stats() returns BUY only (no CONFIRMED mixing).
    journal.evaluate_outcomes({"SOLUSDT": pd.DataFrame(win_rows)}, cfg)
    stats = journal.get_stats(cfg)
    assert stats["signal_count"] == 1
    assert journal.get_outcomes().iloc[0]["status"] == "TP2_AFTER_TP1"

    # Later live scan window has only candles AFTER t0 + 10h -> must NOT overwrite completed outcome with INSUFFICIENT_DATA.
    stale_future = _make_closed_5m_series(t0 + timedelta(hours=10), 20, base_price=105.0)
    journal.evaluate_outcomes({"SOLUSDT": stale_future}, cfg)
    out_after = journal.get_outcomes(signal_type="BUY")
    assert len(out_after) == 1
    assert out_after.iloc[0]["status"] == "TP2_AFTER_TP1"
    assert int(out_after.iloc[0]["bars_evaluated"]) == 48
    journal.close()


def test_historical_kline_downloader_paginates_and_reuses_cache(tmp_path: Any) -> None:
    from binance_client import BinanceClient

    start = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    n_total = 1500
    all_raw = []
    for i in range(n_total):
        ot_ms = int((start + timedelta(minutes=5 * i)).timestamp() * 1000)
        ct_ms = ot_ms + 300_000 - 1
        px = 100.0 + 0.01 * i
        all_raw.append([ot_ms, f"{px:.4f}", f"{px + 0.2:.4f}", f"{px - 0.2:.4f}", f"{px + 0.05:.4f}", "1500.0", ct_ms, "150000.0", 120, "800.0", "80000.0", "0"])

    calls: list[dict[str, Any]] = []

    def fake_request_json(endpoint: str, params: dict[str, Any] | None = None, *, symbol: str | None = None) -> Any:
        assert endpoint == "/api/v3/klines"
        assert params is not None
        calls.append(dict(params))
        s_ms = int(params["startTime"])
        e_ms = int(params["endTime"])
        lim = int(params["limit"])
        page = [row for row in all_raw if row[0] >= s_ms and row[0] <= e_ms]
        return page[:lim]

    cfg = ScanConfig(backtest=BacktestConfig(history_cache_dir=str(tmp_path)))
    client = BinanceClient(cfg)
    client._request_json = fake_request_json  # type: ignore[method-assign]

    end = start + timedelta(minutes=5 * n_total)
    df1 = client.get_historical_klines("SOLUSDT", "5m", start, end, use_cache=True)
    assert len(calls) == 2
    assert len(df1) == n_total
    assert df1["open_time"].is_monotonic_increasing

    # Second call over exact or sub-range must hit local gzip cache with 0 network calls.
    calls.clear()
    df2 = client.get_historical_klines("SOLUSDT", "5m", start + timedelta(hours=2), end - timedelta(hours=2), use_cache=True)
    assert len(calls) == 0
    assert not df2.empty
    assert (df2["open_time"] >= pd.Timestamp(start + timedelta(hours=2))).all()
    assert (df2["close_time"] <= pd.Timestamp(end - timedelta(hours=2))).all()
    client.close()


def test_walk_forward_backtest_honest_limit_fill_and_retest() -> None:
    start = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    n_bars = 300
    btc_5m = _make_closed_5m_series(start, n_bars, base_price=60_000.0, drift=8.0, osc_amp=10.0, wick_pad=45.0)
    btc_15m = _resample_15m(btc_5m)
    alt_5m = _make_closed_5m_series(start, n_bars, base_price=100.0, drift=0.002, osc_amp=0.14, wick_pad=0.22)

    breakout_seq = [
        (210, 100.25, 100.55, 100.18, 100.48, 2200.0, 220, 0.58),
        (211, 100.48, 100.78, 100.42, 100.72, 2700.0, 270, 0.61),
        (212, 100.72, 101.02, 100.66, 100.96, 3300.0, 330, 0.64),
        (213, 100.96, 101.28, 100.90, 101.22, 3600.0, 360, 0.66),
    ]
    for idx_i, op, hi, lo, cl, vol, tr, tb in breakout_seq:
        alt_5m.loc[idx_i, ["open", "high", "low", "close", "volume", "num_trades", "taker_buy_base", "taker_buy_quote"]] = [
            op, hi, lo, cl, vol, tr, vol * tb, vol * tb * cl
        ]

    # Immediate bar 214 dips cleanly into the retest entry zone (~100.3..100.9) without breaking stop, then rallies to TP1/TP2!
    alt_5m.loc[214, ["open", "high", "low", "close"]] = [101.15, 101.25, 100.10, 101.05]
    for j in range(215, 260):
        px = 101.25 + 0.14 * (j - 214)
        alt_5m.loc[j, ["open", "high", "low", "close"]] = [px - 0.05, px + 0.14, px - 0.08, px]

    alt_15m = _resample_15m(alt_5m)
    cfg = ScanConfig(
        confirm=ConfirmConfig(confirm_scans=2, min_hold_closes=2, min_confirm_score=55.0),
        backtest=BacktestConfig(in_sample_ratio=0.60, tune_min_trades=99, require_limit_fill=True),
    )
    res = run_walk_forward_backtest(
        ["SOLUSDT"],
        {"BTCUSDT": {"15m": btc_15m}, "SOLUSDT": {"5m": alt_5m, "15m": alt_15m}},
        cfg,
        tune_in_sample=False,
    )
    assert not res.oos_trades.empty
    filled_trades = res.oos_trades.loc[res.oos_trades["filled"] == True]  # noqa: E712
    assert len(filled_trades) >= 1
    assert float(filled_trades.iloc[0]["r_multiple"]) > 0.5

