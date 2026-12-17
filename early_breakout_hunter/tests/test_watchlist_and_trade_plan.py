"""Unit tests for Layer 6 WatchlistStateMachine and Layer 7 TradePlan."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from typing import Any

import pandas as pd
import pytest

from config import ConfirmConfig, ScanConfig, TradeConfig
from trade_plan import (
    DepthPersistenceResult,
    build_trade_plan,
    check_depth_persistence,
)
from watchlist import SetupState, WatchlistStateMachine


def _make_df5m(base_low: float = 99.40, last_close: float = 100.40) -> pd.DataFrame:
    end = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    rows: list[dict[str, Any]] = []
    for i in range(12):
        ot = end - timedelta(minutes=5 * (12 - i))
        cl = last_close if i == 11 else 99.80 + 0.03 * i
        rows.append(
            {
                "open_time": ot,
                "open": cl - 0.10,
                "high": cl + 0.15,
                "low": base_low if i == 8 else cl - 0.25,
                "close": cl,
                "volume": 2000.0,
                "close_time": ot + timedelta(minutes=5) - timedelta(milliseconds=1),
                "num_trades": 200,
                "taker_buy_base": 1200.0,
                "taker_buy_quote": 1200.0 * cl,
            }
        )
    return pd.DataFrame(rows)


def _clean_features(
    *,
    close_5m: float = 100.40,
    low_5m: float = 100.05,
    breakout_level_5m: float = 100.00,
    vwap_5m: float = 99.90,
    atr_5m: float = 0.50,
    rvol_5m: float = 2.1,
    vol_zscore_5m: float = 2.8,
    taker_buy_ratio_mean_3: float = 0.60,
    taker_buy_ratio_last_5m: float = 0.62,
    early_score: float = 82.0,
    overhead_resistance_price: float | None = None,
) -> dict[str, Any]:
    return {
        "close_5m": close_5m,
        "low_5m": low_5m,
        "breakout_level_5m": breakout_level_5m,
        "breakout_pct_5m": ((close_5m - breakout_level_5m) / breakout_level_5m) * 100.0,
        "is_n_candle_breakout_5m": close_5m > breakout_level_5m,
        "vwap_5m": vwap_5m,
        "atr_5m": atr_5m,
        "rvol_5m": rvol_5m,
        "vol_zscore_5m": vol_zscore_5m,
        "vol_expanded_count_3": 3,
        "taker_buy_ratio_mean_3": taker_buy_ratio_mean_3,
        "taker_buy_ratio_last_5m": taker_buy_ratio_last_5m,
        "rel_strength_1h_vs_btc_pct": 1.8,
        "bb_expanding": True,
        "trend_state_15m": "UPTREND",
        "spread_pct": 0.05,
        "btc_dump_blocked": False,
        "overhead_resistance_price": overhead_resistance_price,
        "early_score": early_score,
    }


def test_state_machine_detected_confirming_confirmed_and_serialization() -> None:
    cfg = ScanConfig(confirm=ConfirmConfig(confirm_scans=3, min_hold_closes=2))
    sm = WatchlistStateMachine(cfg)
    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    # Scan 1 -> DETECTED
    e1 = sm.update_symbol(
        "SOLUSDT",
        _clean_features(close_5m=100.40, low_5m=100.10),
        filters_passed=True,
        now_utc=t0,
        candle_time=t0,
    )
    assert e1 is not None
    assert e1.state == SetupState.DETECTED
    assert e1.consecutive_clean_scans == 1

    # Serialize and restore from JSON dict (simulating st.session_state / SQLite persistence)
    raw_json = json.dumps(sm.to_dict())
    sm_restored = WatchlistStateMachine.from_dict(json.loads(raw_json), cfg)

    # Scan 2 (clean retest holding above breakout level) -> CONFIRMING
    t1 = t0 + timedelta(minutes=5)
    e2 = sm_restored.update_symbol(
        "SOLUSDT",
        _clean_features(close_5m=100.55, low_5m=100.05),
        filters_passed=True,
        now_utc=t1,
        candle_time=t1,
    )
    assert e2 is not None
    assert e2.state == SetupState.CONFIRMING
    assert e2.consecutive_clean_scans == 2
    assert e2.retest_held is True
    assert e2.hold_closes == 2

    # Scan 3 (clean follow-through, volume + taker buy healthy) -> CONFIRMED
    t2 = t1 + timedelta(minutes=5)
    e3 = sm_restored.update_symbol(
        "SOLUSDT",
        _clean_features(close_5m=100.80, low_5m=100.45),
        filters_passed=True,
        now_utc=t2,
        candle_time=t2,
    )
    assert e3 is not None
    assert e3.state == SetupState.CONFIRMED
    assert e3.consecutive_clean_scans == 3
    assert [h["to"] for h in e3.history] == ["DETECTED", "CONFIRMING", "CONFIRMED"]


def test_state_machine_blocks_confirmed_when_volume_or_taker_weak() -> None:
    cfg = ScanConfig(confirm=ConfirmConfig(confirm_scans=2, min_hold_closes=2))
    sm = WatchlistStateMachine(cfg)
    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    sm.update_symbol("AVAXUSDT", _clean_features(), filters_passed=True, now_utc=t0, candle_time=t0)

    # RVOL drops to 1.0 (above invalidation floor 0.70, but below min_confirm_rvol 1.30)
    t1 = t0 + timedelta(minutes=5)
    e2 = sm.update_symbol(
        "AVAXUSDT",
        _clean_features(rvol_5m=1.0),
        filters_passed=True,
        now_utc=t1,
        candle_time=t1,
    )
    assert e2 is not None
    assert e2.state == SetupState.CONFIRMING


def test_state_machine_invalidation_paths() -> None:
    cfg = ScanConfig()
    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(minutes=5)

    # 1. Close below breakout level -> INVALIDATED
    sm1 = WatchlistStateMachine(cfg)
    sm1.update_symbol("AAAUSDT", _clean_features(close_5m=100.40), filters_passed=True, now_utc=t0, candle_time=t0)
    res1 = sm1.update_symbol("AAAUSDT", _clean_features(close_5m=99.85, vwap_5m=99.50), filters_passed=True, now_utc=t1, candle_time=t1)
    assert res1 is not None and res1.state == SetupState.INVALIDATED
    assert "below breakout level" in res1.transition_reason

    # 2. Loss of VWAP (even while still above breakout level) -> INVALIDATED
    sm2 = WatchlistStateMachine(cfg)
    sm2.update_symbol("BBBUSDT", _clean_features(close_5m=100.40, vwap_5m=100.10), filters_passed=True, now_utc=t0, candle_time=t0)
    res2 = sm2.update_symbol("BBBUSDT", _clean_features(close_5m=100.20, vwap_5m=100.35), filters_passed=True, now_utc=t1, candle_time=t1)
    assert res2 is not None and res2.state == SetupState.INVALIDATED
    assert "VWAP" in res2.transition_reason

    # 3. Volume death -> INVALIDATED
    sm3 = WatchlistStateMachine(cfg)
    sm3.update_symbol("CCCUSDT", _clean_features(), filters_passed=True, now_utc=t0, candle_time=t0)
    res3 = sm3.update_symbol("CCCUSDT", _clean_features(rvol_5m=0.45), filters_passed=True, now_utc=t1, candle_time=t1)
    assert res3 is not None and res3.state == SetupState.INVALIDATED
    assert "Volume died" in res3.transition_reason


def test_state_machine_expired_and_late_transitions() -> None:
    cfg = ScanConfig(confirm=ConfirmConfig(state_ttl_seconds=600, max_chase_pct_from_trigger=1.8))
    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    # EXPIRED after timeout
    sm_exp = WatchlistStateMachine(cfg)
    sm_exp.update_symbol("EXPUSDT", _clean_features(), filters_passed=True, now_utc=t0, candle_time=t0)
    res_exp = sm_exp.update_symbol(
        "EXPUSDT",
        _clean_features(),
        filters_passed=True,
        now_utc=t0 + timedelta(seconds=605),
        candle_time=t0 + timedelta(minutes=5),
    )
    assert res_exp is not None and res_exp.state == SetupState.EXPIRED

    # LATE when price chases > 1.8% above breakout trigger
    sm_late = WatchlistStateMachine(cfg)
    sm_late.update_symbol("LATEUSDT", _clean_features(close_5m=100.40), filters_passed=True, now_utc=t0, candle_time=t0)
    res_late = sm_late.update_symbol(
        "LATEUSDT",
        _clean_features(close_5m=102.20),
        filters_passed=True,
        now_utc=t0 + timedelta(minutes=2),
        candle_time=t0 + timedelta(minutes=5),
    )
    assert res_late is not None and res_late.state == SetupState.LATE


def test_build_trade_plan_approved_and_sizing_formula() -> None:
    df5m = _make_df5m(base_low=99.40, last_close=100.40)
    feats = _clean_features(close_5m=100.40, breakout_level_5m=100.00, overhead_resistance_price=103.50)

    # 1a. Verify zero-cost formula parity when fees/slippage/cost-sizing are disabled.
    zero_cost_cfg = ScanConfig(
        trade=TradeConfig(
            account_equity_usdt=10_000.0,
            risk_per_trade_pct=0.75,
            max_position_pct=100.0,
            fee_pct_per_side=0.0,
            exit_slippage_pct=0.0,
            include_costs_in_sizing=False,
        )
    )
    zero_plan = build_trade_plan("SOLUSDT", feats, df5m, zero_cost_cfg)
    assert zero_plan.approved is True
    expected_zero_qty = (10_000.0 * 0.0075) / (zero_plan.entry_mid - zero_plan.stop_price)
    assert zero_plan.position_qty == pytest.approx(expected_zero_qty, rel=1e-6)
    assert zero_plan.risk_amount_usdt == pytest.approx(75.0, rel=1e-6)

    # 1b. Verify default cost-inclusive sizing keeps worst-case stop-out loss (incl. fees & slippage) <= $75.00
    #     and measures blended TP1/TP2 net_rr honestly (< gross blended 2.0R).
    uncapped_cfg = ScanConfig(trade=TradeConfig(account_equity_usdt=10_000.0, risk_per_trade_pct=0.75, max_position_pct=100.0))
    plan = build_trade_plan("SOLUSDT", feats, df5m, uncapped_cfg)
    assert plan.approved is True
    assert plan.action == "BUY"
    assert plan.grade in ("A", "B")
    assert plan.entry_low <= plan.entry_mid <= plan.entry_high
    assert plan.entry_high <= 100.00 * (1.0 + uncapped_cfg.trade.entry_max_above_breakout_pct / 100.0) + 1e-9
    assert plan.stop_price < 99.40
    assert plan.tp1_close_pct == pytest.approx(50.0)
    assert plan.tp2_price > plan.tp1_price > plan.entry_mid
    assert plan.time_stop_minutes == 60
    assert len(plan.reasons_for) >= 1
    assert len(plan.risks_against) >= 1
    assert plan.position_qty < zero_plan.position_qty
    assert plan.risk_amount_usdt == pytest.approx(75.0, rel=1e-5)

    eff_entry = plan.entry_mid * (1.0 + plan.estimated_slippage_pct / 100.0)
    eff_stop = plan.stop_price * (1.0 - uncapped_cfg.trade.exit_slippage_pct / 100.0)
    fee_r = uncapped_cfg.trade.fee_pct_per_side / 100.0
    worst_case_loss = plan.position_qty * ((eff_entry - eff_stop) + (eff_entry + eff_stop) * fee_r)
    assert worst_case_loss == pytest.approx(75.0, rel=1e-5)
    assert uncapped_cfg.trade.min_net_reward_risk_ratio <= plan.net_rr < 2.0

    # 2. Verify max_position_pct cap enforces risk discipline
    capped_cfg = ScanConfig(trade=TradeConfig(account_equity_usdt=10_000.0, risk_per_trade_pct=0.75, max_position_pct=15.0))
    capped_plan = build_trade_plan("SOLUSDT", feats, df5m, capped_cfg)
    assert capped_plan.approved is True
    assert capped_plan.position_notional_usdt == pytest.approx(1500.0, rel=1e-6)


def test_build_trade_plan_rejects_when_costs_destroy_blended_net_rr() -> None:
    df5m = _make_df5m(base_low=99.40, last_close=100.40)
    feats = _clean_features(
        close_5m=100.40,
        breakout_level_5m=100.00,
        overhead_resistance_price=103.50,
    )
    feats["spread_pct"] = 0.14
    high_cost_cfg = ScanConfig(
        trade=TradeConfig(
            fee_pct_per_side=0.25,
            exit_slippage_pct=0.15,
            min_net_reward_risk_ratio=1.30,
        )
    )
    plan = build_trade_plan("SOLUSDT", feats, df5m, high_cost_cfg)
    assert plan.approved is False
    assert plan.action == "NO TRADE"
    assert "rr_too_low" in plan.rejection_reason
    assert plan.net_rr < high_cost_cfg.trade.min_net_reward_risk_ratio


def test_build_trade_plan_rejects_low_rr_to_resistance() -> None:
    cfg = ScanConfig()
    df5m = _make_df5m(base_low=99.40, last_close=100.40)
    # Resistance at 101.20 gives ~1.10R, well below min_reward_risk_ratio (1.8)
    feats = _clean_features(close_5m=100.40, breakout_level_5m=100.00, overhead_resistance_price=101.20)

    plan = build_trade_plan("SOLUSDT", feats, df5m, cfg)
    assert plan.approved is False
    assert plan.action == "NO TRADE"
    assert "rr_too_low" in plan.rejection_reason
    assert plan.rr_to_resistance < cfg.trade.min_reward_risk_ratio


def test_build_trade_plan_rejects_high_slippage_and_chasing_and_btc_avoid() -> None:
    cfg = ScanConfig()
    df5m = _make_df5m(base_low=99.40, last_close=100.40)

    # 1. Thin ask book -> slippage_too_high
    thin_asks = pd.DataFrame(
        {
            "price": [100.45, 102.00],
            "qty": [2.0, 50.0],
            "notional": [200.9, 5100.0],
        }
    )
    feats = _clean_features(close_5m=100.40, breakout_level_5m=100.00)
    slip_plan = build_trade_plan("SOLUSDT", feats, df5m, cfg, depth_info={"asks": thin_asks})
    assert slip_plan.approved is False
    assert slip_plan.action == "NO TRADE"
    assert "slippage_too_high" in slip_plan.rejection_reason

    # 2. Chasing > max_entry_chase_pct -> NO TRADE
    chase_feats = _clean_features(close_5m=102.50, breakout_level_5m=100.00)
    chase_plan = build_trade_plan("SOLUSDT", chase_feats, df5m, cfg)
    assert chase_plan.approved is False
    assert "entry_chasing" in chase_plan.rejection_reason

    # 3. BTC dump gate -> AVOID (spot cannot short)
    btc_feats = {**_clean_features(), "btc_dump_blocked": True, "btc_gate_reason": "BTC 15m drop -1.8%"}
    avoid_plan = build_trade_plan("SOLUSDT", btc_feats, df5m, cfg)
    assert avoid_plan.approved is False
    assert avoid_plan.action == "AVOID"


def test_depth_persistence_flags_vanishing_bid_wall_as_secondary_risk() -> None:
    cfg = ScanConfig()
    snap1 = {
        "bids": pd.DataFrame(
            [
                {"price": 100.00, "qty": 20.0, "notional": 2000.0},
                {"price": 99.90, "qty": 20.0, "notional": 1998.0},
                {"price": 99.80, "qty": 250.0, "notional": 24950.0},  # Large bid wall
                {"price": 99.70, "qty": 15.0, "notional": 1495.5},
            ]
        )
    }
    # 7s later: price stayed at 100.00 (wall was NOT filled), yet 99.80 wall vanished!
    snap2 = {
        "bids": pd.DataFrame(
            [
                {"price": 100.00, "qty": 22.0, "notional": 2200.0},
                {"price": 99.90, "qty": 18.0, "notional": 1798.2},
                {"price": 99.80, "qty": 5.0, "notional": 499.0},
                {"price": 99.70, "qty": 15.0, "notional": 1495.5},
            ]
        )
    }
    snapshots = iter([snap1, snap2])
    slept: list[float] = []

    dp: DepthPersistenceResult = check_depth_persistence(
        "SOLUSDT",
        lambda _sym: next(snapshots),
        cfg,
        wait_seconds=7.0,
        sleep_fn=slept.append,
    )
    assert slept == [7.0]
    assert dp.checked is True
    assert dp.spoof_warning is True
    assert len(dp.vanished_walls) == 1

    # Secondary check only: adds to risks_against without acting as primary signal
    df5m = _make_df5m(base_low=99.40, last_close=100.40)
    plan = build_trade_plan("SOLUSDT", _clean_features(), df5m, cfg, depth_persistence=dp)
    assert plan.approved is True
    assert any("vanished" in r.lower() for r in plan.risks_against)


def test_build_trade_plan_rejects_empty_explicit_ask_book() -> None:
    cfg = ScanConfig()
    df5m = _make_df5m(base_low=99.40, last_close=100.40)
    empty_asks = pd.DataFrame(columns=["price", "qty", "notional"])
    plan = build_trade_plan("SOLUSDT", _clean_features(), df5m, cfg, depth_info={"asks": empty_asks})
    assert plan.approved is False
    assert plan.action == "NO TRADE"
    assert "slippage_too_high" in plan.rejection_reason


def test_rescanning_same_closed_candle_cannot_confirm() -> None:
    cfg = ScanConfig(confirm=ConfirmConfig(confirm_scans=3, min_hold_closes=2))
    sm = WatchlistStateMachine(cfg)
    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    # Scan 1 (breakout candle closes) -> DETECTED
    e1 = sm.update_symbol(
        "SOLUSDT",
        _clean_features(close_5m=100.40, low_5m=100.05),
        filters_passed=True,
        now_utc=t0,
        candle_time=t0,
    )
    assert e1 is not None
    assert e1.state == SetupState.DETECTED
    assert e1.hold_closes == 1
    assert e1.retest_held is False

    # Scan 2 (30s later, same closed 5m candle) -> CONFIRMING, no fake retest or extra hold_close
    e2 = sm.update_symbol(
        "SOLUSDT",
        _clean_features(close_5m=100.40, low_5m=100.05),
        filters_passed=True,
        now_utc=t0 + timedelta(seconds=30),
        candle_time=t0,
    )
    assert e2 is not None
    assert e2.state == SetupState.CONFIRMING
    assert e2.consecutive_clean_scans == 2
    assert e2.hold_closes == 1
    assert e2.retest_held is False

    # Scan 3 (60s later, still same closed 5m candle) -> must remain CONFIRMING, not CONFIRMED
    e3 = sm.update_symbol(
        "SOLUSDT",
        _clean_features(close_5m=100.40, low_5m=100.05),
        filters_passed=True,
        now_utc=t0 + timedelta(seconds=60),
        candle_time=t0,
    )
    assert e3 is not None
    assert e3.state == SetupState.CONFIRMING
    assert e3.consecutive_clean_scans == 3
    assert e3.hold_closes == 1
    assert e3.retest_held is False

    # Scan 4 (new closed 5m candle) -> retest and hold close count, confirming the setup
    t1 = t0 + timedelta(minutes=5)
    e4 = sm.update_symbol(
        "SOLUSDT",
        _clean_features(close_5m=100.55, low_5m=100.05),
        filters_passed=True,
        now_utc=t1,
        candle_time=t1,
    )
    assert e4 is not None
    assert e4.state == SetupState.CONFIRMED
    assert e4.hold_closes == 2
    assert e4.retest_held is True

