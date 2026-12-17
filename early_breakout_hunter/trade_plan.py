"""Layer 7 SPOT trade-plan generator, position sizer, and secondary depth persistence check.

Constructs entry zones near the breakout/retest level (never market-chasing),
structural + ATR stops, TP1 (50% partial) / TP2 / trailing & time-stop rules,
R:R measured to nearest real overhead resistance, and risk-based spot sizing.
No streamlit imports.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from config import ScanConfig, TradeConfig, TrapConfig

PCT_SCALE = 100.0
MIN_EPS = 1e-12


def _resolve_configs(cfg: ScanConfig | TradeConfig | None) -> tuple[TradeConfig, TrapConfig]:
    if isinstance(cfg, ScanConfig):
        return cfg.trade, cfg.traps
    if isinstance(cfg, TradeConfig):
        return cfg, TrapConfig()
    return TradeConfig(), TrapConfig()


def _finite_float(mapping: Mapping[str, Any], key: str) -> float | None:
    val = mapping.get(key)
    if val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if np.isfinite(num) else None


@dataclass(frozen=True)
class DepthPersistenceResult:
    """Secondary order-book bid persistence diagnostic (never a primary signal)."""

    checked: bool
    spoof_warning: bool
    vanished_walls: list[dict[str, float]] = field(default_factory=list)
    bid_retention_ratio: float = 1.0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_depth_snapshots(
    snap1: Mapping[str, Any],
    snap2: Mapping[str, Any],
    cfg: ScanConfig | TradeConfig | None = None,
) -> DepthPersistenceResult:
    """Compare two bid depth snapshots taken 5-10s apart to detect vanishing walls."""
    trcfg, _ = _resolve_configs(cfg)
    bids1 = snap1.get("bids")
    bids2 = snap2.get("bids")
    if not isinstance(bids1, pd.DataFrame) or not isinstance(bids2, pd.DataFrame) or bids1.empty or bids2.empty:
        return DepthPersistenceResult(
            checked=False,
            spoof_warning=False,
            bid_retention_ratio=1.0,
            note="Depth persistence skipped (incomplete bid book snapshot)",
        )

    b1 = bids1.copy()
    b2 = bids2.copy()
    if "notional" not in b1.columns:
        b1["notional"] = b1["price"] * b1["qty"]
    if "notional" not in b2.columns:
        b2["notional"] = b2["price"] * b2["qty"]

    med_notional = float(b1["notional"].median()) if not b1.empty else 0.0
    wall_threshold = max(trcfg.wall_min_notional_usdt, trcfg.wall_median_multiple * med_notional)
    walls = b1.loc[b1["notional"] >= wall_threshold]

    total_b1 = float(b1["notional"].sum())
    total_b2 = float(b2["notional"].sum())
    retention = (total_b2 / total_b1) if total_b1 > MIN_EPS else 1.0

    if walls.empty:
        return DepthPersistenceResult(
            checked=True,
            spoof_warning=False,
            vanished_walls=[],
            bid_retention_ratio=float(retention),
            note="No oversized bid walls detected in initial depth snapshot",
        )

    best_bid_2 = float(b2["price"].max())
    tol_ratio = trcfg.wall_price_match_pct / PCT_SCALE
    vanished: list[dict[str, float]] = []

    for _, wall in walls.iterrows():
        w_price = float(wall["price"])
        w_notional = float(wall["notional"])
        # If best_bid_2 dropped below the wall price, the wall may have been filled by real selling.
        if best_bid_2 < w_price * (1.0 - tol_ratio):
            continue
        matched = b2.loc[(b2["price"] >= w_price * (1.0 - tol_ratio)) & (b2["price"] <= w_price * (1.0 + tol_ratio))]
        rem_notional = float(matched["notional"].sum()) if not matched.empty else 0.0
        rem_ratio = rem_notional / max(w_notional, MIN_EPS)
        if rem_ratio < trcfg.wall_vanish_remaining_ratio:
            vanished.append(
                {
                    "price": w_price,
                    "initial_notional": w_notional,
                    "remaining_notional": rem_notional,
                    "remaining_ratio": rem_ratio,
                }
            )

    spoof_warning = len(vanished) > 0
    note = (
        f"Secondary depth check: {len(vanished)} bid wall(s) vanished without being filled"
        if spoof_warning
        else "Secondary depth check: bid walls persisted across re-sample"
    )
    return DepthPersistenceResult(
        checked=True,
        spoof_warning=spoof_warning,
        vanished_walls=vanished,
        bid_retention_ratio=float(retention),
        note=note,
    )


def check_depth_persistence(
    symbol: str,
    depth_source: Any,
    cfg: ScanConfig | TradeConfig | None = None,
    *,
    wait_seconds: float | None = None,
    sleep_fn: Callable[[float], Any] = time.sleep,
) -> DepthPersistenceResult:
    """Sample bid order book twice 5-10s apart and flag walls that vanish (secondary check only)."""
    trcfg, trap_cfg = _resolve_configs(cfg)
    raw_wait = trcfg.depth_persistence_wait_sec if wait_seconds is None else float(wait_seconds)
    clamped_wait = float(
        np.clip(
            raw_wait,
            trcfg.depth_persistence_min_wait_sec,
            trcfg.depth_persistence_max_wait_sec,
        )
    )

    def _fetch() -> Mapping[str, Any]:
        if hasattr(depth_source, "get_depth"):
            return depth_source.get_depth(symbol, limit=trap_cfg.depth_limit)
        if callable(depth_source):
            return depth_source(symbol)
        raise ValueError("depth_source must implement get_depth(symbol, limit) or be callable")

    try:
        snap1 = _fetch()
        sleep_fn(clamped_wait)
        snap2 = _fetch()
    except Exception as exc:
        return DepthPersistenceResult(
            checked=False,
            spoof_warning=False,
            bid_retention_ratio=1.0,
            note=f"Depth persistence check failed safely: {exc}",
        )
    return compare_depth_snapshots(snap1, snap2, cfg)


def _estimate_book_slippage_pct(
    asks: pd.DataFrame | None,
    order_notional_usdt: float,
    spread_pct: float,
    *,
    depth_supplied: bool = False,
) -> tuple[float, bool]:
    """Walk the ask book to estimate execution slippage (%) for `order_notional_usdt`."""
    if asks is None or not isinstance(asks, pd.DataFrame) or asks.empty:
        if depth_supplied:
            return float("inf"), False
        return max(0.0, 0.5 * spread_pct), True

    df = asks.sort_values("price", ascending=True).copy()
    if "notional" not in df.columns:
        df["notional"] = df["price"] * df["qty"]
    best_ask = float(df["price"].iloc[0])
    if best_ask <= 0.0:
        return float("inf"), False

    remaining = max(0.0, float(order_notional_usdt))
    if remaining <= MIN_EPS:
        return max(0.0, 0.5 * spread_pct), True

    filled_notional = 0.0
    filled_qty = 0.0
    for _, row in df.iterrows():
        px = float(row["price"])
        lvl_notional = float(row["notional"])
        if px <= 0.0 or lvl_notional <= 0.0:
            continue
        take = min(remaining, lvl_notional)
        filled_notional += take
        filled_qty += take / px
        remaining -= take
        if remaining <= MIN_EPS:
            break

    if remaining > MIN_EPS or filled_qty <= MIN_EPS:
        return float("inf"), False

    vwap_fill = filled_notional / filled_qty
    impact_pct = max(0.0, ((vwap_fill - best_ask) / best_ask) * PCT_SCALE)
    return float(0.5 * max(0.0, spread_pct) + impact_pct), True


@dataclass(frozen=True)
class TradePlan:
    """Complete spot trade plan (or explicit NO TRADE / AVOID decision)."""

    symbol: str
    approved: bool
    action: str
    grade: str
    entry_low: float
    entry_high: float
    entry_mid: float
    stop_price: float
    stop_pct: float
    tp1_price: float
    tp1_close_pct: float
    tp2_price: float
    trailing_rule: str
    time_stop_minutes: int
    time_stop_rule: str
    rr_to_resistance: float
    net_rr: float
    nearest_resistance_price: float | None
    position_qty: float
    position_notional_usdt: float
    risk_amount_usdt: float
    estimated_slippage_pct: float
    expiry_utc: datetime
    invalidation_text: str
    reasons_for: list[str]
    risks_against: list[str]
    rejection_reason: str = ""
    depth_persistence: DepthPersistenceResult | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["expiry_utc"] = self.expiry_utc.isoformat()
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TradePlan:
        dp_raw = data.get("depth_persistence")
        dp_obj = DepthPersistenceResult(**dp_raw) if isinstance(dp_raw, Mapping) else None
        raw_exp = data.get("expiry_utc")
        if isinstance(raw_exp, str):
            exp_dt = datetime.fromisoformat(raw_exp)
            exp_dt = exp_dt.replace(tzinfo=timezone.utc) if exp_dt.tzinfo is None else exp_dt.astimezone(timezone.utc)
        elif isinstance(raw_exp, datetime):
            exp_dt = raw_exp.replace(tzinfo=timezone.utc) if raw_exp.tzinfo is None else raw_exp.astimezone(timezone.utc)
        else:
            exp_dt = datetime.now(timezone.utc)
        return cls(
            symbol=str(data["symbol"]),
            approved=bool(data["approved"]),
            action=str(data["action"]),
            grade=str(data["grade"]),
            entry_low=float(data["entry_low"]),
            entry_high=float(data["entry_high"]),
            entry_mid=float(data["entry_mid"]),
            stop_price=float(data["stop_price"]),
            stop_pct=float(data["stop_pct"]),
            tp1_price=float(data["tp1_price"]),
            tp1_close_pct=float(data["tp1_close_pct"]),
            tp2_price=float(data["tp2_price"]),
            trailing_rule=str(data["trailing_rule"]),
            time_stop_minutes=int(data["time_stop_minutes"]),
            time_stop_rule=str(data["time_stop_rule"]),
            rr_to_resistance=float(data["rr_to_resistance"]),
            net_rr=float(data["net_rr"]),
            nearest_resistance_price=float(data["nearest_resistance_price"]) if data.get("nearest_resistance_price") is not None else None,
            position_qty=float(data["position_qty"]),
            position_notional_usdt=float(data["position_notional_usdt"]),
            risk_amount_usdt=float(data["risk_amount_usdt"]),
            estimated_slippage_pct=float(data["estimated_slippage_pct"]),
            expiry_utc=exp_dt,
            invalidation_text=str(data["invalidation_text"]),
            reasons_for=[str(x) for x in data.get("reasons_for", [])],
            risks_against=[str(x) for x in data.get("risks_against", [])],
            rejection_reason=str(data.get("rejection_reason", "")),
            depth_persistence=dp_obj,
        )


def _rejected_plan(
    symbol: str,
    *,
    action: str,
    reason: str,
    now_utc: datetime,
    expiry_seconds: int,
    reasons_for: list[str],
    risks_against: list[str],
    entry_low: float = 0.0,
    entry_high: float = 0.0,
    entry_mid: float = 0.0,
    stop_price: float = 0.0,
    stop_pct: float = 0.0,
    rr_to_resistance: float = 0.0,
    net_rr: float = 0.0,
    nearest_resistance_price: float | None = None,
    estimated_slippage_pct: float = 0.0,
    depth_persistence: DepthPersistenceResult | None = None,
) -> TradePlan:
    return TradePlan(
        symbol=symbol,
        approved=False,
        action=action,
        grade="N/A",
        entry_low=float(entry_low),
        entry_high=float(entry_high),
        entry_mid=float(entry_mid),
        stop_price=float(stop_price),
        stop_pct=float(stop_pct),
        tp1_price=0.0,
        tp1_close_pct=0.0,
        tp2_price=0.0,
        trailing_rule="",
        time_stop_minutes=0,
        time_stop_rule="",
        rr_to_resistance=float(rr_to_resistance),
        net_rr=float(net_rr),
        nearest_resistance_price=nearest_resistance_price,
        position_qty=0.0,
        position_notional_usdt=0.0,
        risk_amount_usdt=0.0,
        estimated_slippage_pct=float(estimated_slippage_pct),
        expiry_utc=now_utc + timedelta(seconds=expiry_seconds),
        invalidation_text=reason,
        reasons_for=reasons_for or ["Setup evaluated against breakout criteria"],
        risks_against=risks_against or [reason],
        rejection_reason=reason,
        depth_persistence=depth_persistence,
    )


def build_trade_plan(
    symbol: str,
    features: Mapping[str, Any],
    df5m: pd.DataFrame | None,
    cfg: ScanConfig | TradeConfig | None = None,
    *,
    soft_penalties: Sequence[Any] = (),
    depth_info: Mapping[str, Any] | None = None,
    depth_persistence: DepthPersistenceResult | None = None,
    now_utc: datetime | None = None,
) -> TradePlan:
    """Build a SPOT breakout trade plan with strict R:R, slippage, and stop geometry checks."""
    trcfg, _ = _resolve_configs(cfg)
    sym = str(symbol).strip().upper()
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    else:
        now = now.astimezone(timezone.utc)

    reasons_for: list[str] = []
    risks_against: list[str] = []

    for item in soft_penalties:
        if hasattr(item, "reason"):
            risks_against.append(str(item.reason))
        elif isinstance(item, Mapping) and item.get("reason"):
            risks_against.append(str(item["reason"]))

    if depth_persistence is not None and depth_persistence.spoof_warning:
        risks_against.append(depth_persistence.note)

    # Gather reasons FOR from features.
    vol_z = _finite_float(features, "vol_zscore_5m")
    if vol_z is not None:
        reasons_for.append(f"5m volume impulse z={vol_z:.2f}")
    tb_mean = _finite_float(features, "taker_buy_ratio_mean_3")
    if tb_mean is not None:
        reasons_for.append(f"Taker buy aggression {tb_mean * PCT_SCALE:.1f}%")
    if features.get("is_n_candle_breakout_5m"):
        reasons_for.append("Closed above N-candle breakout resistance")
    rs_1h = _finite_float(features, "rel_strength_1h_vs_btc_pct")
    if rs_1h is not None and rs_1h > 0.0:
        reasons_for.append(f"Outperforming BTC by +{rs_1h:.2f}% (1h)")

    # Spot cannot short: BTC dump or bearish state becomes AVOID.
    if bool(features.get("btc_dump_blocked", False)):
        return _rejected_plan(
            sym,
            action="AVOID",
            reason=f"BTC market gate blocked longs: {features.get('btc_gate_reason', 'BTC bearish')}",
            now_utc=now,
            expiry_seconds=trcfg.plan_expiry_seconds,
            reasons_for=reasons_for,
            risks_against=risks_against,
            depth_persistence=depth_persistence,
        )

    close_5m = _finite_float(features, "close_5m")
    atr_5m = _finite_float(features, "atr_5m")
    brk_level = _finite_float(features, "breakout_level_5m")
    if (close_5m is None or close_5m <= 0.0) and df5m is not None and not df5m.empty and "close" in df5m.columns:
        close_5m = float(df5m["close"].iloc[-1])

    if close_5m is None or close_5m <= 0.0 or atr_5m is None or atr_5m <= 0.0 or df5m is None or df5m.empty:
        return _rejected_plan(
            sym,
            action="NO TRADE",
            reason="insufficient_data: valid 5m close, ATR, and candle history required",
            now_utc=now,
            expiry_seconds=trcfg.plan_expiry_seconds,
            reasons_for=reasons_for,
            risks_against=risks_against,
            depth_persistence=depth_persistence,
        )

    anchor_level = brk_level if (brk_level is not None and brk_level > 0.0) else close_5m

    # Reject chasing above breakout level (spot breakout entries use limit zone near retest/breakout).
    chase_pct = ((close_5m - anchor_level) / anchor_level) * PCT_SCALE
    if chase_pct > trcfg.max_entry_chase_pct:
        return _rejected_plan(
            sym,
            action="NO TRADE",
            reason=f"entry_chasing: price is +{chase_pct:.2f}% above breakout level (>{trcfg.max_entry_chase_pct:.2f}%)",
            now_utc=now,
            expiry_seconds=trcfg.plan_expiry_seconds,
            reasons_for=reasons_for,
            risks_against=risks_against,
            depth_persistence=depth_persistence,
        )

    # Entry zone anchored near breakout/retest level (never market-chasing).
    entry_low = max(
        anchor_level * (1.0 - trcfg.entry_retest_discount_pct / PCT_SCALE),
        anchor_level - trcfg.entry_zone_atr_below * atr_5m,
    )
    if close_5m < entry_low * (1.0 - trcfg.entry_slippage_buffer_pct / PCT_SCALE):
        return _rejected_plan(
            sym,
            action="NO TRADE",
            reason=f"below_breakout_zone: close {close_5m:.6g} already broke below retest entry low {entry_low:.6g}",
            now_utc=now,
            expiry_seconds=trcfg.plan_expiry_seconds,
            reasons_for=reasons_for,
            risks_against=risks_against,
            depth_persistence=depth_persistence,
        )
    entry_high_cap = anchor_level * (1.0 + trcfg.entry_max_above_breakout_pct / PCT_SCALE)
    entry_high_ref = close_5m * (1.0 + trcfg.entry_slippage_buffer_pct / PCT_SCALE)
    entry_high = min(entry_high_cap, entry_high_ref)
    if entry_high < entry_low:
        entry_high = max(entry_low, min(close_5m, entry_high_cap))
    entry_mid = 0.5 * (entry_low + entry_high)

    # Stop below breakout base structure + ATR buffer.
    base_slice = df5m.tail(trcfg.stop_structure_lookback)
    base_low = float(base_slice["low"].min()) if "low" in base_slice.columns else entry_mid - atr_5m
    structural_stop = base_low - trcfg.stop_base_atr_buffer * atr_5m
    atr_stop = entry_mid - trcfg.stop_atr_multiple * atr_5m
    candidate_stop = structural_stop if structural_stop < entry_mid else atr_stop

    stop_pct = ((entry_mid - candidate_stop) / entry_mid) * PCT_SCALE
    if stop_pct < trcfg.min_stop_pct:
        candidate_stop = entry_mid * (1.0 - trcfg.min_stop_pct / PCT_SCALE)
        stop_pct = trcfg.min_stop_pct

    if stop_pct > trcfg.max_stop_pct or candidate_stop <= 0.0:
        return _rejected_plan(
            sym,
            action="NO TRADE",
            reason=f"stop_too_wide: structural stop distance {stop_pct:.2f}% > max {trcfg.max_stop_pct:.2f}%",
            now_utc=now,
            expiry_seconds=trcfg.plan_expiry_seconds,
            reasons_for=reasons_for,
            risks_against=risks_against,
            entry_low=entry_low,
            entry_high=entry_high,
            entry_mid=entry_mid,
            stop_price=candidate_stop,
            stop_pct=stop_pct,
            depth_persistence=depth_persistence,
        )

    stop_price = float(candidate_stop)
    stop_distance = entry_mid - stop_price

    # Position sizing & slippage estimation (2-pass so book walk and cost-inclusive risk converge).
    risk_budget_usdt = trcfg.account_equity_usdt * (trcfg.risk_per_trade_pct / PCT_SCALE)
    max_notional = trcfg.account_equity_usdt * (trcfg.max_position_pct / PCT_SCALE)
    spread_pct = _finite_float(features, "spread_pct") or 0.05
    depth_supplied = depth_info is not None
    asks_df = depth_info.get("asks") if isinstance(depth_info, Mapping) else None

    fee_rate = max(0.0, float(trcfg.fee_pct_per_side)) / PCT_SCALE
    exit_slip_rate = max(0.0, float(trcfg.exit_slippage_pct)) / PCT_SCALE

    init_entry_slip_rate = max(0.0, 0.5 * spread_pct) / PCT_SCALE
    if trcfg.include_costs_in_sizing:
        eff_entry_init = entry_mid * (1.0 + init_entry_slip_rate)
        eff_stop_init = stop_price * (1.0 - exit_slip_rate)
        init_risk_per_unit = max(
            (eff_entry_init - eff_stop_init) + eff_entry_init * fee_rate + eff_stop_init * fee_rate,
            MIN_EPS,
        )
    else:
        init_risk_per_unit = max(stop_distance, MIN_EPS)

    init_notional = min(max_notional, (risk_budget_usdt / init_risk_per_unit) * entry_mid)
    est_slippage_pct, book_fillable = _estimate_book_slippage_pct(
        asks_df,
        init_notional,
        spread_pct,
        depth_supplied=depth_supplied,
    )
    if not book_fillable or not np.isfinite(est_slippage_pct) or est_slippage_pct > trcfg.max_estimated_slippage_pct:
        return _rejected_plan(
            sym,
            action="NO TRADE",
            reason=(
                f"slippage_too_high: estimated entry slippage {est_slippage_pct:.3f}% > "
                f"{trcfg.max_estimated_slippage_pct:.3f}%"
                if np.isfinite(est_slippage_pct)
                else "slippage_too_high: ask order book depth insufficient for position size"
            ),
            now_utc=now,
            expiry_seconds=trcfg.plan_expiry_seconds,
            reasons_for=reasons_for,
            risks_against=risks_against,
            entry_low=entry_low,
            entry_high=entry_high,
            entry_mid=entry_mid,
            stop_price=stop_price,
            stop_pct=stop_pct,
            estimated_slippage_pct=est_slippage_pct if np.isfinite(est_slippage_pct) else 999.0,
            depth_persistence=depth_persistence,
        )

    entry_slip_rate = max(0.0, float(est_slippage_pct)) / PCT_SCALE
    eff_entry_px = entry_mid * (1.0 + entry_slip_rate)
    eff_stop_exit_px = stop_price * (1.0 - exit_slip_rate)
    stop_loss_per_unit = max(
        (eff_entry_px - eff_stop_exit_px) + eff_entry_px * fee_rate + eff_stop_exit_px * fee_rate,
        MIN_EPS,
    )
    risk_per_unit_for_sizing = stop_loss_per_unit if trcfg.include_costs_in_sizing else max(stop_distance, MIN_EPS)

    raw_qty = risk_budget_usdt / risk_per_unit_for_sizing
    raw_notional = raw_qty * entry_mid
    position_notional = min(raw_notional, max_notional)

    # Re-walk ask book once if sized notional moved meaningfully after cost adjustment.
    if asks_df is not None and abs(position_notional - init_notional) / max(init_notional, MIN_EPS) > 0.02:
        est_slippage_2, book_fillable_2 = _estimate_book_slippage_pct(
            asks_df,
            position_notional,
            spread_pct,
            depth_supplied=depth_supplied,
        )
        if not book_fillable_2 or not np.isfinite(est_slippage_2) or est_slippage_2 > trcfg.max_estimated_slippage_pct:
            return _rejected_plan(
                sym,
                action="NO TRADE",
                reason=(
                    f"slippage_too_high: estimated entry slippage {est_slippage_2:.3f}% > "
                    f"{trcfg.max_estimated_slippage_pct:.3f}%"
                    if np.isfinite(est_slippage_2)
                    else "slippage_too_high: ask order book depth insufficient for position size"
                ),
                now_utc=now,
                expiry_seconds=trcfg.plan_expiry_seconds,
                reasons_for=reasons_for,
                risks_against=risks_against,
                entry_low=entry_low,
                entry_high=entry_high,
                entry_mid=entry_mid,
                stop_price=stop_price,
                stop_pct=stop_pct,
                estimated_slippage_pct=est_slippage_2 if np.isfinite(est_slippage_2) else 999.0,
                depth_persistence=depth_persistence,
            )
        est_slippage_pct = est_slippage_2
        entry_slip_rate = max(0.0, float(est_slippage_pct)) / PCT_SCALE
        eff_entry_px = entry_mid * (1.0 + entry_slip_rate)
        stop_loss_per_unit = max(
            (eff_entry_px - eff_stop_exit_px) + eff_entry_px * fee_rate + eff_stop_exit_px * fee_rate,
            MIN_EPS,
        )
        risk_per_unit_for_sizing = stop_loss_per_unit if trcfg.include_costs_in_sizing else max(stop_distance, MIN_EPS)
        raw_qty = risk_budget_usdt / risk_per_unit_for_sizing
        raw_notional = raw_qty * entry_mid

    if raw_notional > max_notional:
        position_notional = max_notional
        position_qty = position_notional / entry_mid
        actual_risk_usdt = position_qty * risk_per_unit_for_sizing
        risks_against.append(f"Position capped at {trcfg.max_position_pct:.1f}% max spot allocation")
    else:
        position_notional = raw_notional
        position_qty = raw_qty
        actual_risk_usdt = position_qty * risk_per_unit_for_sizing

    # RR measured to nearest real overhead swing resistance + honest blended TP1/TP2 net R:R.
    nearest_res = _finite_float(features, "overhead_resistance_price")
    if nearest_res is not None and nearest_res > entry_mid:
        rr_to_res = (nearest_res - entry_mid) / max(stop_distance, MIN_EPS)
        effective_target = min(nearest_res, entry_mid + trcfg.tp2_rr * stop_distance)
    else:
        nearest_res = None if (nearest_res is None or nearest_res <= entry_mid) else nearest_res
        rr_to_res = trcfg.tp2_rr
        effective_target = entry_mid + trcfg.tp2_rr * stop_distance

    tp1_price = entry_mid + trcfg.tp1_rr * stop_distance
    tp2_price = min(effective_target, entry_mid + trcfg.tp2_rr * stop_distance)
    if tp2_price <= tp1_price:
        tp2_price = effective_target
        if tp1_price >= tp2_price and tp2_price > entry_mid:
            tp1_price = entry_mid + 0.65 * (tp2_price - entry_mid)

    tp1_frac = float(np.clip(trcfg.tp1_close_pct / PCT_SCALE, 0.0, 1.0))
    tp1_exit_px = tp1_price * (1.0 - exit_slip_rate)
    tp2_exit_px = tp2_price * (1.0 - exit_slip_rate)
    tp1_net_pnl = (tp1_exit_px - eff_entry_px) - (eff_entry_px * fee_rate + tp1_exit_px * fee_rate)
    tp2_net_pnl = (tp2_exit_px - eff_entry_px) - (eff_entry_px * fee_rate + tp2_exit_px * fee_rate)
    blended_net_pnl = tp1_frac * tp1_net_pnl + (1.0 - tp1_frac) * tp2_net_pnl
    net_rr = max(0.0, blended_net_pnl / max(stop_loss_per_unit, MIN_EPS))

    if rr_to_res < trcfg.min_reward_risk_ratio or net_rr < trcfg.min_net_reward_risk_ratio:
        res_note = f" (resistance at {nearest_res:.6g})" if nearest_res is not None else ""
        return _rejected_plan(
            sym,
            action="NO TRADE",
            reason=(
                f"rr_too_low: measured R:R={rr_to_res:.2f} (min {trcfg.min_reward_risk_ratio:.2f}), "
                f"blended net R:R={net_rr:.2f} (min {trcfg.min_net_reward_risk_ratio:.2f}){res_note}"
            ),
            now_utc=now,
            expiry_seconds=trcfg.plan_expiry_seconds,
            reasons_for=reasons_for,
            risks_against=risks_against,
            entry_low=entry_low,
            entry_high=entry_high,
            entry_mid=entry_mid,
            stop_price=stop_price,
            stop_pct=stop_pct,
            rr_to_resistance=rr_to_res,
            net_rr=net_rr,
            nearest_resistance_price=nearest_res,
            estimated_slippage_pct=est_slippage_pct,
            depth_persistence=depth_persistence,
        )

    time_stop_minutes = int(trcfg.time_stop_candles_5m * 5)
    trailing_rule = (
        f"Close {trcfg.tp1_close_pct:.0f}% at TP1 ({tp1_price:.6g}), move stop to breakeven ({eff_entry_px:.6g}), "
        f"and trail remaining {100.0 - trcfg.tp1_close_pct:.0f}% below 5m EMA{trcfg.trailing_ema_period} / "
        f"{trcfg.trailing_atr_multiple:.1f}x ATR toward TP2."
    )
    time_stop_rule = (
        f"Exit at market after {time_stop_minutes}m ({trcfg.time_stop_candles_5m} closed 5m bars) "
        f"if trade has not reached +{trcfg.time_stop_min_progress_r:.1f}R or loses VWAP."
    )
    invalidation_text = (
        f"Invalidate on 5m close below stop ({stop_price:.6g}), close below breakout level "
        f"({anchor_level:.6g}), or loss of 5m VWAP."
    )

    # Compute net score & assign Grade A / B / C.
    raw_score = float(features.get("early_score", 0.0) or 0.0)
    penalty_sum = 0.0
    for item in soft_penalties:
        if hasattr(item, "points"):
            penalty_sum += float(item.points)
        elif isinstance(item, Mapping):
            penalty_sum += float(item.get("points", 0.0) or 0.0)
    if depth_persistence is not None and depth_persistence.spoof_warning:
        penalty_sum += trcfg.depth_spoof_penalty_points

    net_score = float(np.clip(raw_score - penalty_sum, 0.0, PCT_SCALE))
    if (
        net_score >= trcfg.grade_a_min_score
        and rr_to_res >= trcfg.grade_a_min_rr
        and net_rr >= trcfg.min_net_reward_risk_ratio
        and features.get("trend_state_15m") == "UPTREND"
    ):
        grade = "A"
    elif net_score >= trcfg.grade_b_min_score:
        grade = "B"
    else:
        grade = "C"

    if nearest_res is not None:
        risks_against.append(f"Nearest confirmed swing resistance overhead at {nearest_res:.6g} ({rr_to_res:.2f}R)")
    if not risks_against:
        risks_against.append("Residual crypto market volatility and BTC correlation risk")

    return TradePlan(
        symbol=sym,
        approved=True,
        action="BUY",
        grade=grade,
        entry_low=float(entry_low),
        entry_high=float(entry_high),
        entry_mid=float(entry_mid),
        stop_price=float(stop_price),
        stop_pct=float(stop_pct),
        tp1_price=float(tp1_price),
        tp1_close_pct=float(trcfg.tp1_close_pct),
        tp2_price=float(tp2_price),
        trailing_rule=trailing_rule,
        time_stop_minutes=time_stop_minutes,
        time_stop_rule=time_stop_rule,
        rr_to_resistance=float(rr_to_res),
        net_rr=float(net_rr),
        nearest_resistance_price=nearest_res,
        position_qty=float(position_qty),
        position_notional_usdt=float(position_notional),
        risk_amount_usdt=float(actual_risk_usdt),
        estimated_slippage_pct=float(est_slippage_pct),
        expiry_utc=now + timedelta(seconds=trcfg.plan_expiry_seconds),
        invalidation_text=invalidation_text,
        reasons_for=reasons_for or ["Volume-backed breakout above resistance"],
        risks_against=risks_against,
        rejection_reason="",
        depth_persistence=depth_persistence,
    )
