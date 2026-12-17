"""Layer 1 & Layer 5 hard-reject trap filters and soft risk penalties.

Each individual hard filter returns `(passed: bool, reason: str)`.
`run_all_filters()` evaluates all hard filters and collects non-fatal soft
penalties separately. No streamlit imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from config import FeatureConfig, ScanConfig, TrapConfig


@dataclass(frozen=True)
class SoftPenalty:
    """Non-fatal risk factor that reduces signal quality without hard-rejecting."""

    name: str
    points: float
    reason: str


def _resolve_configs(
    cfg: ScanConfig | TrapConfig | None,
) -> tuple[TrapConfig, FeatureConfig]:
    if isinstance(cfg, ScanConfig):
        return cfg.traps, cfg.features
    if isinstance(cfg, TrapConfig):
        return cfg, FeatureConfig()
    return TrapConfig(), FeatureConfig()


def _finite_float(mapping: Mapping[str, Any], key: str) -> float | None:
    val = mapping.get(key)
    if val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if np.isfinite(num) else None


def insufficient_history(
    features: Mapping[str, Any],
    cfg: ScanConfig | TrapConfig | None = None,
) -> tuple[bool, str]:
    """Reject symbols lacking sufficient closed candle history or core indicators."""
    _, fcfg = _resolve_configs(cfg)
    bars_1m = int(features.get("bars_1m", 0) or 0)
    bars_5m = int(features.get("bars_5m", 0) or 0)
    bars_15m = int(features.get("bars_15m", 0) or 0)

    missing: list[str] = []
    if fcfg.require_1m_history and bars_1m < fcfg.min_bars_1m:
        missing.append(f"1m={bars_1m}<{fcfg.min_bars_1m}")
    if bars_5m < fcfg.min_bars_5m:
        missing.append(f"5m={bars_5m}<{fcfg.min_bars_5m}")
    if bars_15m < fcfg.min_bars_15m:
        missing.append(f"15m={bars_15m}<{fcfg.min_bars_15m}")

    if missing:
        return False, f"insufficient_history: bar counts too low ({', '.join(missing)})"

    close_5m = _finite_float(features, "close_5m")
    atr_5m = _finite_float(features, "atr_5m")
    rsi_5m = _finite_float(features, "rsi_5m")
    if close_5m is None or close_5m <= 0.0 or atr_5m is None or atr_5m <= 0.0 or rsi_5m is None:
        return False, "insufficient_history: core 5m indicators (close/ATR/RSI) are NaN or invalid"

    return True, ""


def btc_dump_gate(
    features: Mapping[str, Any],
    cfg: ScanConfig | TrapConfig | None = None,
) -> tuple[bool, str]:
    """Layer 1 market gate: block long breakouts when BTC is dumping or context missing."""
    tcfg, _ = _resolve_configs(cfg)
    if not bool(features.get("btc_available", False)):
        return False, "btc_dump_gate: BTC market context unavailable"

    if bool(features.get("btc_dump_blocked", False)):
        detail = str(features.get("btc_gate_reason", "")).strip() or "BTC dump gate triggered"
        return False, f"btc_dump_gate: {detail}"

    ret_15m = _finite_float(features, "btc_ret_15m_pct")
    ret_1h = _finite_float(features, "btc_ret_1h_pct")
    atr_spike = _finite_float(features, "btc_atr_spike_ratio")

    if ret_15m is not None and ret_15m <= tcfg.btc_max_drop_15m_pct:
        return False, f"btc_dump_gate: BTC 15m return {ret_15m:.2f}% <= {tcfg.btc_max_drop_15m_pct:.2f}%"
    if ret_1h is not None and ret_1h <= tcfg.btc_max_drop_1h_pct:
        return False, f"btc_dump_gate: BTC 1h return {ret_1h:.2f}% <= {tcfg.btc_max_drop_1h_pct:.2f}%"
    if (
        atr_spike is not None
        and ret_15m is not None
        and atr_spike >= tcfg.btc_max_atr_spike_ratio
        and ret_15m < 0.0
    ):
        return False, f"btc_dump_gate: BTC downside shock ({atr_spike:.2f}x ATR)"

    return True, ""


def single_candle_spike(
    features: Mapping[str, Any],
    cfg: ScanConfig | TrapConfig | None = None,
) -> tuple[bool, str]:
    """Reject vertical single-candle pumps (>70% of recent move from one candle)."""
    tcfg, _ = _resolve_configs(cfg)
    move_atr = _finite_float(features, "move_3_6_max_atr")
    share = _finite_float(features, "single_candle_move_share")
    last_atr = _finite_float(features, "last_candle_atr_ratio")
    max_3_atr = _finite_float(features, "max_candle_atr_ratio_3")

    peak_bar_atr = max(
        [v for v in (last_atr, max_3_atr) if v is not None],
        default=None,
    )
    if peak_bar_atr is not None and peak_bar_atr > tcfg.max_single_candle_atr_multiple:
        return (
            False,
            f"single_candle_spike: candle range {peak_bar_atr:.2f}x ATR > {tcfg.max_single_candle_atr_multiple:.2f}x",
        )

    if (
        move_atr is not None
        and move_atr >= tcfg.min_move_atr_for_spike_check
        and share is not None
        and share > tcfg.max_single_candle_move_share
        and peak_bar_atr is not None
        and peak_bar_atr >= tcfg.spike_min_candle_atr
    ):
        return (
            False,
            f"single_candle_spike: {share * 100.0:.1f}% of recent move came from one candle (>{tcfg.max_single_candle_move_share * 100.0:.0f}%)",
        )

    return True, ""


def long_upper_wick(
    features: Mapping[str, Any],
    cfg: ScanConfig | TrapConfig | None = None,
) -> tuple[bool, str]:
    """Reject bars with upper rejection wicks > 50% or weak close position in bar range."""
    tcfg, _ = _resolve_configs(cfg)
    wick_ratio = _finite_float(features, "upper_wick_ratio_5m")
    if wick_ratio is None:
        return False, "long_upper_wick: upper wick ratio unavailable"
    if wick_ratio > tcfg.max_upper_wick_ratio:
        return (
            False,
            f"long_upper_wick: upper wick {wick_ratio * 100.0:.1f}% > {tcfg.max_upper_wick_ratio * 100.0:.0f}%",
        )
    close_pos = _finite_float(features, "close_pos_in_bar_5m")
    if close_pos is not None and close_pos < tcfg.min_close_position_in_bar:
        return (
            False,
            f"long_upper_wick: weak close in bottom {(1.0 - close_pos) * 100.0:.0f}% of bar "
            f"(pos={close_pos:.2f} < {tcfg.min_close_position_in_bar:.2f})",
        )
    return True, ""


def churn(
    features: Mapping[str, Any],
    cfg: ScanConfig | TrapConfig | None = None,
) -> tuple[bool, str]:
    """Reject high-volume absorption/churn where price makes minimal net progress or distributes."""
    tcfg, fcfg = _resolve_configs(cfg)
    vol_z = _finite_float(features, "vol_zscore_5m")
    rvol = _finite_float(features, "rvol_5m")
    body_ratio = _finite_float(features, "candle_body_ratio_5m")
    move_3_atr = _finite_float(features, "move_3_atr")
    last_atr = _finite_float(features, "last_candle_atr_ratio")
    close_pos = _finite_float(features, "close_pos_in_bar_5m")

    high_volume = (
        (vol_z is not None and vol_z >= tcfg.churn_min_vol_zscore)
        or (rvol is not None and rvol >= tcfg.min_rvol_5m)
    )
    if not high_volume:
        return True, ""

    small_body = body_ratio is not None and body_ratio <= tcfg.churn_max_body_ratio
    small_progress = move_3_atr is not None and abs(move_3_atr) <= tcfg.churn_max_move_atr
    if small_body and small_progress:
        return (
            False,
            f"churn: elevated volume (z={vol_z or 0.0:.2f}) without progress "
            f"(body={body_ratio * 100.0:.1f}%, move3={move_3_atr:.2f} ATR)",
        )
    if (
        small_body
        and last_atr is not None
        and last_atr >= tcfg.churn_wide_bar_min_atr
        and close_pos is not None
        and close_pos < fcfg.breakout_min_close_pos
    ):
        return (
            False,
            f"churn: high-volume distribution spinning bar (range={last_atr:.2f} ATR, body={body_ratio * 100.0:.1f}%)",
        )
    return True, ""


def low_taker_buy(
    features: Mapping[str, Any],
    cfg: ScanConfig | TrapConfig | None = None,
) -> tuple[bool, str]:
    """Reject moves lacking aggressive buyer participation (taker buy ratio)."""
    tcfg, _ = _resolve_configs(cfg)
    tb_mean = _finite_float(features, "taker_buy_ratio_mean_3")
    tb_last = _finite_float(features, "taker_buy_ratio_last_5m")

    if tb_mean is None or tb_last is None:
        return False, "low_taker_buy: taker buy ratio unavailable"
    if tb_mean < tcfg.min_taker_buy_ratio:
        return (
            False,
            f"low_taker_buy: 3-bar mean taker buy {tb_mean:.3f} < {tcfg.min_taker_buy_ratio:.2f}",
        )
    if tb_last < tcfg.min_taker_buy_last_5m:
        return (
            False,
            f"low_taker_buy: latest candle taker buy {tb_last:.3f} < {tcfg.min_taker_buy_last_5m:.2f}",
        )
    return True, ""


def wash_trading(
    features: Mapping[str, Any],
    cfg: ScanConfig | TrapConfig | None = None,
) -> tuple[bool, str]:
    """Reject suspicious volume spikes driven by oversized or sparse wash prints."""
    tcfg, _ = _resolve_configs(cfg)
    vol_z = _finite_float(features, "vol_zscore_5m")
    vol_5m = _finite_float(features, "volume_5m")
    avg_size_ratio = _finite_float(features, "avg_trade_size_ratio")
    vol_to_trades = _finite_float(features, "vol_to_trades_ratio")
    num_trades = int(features.get("num_trades_5m", 0) or 0)

    if vol_5m is not None and vol_5m > 0.0 and num_trades <= 0:
        return False, "wash_trading: positive volume bar reported zero trade prints"

    if vol_to_trades is not None and vol_to_trades >= tcfg.wash_max_vol_to_trades_ratio:
        return (
            False,
            f"wash_trading: volume/trades surge ratio {vol_to_trades:.2f}x >= {tcfg.wash_max_vol_to_trades_ratio:.2f}x",
        )

    if (
        avg_size_ratio is not None
        and avg_size_ratio >= tcfg.wash_max_avg_trade_size_ratio
        and (vol_z is None or vol_z >= tcfg.churn_min_vol_zscore)
    ):
        return (
            False,
            f"wash_trading: avg trade size {avg_size_ratio:.2f}x own median >= {tcfg.wash_max_avg_trade_size_ratio:.2f}x",
        )

    if vol_z is not None and vol_z >= tcfg.churn_min_vol_zscore and num_trades < tcfg.wash_min_trades_on_spike:
        return (
            False,
            f"wash_trading: high volume z={vol_z:.2f} with only {num_trades} trades (<{tcfg.wash_min_trades_on_spike})",
        )

    return True, ""


def overextended(
    features: Mapping[str, Any],
    cfg: ScanConfig | TrapConfig | None = None,
) -> tuple[bool, str]:
    """Reject overextended setups (RSI > 80 with no pullback, or excessive VWAP/EMA21 ATR stretch)."""
    tcfg, _ = _resolve_configs(cfg)
    rsi_1m = _finite_float(features, "rsi_1m")
    rsi_5m = _finite_float(features, "rsi_5m")
    rsi_15m = _finite_float(features, "rsi_15m")
    has_pullback = bool(features.get("has_recent_rsi_pullback", True))
    vwap_dist = _finite_float(features, "vwap_distance_atr")
    ema21_dist = _finite_float(features, "ema21_distance_atr")

    if rsi_5m is not None and rsi_5m > tcfg.max_rsi_overextended and not has_pullback:
        return (
            False,
            f"overextended: 5m RSI {rsi_5m:.1f} > {tcfg.max_rsi_overextended:.0f} with no recent pullback",
        )
    if rsi_1m is not None and rsi_1m > tcfg.max_rsi_1m and rsi_5m is not None and rsi_5m > tcfg.max_rsi_5m:
        return (
            False,
            f"overextended: 1m RSI {rsi_1m:.1f} & 5m RSI {rsi_5m:.1f} both overbought",
        )
    if rsi_15m is not None and rsi_15m > tcfg.max_rsi_15m:
        return (
            False,
            f"overextended: 15m RSI {rsi_15m:.1f} > {tcfg.max_rsi_15m:.0f}",
        )
    if vwap_dist is not None and vwap_dist > tcfg.max_vwap_distance_atr:
        return (
            False,
            f"overextended: VWAP distance {vwap_dist:.2f} ATR > {tcfg.max_vwap_distance_atr:.2f} ATR",
        )
    if ema21_dist is not None and ema21_dist > tcfg.max_extension_above_ema21_atr:
        return (
            False,
            f"overextended: EMA21 extension {ema21_dist:.2f} ATR > {tcfg.max_extension_above_ema21_atr:.2f} ATR",
        )
    consec_green = int(features.get("consecutive_green_5m", 0) or 0)
    if consec_green > tcfg.max_consecutive_green_candles:
        return (
            False,
            f"overextended: {consec_green} consecutive green 5m bars without pause (>{tcfg.max_consecutive_green_candles})",
        )

    return True, ""


def late_pump(
    features: Mapping[str, Any],
    cfg: ScanConfig | TrapConfig | None = None,
) -> tuple[bool, str]:
    """Reject coins already up > 20% over the past 24 hours (late chase)."""
    tcfg, _ = _resolve_configs(cfg)
    pct_24h = _finite_float(features, "price_change_24h_pct")
    if pct_24h is None:
        pct_24h = _finite_float(features, "price_change_pct")

    if pct_24h is not None and pct_24h > tcfg.max_24h_pump_pct:
        return (
            False,
            f"late_pump: 24h change +{pct_24h:.1f}% > +{tcfg.max_24h_pump_pct:.0f}%",
        )

    ret_1h = _finite_float(features, "coin_ret_1h_pct")
    if pct_24h is None and ret_1h is not None and ret_1h > tcfg.max_24h_pump_pct:
        return (
            False,
            f"late_pump: 1h surge +{ret_1h:.1f}% already exceeds +{tcfg.max_24h_pump_pct:.0f}%",
        )

    return True, ""


def rolling_over(
    features: Mapping[str, Any],
    cfg: ScanConfig | TrapConfig | None = None,
) -> tuple[bool, str]:
    """Reject setups printing consecutive lower highs after a recent spike."""
    tcfg, _ = _resolve_configs(cfg)
    if bool(features.get("is_rolling_over_5m", False)):
        lh_count = int(features.get("lower_highs_after_spike", tcfg.rolling_over_min_lower_highs) or 0)
        return (
            False,
            f"rolling_over: {lh_count} consecutive lower highs after spike peak",
        )
    return True, ""


def resistance_overhead(
    features: Mapping[str, Any],
    cfg: ScanConfig | TrapConfig | None = None,
) -> tuple[bool, str]:
    """Reject breakouts directly underneath confirmed fractal swing resistance (<1.5 ATR)."""
    tcfg, _ = _resolve_configs(cfg)
    res_atr = _finite_float(features, "overhead_resistance_atr")
    if res_atr is not None and res_atr < tcfg.min_resistance_clearance_atr:
        res_px = _finite_float(features, "overhead_resistance_price")
        px_note = f" at {res_px:.6g}" if res_px is not None else ""
        return (
            False,
            f"resistance_overhead: swing resistance{px_note} is only {res_atr:.2f} ATR above (<{tcfg.min_resistance_clearance_atr:.2f} ATR)",
        )
    return True, ""


def _evaluate_soft_penalties(
    features: Mapping[str, Any],
    tcfg: TrapConfig,
) -> list[SoftPenalty]:
    """Collect non-fatal risk penalties for signal scoring and risks-AGAINST reporting."""
    penalties: list[SoftPenalty] = []

    trend_15m = str(features.get("trend_state_15m", "UNKNOWN"))
    if trend_15m == "DOWNTREND":
        penalties.append(
            SoftPenalty(
                name="counter_trend_15m",
                points=tcfg.soft_penalty_15m_downtrend,
                reason="15m timeframe is in a downtrend (counter-trend breakout risk)",
            )
        )
    elif trend_15m == "RANGE":
        penalties.append(
            SoftPenalty(
                name="range_15m",
                points=tcfg.soft_penalty_15m_range,
                reason="15m timeframe is range-bound (trend not yet aligned)",
            )
        )

    rsi_5m = _finite_float(features, "rsi_5m")
    if rsi_5m is not None and tcfg.soft_rsi_warm_5m <= rsi_5m <= tcfg.max_rsi_overextended:
        penalties.append(
            SoftPenalty(
                name="warm_rsi_5m",
                points=tcfg.soft_penalty_rsi_warm,
                reason=f"5m RSI is elevated at {rsi_5m:.1f}",
            )
        )

    res_atr = _finite_float(features, "overhead_resistance_atr")
    if res_atr is not None and tcfg.min_resistance_clearance_atr <= res_atr < tcfg.soft_near_resistance_atr:
        penalties.append(
            SoftPenalty(
                name="nearby_resistance",
                points=tcfg.soft_penalty_near_resistance,
                reason=f"Overhead swing resistance is relatively close ({res_atr:.2f} ATR)",
            )
        )

    pct_24h = _finite_float(features, "price_change_24h_pct")
    if pct_24h is None:
        pct_24h = _finite_float(features, "price_change_pct")
    if pct_24h is not None and tcfg.soft_late_24h_pct <= pct_24h <= tcfg.max_24h_pump_pct:
        penalties.append(
            SoftPenalty(
                name="extended_24h_gain",
                points=tcfg.soft_penalty_late_24h,
                reason=f"24h price already up +{pct_24h:.1f}%",
            )
        )

    tb_slope = _finite_float(features, "taker_buy_slope_5m")
    if tb_slope is not None and tb_slope < 0.0:
        penalties.append(
            SoftPenalty(
                name="cooling_taker_buy_slope",
                points=tcfg.soft_penalty_neg_taker_slope,
                reason="Taker buy aggression slope is slightly cooling",
            )
        )

    spread_pct = _finite_float(features, "spread_pct")
    if spread_pct is not None and tcfg.soft_spread_warn_pct < spread_pct <= tcfg.max_spread_pct:
        penalties.append(
            SoftPenalty(
                name="elevated_spread",
                points=tcfg.soft_penalty_spread_warn,
                reason=f"Bid-ask spread is somewhat wide ({spread_pct:.3f}%)",
            )
        )

    return penalties


def run_all_filters(
    features: Mapping[str, Any],
    cfg: ScanConfig | TrapConfig | None = None,
    *,
    ticker_info: Mapping[str, Any] | None = None,
    depth_info: Mapping[str, Any] | None = None,
) -> tuple[bool, list[str], list[SoftPenalty]]:
    """Run all Layer 1 & Layer 5 hard trap filters and compute soft penalties separately.

    Returns:
        (passed, reject_reasons, soft_penalties)
    """
    tcfg, _ = _resolve_configs(cfg)
    merged: dict[str, Any] = dict(features)
    if ticker_info:
        for k, v in ticker_info.items():
            if k not in merged or merged[k] is None:
                merged[k] = v

    hard_checks = (
        insufficient_history,
        btc_dump_gate,
        single_candle_spike,
        long_upper_wick,
        churn,
        low_taker_buy,
        wash_trading,
        overextended,
        late_pump,
        rolling_over,
        resistance_overhead,
    )

    reject_reasons: list[str] = []
    for check_fn in hard_checks:
        ok, reason = check_fn(merged, cfg)
        if not ok and reason:
            reject_reasons.append(reason)

    # Optional live spread & order book liquidity checks when ticker/depth are supplied.
    spread_pct = _finite_float(merged, "spread_pct")
    if spread_pct is not None and spread_pct > tcfg.max_spread_pct:
        reject_reasons.append(
            f"wide_spread: spread {spread_pct:.3f}% > {tcfg.max_spread_pct:.3f}%"
        )

    if depth_info:
        bids = depth_info.get("bids")
        asks = depth_info.get("asks")
        if isinstance(bids, pd.DataFrame) and isinstance(asks, pd.DataFrame):
            if not bids.empty and "notional" not in bids.columns and {"price", "qty"}.issubset(bids.columns):
                bids = bids.assign(notional=pd.to_numeric(bids["price"], errors="coerce") * pd.to_numeric(bids["qty"], errors="coerce"))
            if not asks.empty and "notional" not in asks.columns and {"price", "qty"}.issubset(asks.columns):
                asks = asks.assign(notional=pd.to_numeric(asks["price"], errors="coerce") * pd.to_numeric(asks["qty"], errors="coerce"))

            if spread_pct is None and not bids.empty and not asks.empty and "price" in bids.columns and "price" in asks.columns:
                best_bid = float(pd.to_numeric(bids["price"], errors="coerce").max())
                best_ask = float(pd.to_numeric(asks["price"], errors="coerce").min())
                mid = 0.5 * (best_bid + best_ask)
                if np.isfinite(mid) and mid > 0.0 and best_ask >= best_bid:
                    live_spread = ((best_ask - best_bid) / mid) * 100.0
                    merged["spread_pct"] = live_spread
                    if live_spread > tcfg.max_spread_pct:
                        reject_reasons.append(
                            f"wide_spread: live orderbook spread {live_spread:.3f}% > {tcfg.max_spread_pct:.3f}%"
                        )

            bid_notional = float(bids["notional"].head(tcfg.depth_limit).sum()) if not bids.empty and "notional" in bids.columns else 0.0
            ask_notional = float(asks["notional"].head(tcfg.depth_limit).sum()) if not asks.empty and "notional" in asks.columns else 0.0
            total_depth = bid_notional + ask_notional
            if total_depth < tcfg.min_top_depth_usdt:
                reject_reasons.append(
                    f"thin_orderbook: top {tcfg.depth_limit} depth ${total_depth:,.0f} < ${tcfg.min_top_depth_usdt:,.0f}"
                )
            elif total_depth > 0.0:
                imbalance = (bid_notional - ask_notional) / total_depth
                if imbalance < tcfg.min_orderbook_imbalance:
                    reject_reasons.append(
                        f"ask_wall: orderbook imbalance {imbalance:.2f} < {tcfg.min_orderbook_imbalance:.2f}"
                    )

    soft_penalties = _evaluate_soft_penalties(merged, tcfg)
    return len(reject_reasons) == 0, reject_reasons, soft_penalties
