"""Layer 1 BTC regime context & Layer 4 multi-timeframe quantitative features.

Computes strictly from CLOSED candles (zero look-ahead bias) using vectorized
pandas/numpy and the `ta` library. No streamlit imports.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands

from candle_patterns import BULLISH_PATTERN_NAMES, candle_context
from config import CandlePatternConfig, FeatureConfig, ScanConfig, TrapConfig

PCT_SCALE = 100.0
MIN_EPS = 1e-12


def _resolve_configs(
    cfg: ScanConfig | FeatureConfig | None,
) -> tuple[FeatureConfig, TrapConfig, CandlePatternConfig]:
    if isinstance(cfg, ScanConfig):
        return cfg.features, cfg.traps, cfg.candle_patterns
    if isinstance(cfg, FeatureConfig):
        return cfg, TrapConfig(), CandlePatternConfig()
    return FeatureConfig(), TrapConfig(), CandlePatternConfig()


def _prepare_df(df: pd.DataFrame | None) -> pd.DataFrame:
    """Validate and sort closed-candle OHLCV DataFrame without mutating caller input."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if "open_time" in out.columns:
        out["open_time"] = pd.to_datetime(out["open_time"], utc=True, errors="coerce")
        out = out.dropna(subset=["open_time"]).sort_values("open_time", ascending=True)
    for col in ("open", "high", "low", "close", "volume", "taker_buy_base", "taker_buy_quote"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    if "num_trades" in out.columns:
        out["num_trades"] = pd.to_numeric(out["num_trades"], errors="coerce").fillna(0).astype("int64")
    required = [c for c in ("open", "high", "low", "close", "volume") if c in out.columns]
    if len(required) < 5:
        return pd.DataFrame()
    out = out.dropna(subset=required)
    out = out.loc[
        np.isfinite(out["open"])
        & np.isfinite(out["high"])
        & np.isfinite(out["low"])
        & np.isfinite(out["close"])
        & np.isfinite(out["volume"])
        & (out["open"] > 0.0)
        & (out["high"] > 0.0)
        & (out["low"] > 0.0)
        & (out["close"] > 0.0)
        & (out["high"] >= out["low"])
        & (out["high"] >= np.maximum(out["open"], out["close"]))
        & (out["low"] <= np.minimum(out["open"], out["close"]))
        & (out["volume"] >= 0.0)
    ]
    return out.reset_index(drop=True)


def _safe_rsi(close: pd.Series, window: int) -> pd.Series:
    if len(close) < window + 2:
        return pd.Series(np.nan, index=close.index, dtype="float64")
    return RSIIndicator(close=close, window=window, fillna=False).rsi().astype("float64")


def _safe_atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
    if len(close) < window + 2:
        return pd.Series(np.nan, index=close.index, dtype="float64")
    return AverageTrueRange(high=high, low=low, close=close, window=window, fillna=False).average_true_range().astype("float64")


def _safe_ema(close: pd.Series, window: int) -> pd.Series:
    if len(close) < window + 2:
        return pd.Series(np.nan, index=close.index, dtype="float64")
    return EMAIndicator(close=close, window=window, fillna=False).ema_indicator().astype("float64")


def _last_finite(series: pd.Series) -> float:
    if series is None or series.empty:
        return float("nan")
    val = float(series.iloc[-1])
    return val if np.isfinite(val) else float("nan")


def _robust_vol_zscore(
    volume: pd.Series,
    idx: int,
    lookback: int,
    mad_scale: float,
) -> float:
    """Compute median/MAD robust z-score for bar `idx` using strictly prior bars."""
    if idx < 5:
        return float("nan")
    start = max(0, idx - lookback)
    baseline = volume.iloc[start:idx].to_numpy(dtype=np.float64)
    baseline = baseline[np.isfinite(baseline)]
    if baseline.size < 5:
        return float("nan")

    current = float(volume.iloc[idx])
    if not np.isfinite(current):
        return float("nan")

    med = float(np.median(baseline))
    mad = float(np.median(np.abs(baseline - med)))
    robust_sigma = mad_scale * mad
    if robust_sigma <= MIN_EPS:
        std = float(np.std(baseline))
        robust_sigma = std if std > MIN_EPS else max(med * 0.1, MIN_EPS)
    return float((current - med) / robust_sigma)


def _ols_slope(values: np.ndarray) -> float:
    """Compute ordinary least-squares slope per bar over finite trailing values."""
    clean = values[np.isfinite(values)]
    n = clean.size
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=np.float64)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(clean))
    denom = float(np.sum((x - x_mean) ** 2))
    if denom <= MIN_EPS:
        return 0.0
    return float(np.sum((x - x_mean) * (clean - y_mean)) / denom)


def _compute_vwap(df: pd.DataFrame, fcfg: FeatureConfig) -> float:
    """Compute UTC session VWAP if enough session bars exist, else rolling VWAP."""
    if df.empty:
        return float("nan")

    use_df = df
    if "open_time" in df.columns and df["open_time"].notna().all():
        latest_day = df["open_time"].iloc[-1].floor("D")
        session_mask = df["open_time"].dt.floor("D") == latest_day
        if int(session_mask.sum()) >= fcfg.vwap_min_session_bars:
            use_df = df.loc[session_mask]
        else:
            use_df = df.tail(fcfg.vwap_rolling_window)
    else:
        use_df = df.tail(fcfg.vwap_rolling_window)

    tp_sub = (use_df["high"] + use_df["low"] + use_df["close"]) / 3.0
    vol_sub = use_df["volume"]
    total_vol = float(vol_sub.sum())
    if not np.isfinite(total_vol) or total_vol <= MIN_EPS:
        return float("nan")
    return float((tp_sub * vol_sub).sum() / total_vol)


def _detect_fractal_swing_highs(high: pd.Series, lookback: int) -> np.ndarray:
    """Detect confirmed fractal swing highs using `lookback` bars on each side (zero look-ahead)."""
    n = len(high)
    if n < 2 * lookback + 1:
        return np.array([], dtype=np.float64)

    arr = high.to_numpy(dtype=np.float64)
    swings: list[float] = []
    # Only bars up to n - 1 - lookback have `lookback` confirmed right-hand bars.
    for i in range(lookback, n - lookback):
        center = arr[i]
        if not np.isfinite(center):
            continue
        left = arr[i - lookback : i]
        right = arr[i + 1 : i + 1 + lookback]
        if np.all(center >= left) and np.all(center > right):
            swings.append(float(center))
    return np.asarray(swings, dtype=np.float64)


def _classify_15m_trend(df15m: pd.DataFrame, fcfg: FeatureConfig) -> tuple[str, float]:
    """Classify 15m structural trend state and EMA21 slope."""
    if len(df15m) < max(fcfg.ema_slow + 2, fcfg.min_bars_15m):
        return "UNKNOWN", float("nan")

    close = df15m["close"]
    ema9 = _safe_ema(close, fcfg.ema_fast)
    ema21 = _safe_ema(close, fcfg.ema_mid)
    ema50 = _safe_ema(close, fcfg.ema_slow)

    c_last = _last_finite(close)
    e9 = _last_finite(ema9)
    e21 = _last_finite(ema21)
    e50 = _last_finite(ema50)
    if not all(np.isfinite(v) for v in (c_last, e9, e21, e50)) or c_last <= 0.0:
        return "UNKNOWN", float("nan")

    e21_prev = float(ema21.iloc[-4]) if len(ema21) >= 4 and np.isfinite(ema21.iloc[-4]) else e21
    ema21_slope_pct = ((e21 - e21_prev) / max(e21_prev, MIN_EPS)) * PCT_SCALE
    sep_pct = abs(e21 - e50) / c_last * PCT_SCALE

    if c_last > e21 and e21 > e50 and e9 >= e21 and ema21_slope_pct >= 0.0:
        return "UPTREND", float(ema21_slope_pct)
    if c_last < e21 and e21 < e50 and e9 <= e21 and ema21_slope_pct <= 0.0:
        return "DOWNTREND", float(ema21_slope_pct)
    if sep_pct < fcfg.trend_flat_band_pct:
        return "RANGE", float(ema21_slope_pct)
    return ("UPTREND" if c_last > e50 and e9 > e21 else "RANGE"), float(ema21_slope_pct)


def compute_btc_context(
    df_btc_15m: pd.DataFrame | None,
    cfg: ScanConfig | FeatureConfig | None = None,
) -> dict[str, Any]:
    """Compute Layer 1 BTC market-gate context from closed 15m BTCUSDT candles."""
    fcfg, tcfg, _ = _resolve_configs(cfg)
    df = _prepare_df(df_btc_15m)
    min_needed = max(fcfg.atr_period + 2, fcfg.btc_1h_bars_15m + 1)
    if df.empty or len(df) < min_needed:
        return {
            "btc_available": False,
            "btc_close": float("nan"),
            "btc_ret_15m_pct": float("nan"),
            "btc_ret_1h_pct": float("nan"),
            "btc_atr_15m": float("nan"),
            "btc_atr_spike_ratio": float("nan"),
            "btc_trend": "UNKNOWN",
            "btc_dump_blocked": True,
            "btc_gate_reason": "insufficient BTC 15m candle history",
        }

    close = df["close"]
    atr_series = _safe_atr(df["high"], df["low"], close, fcfg.atr_period)
    btc_close = float(close.iloc[-1])
    prev_15m = float(close.iloc[-2])
    prev_1h = float(close.iloc[-(fcfg.btc_1h_bars_15m + 1)])

    ret_15m_pct = ((btc_close / prev_15m) - 1.0) * PCT_SCALE if prev_15m > 0.0 else float("nan")
    ret_1h_pct = ((btc_close / prev_1h) - 1.0) * PCT_SCALE if prev_1h > 0.0 else float("nan")
    btc_atr = _last_finite(atr_series)
    last_range = float(df["high"].iloc[-1] - df["low"].iloc[-1])
    atr_spike_ratio = (last_range / btc_atr) if (np.isfinite(btc_atr) and btc_atr > MIN_EPS) else float("nan")
    trend_15m, _ = _classify_15m_trend(df, fcfg)

    reasons: list[str] = []
    if np.isfinite(ret_15m_pct) and ret_15m_pct <= tcfg.btc_max_drop_15m_pct:
        reasons.append(f"BTC 15m drop {ret_15m_pct:.2f}% <= {tcfg.btc_max_drop_15m_pct:.2f}%")
    if np.isfinite(ret_1h_pct) and ret_1h_pct <= tcfg.btc_max_drop_1h_pct:
        reasons.append(f"BTC 1h drop {ret_1h_pct:.2f}% <= {tcfg.btc_max_drop_1h_pct:.2f}%")
    if (
        np.isfinite(atr_spike_ratio)
        and np.isfinite(ret_15m_pct)
        and atr_spike_ratio >= tcfg.btc_max_atr_spike_ratio
        and ret_15m_pct < 0.0
    ):
        reasons.append(f"BTC downside volatility shock ({atr_spike_ratio:.2f}x ATR)")

    return {
        "btc_available": True,
        "btc_close": btc_close,
        "btc_ret_15m_pct": float(ret_15m_pct),
        "btc_ret_1h_pct": float(ret_1h_pct),
        "btc_atr_15m": btc_atr,
        "btc_atr_spike_ratio": float(atr_spike_ratio),
        "btc_trend": trend_15m,
        "btc_dump_blocked": len(reasons) > 0,
        "btc_gate_reason": "; ".join(reasons),
    }


def _compute_early_score(features: Mapping[str, Any], fcfg: FeatureConfig) -> tuple[float, dict[str, float]]:
    """Compute weighted 0-100 early_score with explicit per-component contributions."""
    w_vol = fcfg.score_weight_volume_impulse
    w_brk = fcfg.score_weight_breakout_quality
    w_bb = fcfg.score_weight_bb_squeeze
    w_flow = fcfg.score_weight_order_flow
    w_rs = fcfg.score_weight_rel_strength
    w_tv = fcfg.score_weight_trend_vwap

    # 1. Volume impulse (robust z-score + expanded candles in last 3).
    vol_z = features.get("vol_zscore_5m", float("nan"))
    exp_cnt = float(features.get("vol_expanded_count_3", 0))
    z_norm = float(np.clip(max(0.0, vol_z) / max(fcfg.score_vol_z_target, MIN_EPS), 0.0, 1.0)) if np.isfinite(vol_z) else 0.0
    cnt_norm = float(np.clip(exp_cnt / max(float(fcfg.vol_expanded_window), 1.0), 0.0, 1.0))
    vol_unit = 0.65 * z_norm + 0.35 * cnt_norm

    # 2. Breakout quality (N-bar high break + close in top 30% + constructive move/ATR).
    is_brk = bool(features.get("is_n_candle_breakout_5m", False))
    close_pos = features.get("close_pos_in_bar_5m", float("nan"))
    move_atr = features.get("move_3_6_max_atr", float("nan"))
    brk_flag = 1.0 if is_brk else 0.2
    pos_norm = (
        float(np.clip((close_pos - 0.4) / max(1.0 - 0.4, MIN_EPS), 0.0, 1.0))
        if np.isfinite(close_pos)
        else 0.0
    )
    if np.isfinite(move_atr) and move_atr > 0.0:
        if move_atr <= fcfg.score_move_atr_ideal:
            mv_norm = float(np.clip(move_atr / max(fcfg.score_move_atr_ideal, MIN_EPS), 0.0, 1.0))
        else:
            denom = max(fcfg.score_move_atr_max - fcfg.score_move_atr_ideal, MIN_EPS)
            mv_norm = float(np.clip(1.0 - 0.7 * ((move_atr - fcfg.score_move_atr_ideal) / denom), 0.2, 1.0))
    else:
        mv_norm = 0.0
    brk_unit = 0.40 * brk_flag + 0.35 * pos_norm + 0.25 * mv_norm

    # 3. Bollinger squeeze & expansion.
    bb_prior_min = features.get("bb_prior_min_pct_rank_100", float("nan"))
    bb_expanding = bool(features.get("bb_expanding", False))
    if np.isfinite(bb_prior_min):
        squeeze_norm = float(np.clip(1.0 - (bb_prior_min / max(fcfg.score_bb_low_pct_anchor * 2.0, 1.0)), 0.0, 1.0))
    else:
        squeeze_norm = 0.0
    bb_unit = 0.60 * squeeze_norm + 0.40 * (1.0 if bb_expanding else 0.0)

    # 4. Order flow aggression (taker buy mean 3 + positive slope).
    tb_mean = features.get("taker_buy_ratio_mean_3", float("nan"))
    tb_slope = features.get("taker_buy_slope_5m", float("nan"))
    if np.isfinite(tb_mean):
        tb_norm = float(np.clip((tb_mean - 0.48) / max(fcfg.score_taker_buy_anchor - 0.48, MIN_EPS), 0.0, 1.0))
    else:
        tb_norm = 0.0
    slope_bonus = 1.0 if (np.isfinite(tb_slope) and tb_slope > 0.0) else 0.25 if (np.isfinite(tb_slope) and tb_slope == 0.0) else 0.0
    flow_unit = 0.75 * tb_norm + 0.25 * slope_bonus

    # 5. 1h relative strength vs BTC.
    rs_pct = features.get("rel_strength_1h_vs_btc_pct", float("nan"))
    if np.isfinite(rs_pct):
        rs_unit = float(np.clip((rs_pct + 0.5) / max(fcfg.score_rel_strength_target_pct + 0.5, MIN_EPS), 0.0, 1.0))
    else:
        rs_unit = 0.0

    # 6. 15m trend + VWAP distance in ATR.
    trend = features.get("trend_state_15m", "UNKNOWN")
    trend_score = 1.0 if trend == "UPTREND" else 0.55 if trend == "RANGE" else 0.1
    vwap_dist = features.get("vwap_distance_atr", float("nan"))
    if np.isfinite(vwap_dist):
        if vwap_dist <= 0.0:
            vwap_norm = 0.2
        elif vwap_dist <= fcfg.score_vwap_atr_ideal:
            vwap_norm = float(np.clip(0.4 + 0.6 * (vwap_dist / max(fcfg.score_vwap_atr_ideal, MIN_EPS)), 0.0, 1.0))
        else:
            denom = max(fcfg.score_vwap_atr_max - fcfg.score_vwap_atr_ideal, MIN_EPS)
            vwap_norm = float(np.clip(1.0 - 0.8 * ((vwap_dist - fcfg.score_vwap_atr_ideal) / denom), 0.1, 1.0))
    else:
        vwap_norm = 0.0
    tv_unit = 0.55 * trend_score + 0.45 * vwap_norm

    contributions = {
        "volume_impulse": round(PCT_SCALE * w_vol * vol_unit, 2),
        "breakout_quality": round(PCT_SCALE * w_brk * brk_unit, 2),
        "bb_squeeze_expansion": round(PCT_SCALE * w_bb * bb_unit, 2),
        "order_flow_aggression": round(PCT_SCALE * w_flow * flow_unit, 2),
        "relative_strength_btc": round(PCT_SCALE * w_rs * rs_unit, 2),
        "trend_and_vwap": round(PCT_SCALE * w_tv * tv_unit, 2),
    }
    total = float(np.clip(round(sum(contributions.values()), 2), 0.0, PCT_SCALE))
    return total, contributions


def compute_features(
    df1m: pd.DataFrame | None,
    df5m: pd.DataFrame | None,
    df15m: pd.DataFrame | None,
    btc_ctx: Mapping[str, Any] | pd.DataFrame | None,
    cfg: ScanConfig | FeatureConfig | None = None,
) -> dict[str, Any]:
    """Compute Layer 4 quantitative features across 1m/5m/15m closed candles.

    Never mutates input DataFrames and enforces strictly causal (no look-ahead)
    windows. Handles short/empty/NaN frames cleanly.
    """
    fcfg, tcfg, cp_cfg = _resolve_configs(cfg)
    d1 = _prepare_df(df1m)
    d5 = _prepare_df(df5m)
    d15 = _prepare_df(df15m)

    if isinstance(btc_ctx, pd.DataFrame):
        btc = compute_btc_context(btc_ctx, fcfg)
    elif isinstance(btc_ctx, Mapping):
        btc = dict(btc_ctx)
    else:
        btc = {
            "btc_available": False,
            "btc_ret_15m_pct": float("nan"),
            "btc_ret_1h_pct": float("nan"),
            "btc_atr_spike_ratio": float("nan"),
            "btc_dump_blocked": True,
            "btc_gate_reason": "missing BTC context",
        }

    bars_1m = len(d1)
    bars_5m = len(d5)
    bars_15m = len(d15)

    out: dict[str, Any] = {
        "bars_1m": bars_1m,
        "bars_5m": bars_5m,
        "bars_15m": bars_15m,
        "btc_available": bool(btc.get("btc_available", False)),
        "btc_ret_15m_pct": float(btc.get("btc_ret_15m_pct", float("nan"))),
        "btc_ret_1h_pct": float(btc.get("btc_ret_1h_pct", float("nan"))),
        "btc_atr_spike_ratio": float(btc.get("btc_atr_spike_ratio", float("nan"))),
        "btc_dump_blocked": bool(btc.get("btc_dump_blocked", False)),
        "btc_gate_reason": str(btc.get("btc_gate_reason", "")),
        "close_5m": float("nan"),
        "atr_5m": float("nan"),
        "atr_pct_5m": float("nan"),
        "rvol_5m": float("nan"),
        "vol_zscore_5m": float("nan"),
        "vol_zscore_1m": float("nan"),
        "volume_5m": float("nan"),
        "vol_expanded_count_3": 0,
        "move_3_atr": float("nan"),
        "move_6_atr": float("nan"),
        "move_3_6_max_atr": float("nan"),
        "single_candle_move_share": float("nan"),
        "last_candle_atr_ratio": float("nan"),
        "max_candle_atr_ratio_3": float("nan"),
        "breakout_level_5m": float("nan"),
        "breakout_pct_5m": float("nan"),
        "is_n_candle_breakout_5m": False,
        "close_pos_in_bar_5m": float("nan"),
        "close_in_top_30pct": False,
        "upper_wick_ratio_5m": float("nan"),
        "candle_body_ratio_5m": float("nan"),
        "bb_width_5m": float("nan"),
        "bb_width_pct_rank_100": float("nan"),
        "bb_prior_min_pct_rank_100": float("nan"),
        "bb_width_expansion_ratio": float("nan"),
        "bb_expanding": False,
        "taker_buy_ratio_last_5m": float("nan"),
        "taker_buy_ratio_mean_3": float("nan"),
        "taker_buy_slope_5m": float("nan"),
        "coin_ret_1h_pct": float("nan"),
        "rel_strength_1h_vs_btc_pct": float("nan"),
        "vwap_5m": float("nan"),
        "vwap_distance_atr": float("nan"),
        "vwap_distance_pct": float("nan"),
        "ema21_5m": float("nan"),
        "ema21_distance_atr": float("nan"),
        "rsi_1m": float("nan"),
        "rsi_5m": float("nan"),
        "rsi_15m": float("nan"),
        "has_recent_rsi_pullback": True,
        "overhead_resistance_price": None,
        "overhead_resistance_atr": None,
        "trend_state_15m": "UNKNOWN",
        "ema21_slope_15m_pct": float("nan"),
        "avg_trade_usdt_5m": float("nan"),
        "median_trade_usdt_5m": float("nan"),
        "avg_trade_size_ratio": float("nan"),
        "vol_to_trades_ratio": float("nan"),
        "num_trades_5m": 0,
        "is_rolling_over_5m": False,
        "lower_highs_after_spike": 0,
        "consecutive_green_5m": 0,
        "candle_patterns_enabled": bool(cp_cfg.enabled),
        "candle_context_patterns": [],
        "candle_pattern_bonus": 0.0,
        "candle_pattern_penalty": 0.0,
        "candle_failed_breakout_wick": False,
        "early_score": 0.0,
        "score_breakdown": {},
    }

    if bars_5m < 2:
        return out

    # --- 1m RSI & robust volume z-score ---
    if bars_1m >= fcfg.rsi_period + 2:
        out["rsi_1m"] = _last_finite(_safe_rsi(d1["close"], fcfg.rsi_period))
    if bars_1m >= 6:
        out["vol_zscore_1m"] = _robust_vol_zscore(
            d1["volume"], bars_1m - 1, fcfg.vol_z_lookback, fcfg.mad_scale_factor
        )

    # --- 15m RSI & trend state ---
    if bars_15m >= fcfg.rsi_period + 2:
        out["rsi_15m"] = _last_finite(_safe_rsi(d15["close"], fcfg.rsi_period))
    trend_state, ema21_slope_15m = _classify_15m_trend(d15, fcfg)
    out["trend_state_15m"] = trend_state
    out["ema21_slope_15m_pct"] = ema21_slope_15m

    # --- 5m core indicators ---
    c5 = d5["close"]
    h5 = d5["high"]
    l5 = d5["low"]
    o5 = d5["open"]
    v5 = d5["volume"]

    close_last = float(c5.iloc[-1])
    open_last = float(o5.iloc[-1])
    high_last = float(h5.iloc[-1])
    low_last = float(l5.iloc[-1])
    out["close_5m"] = close_last

    atr5_series = _safe_atr(h5, l5, c5, fcfg.atr_period)
    atr_last = _last_finite(atr5_series)
    out["atr_5m"] = atr_last
    if np.isfinite(atr_last) and close_last > 0.0:
        out["atr_pct_5m"] = float((atr_last / close_last) * PCT_SCALE)

    rsi5_series = _safe_rsi(c5, fcfg.rsi_period)
    rsi5_last = _last_finite(rsi5_series)
    out["rsi_5m"] = rsi5_last
    if rsi5_series.notna().any() and np.isfinite(rsi5_last):
        # A genuine pullback requires either:
        # 1) RSI peaked earlier (> threshold) and dipped by >= rsi_pullback_min_drop (or <= threshold), OR
        # 2) At least one prior red/pullback bar (close < open) within the recent lookback window while RSI was elevated.
        # Straight vertical ramps like [64, 69, 75, 80, 84] must evaluate to False.
        win_len = max(3, int(tcfg.rsi_pullback_lookback))
        recent_rsi_win = rsi5_series.iloc[-(win_len + 1) : -1].dropna()
        recent_bars_open = o5.iloc[-(win_len + 1) : -1]
        recent_bars_close = c5.iloc[-(win_len + 1) : -1]
        if not recent_rsi_win.empty:
            arr_r = recent_rsi_win.to_numpy(dtype=np.float64)
            had_dip = False
            running_peak = arr_r[0]
            for idx_r in range(1, arr_r.size):
                if arr_r[idx_r] > running_peak:
                    running_peak = arr_r[idx_r]
                elif (running_peak - arr_r[idx_r]) >= tcfg.rsi_pullback_min_drop:
                    had_dip = True
                    break
            had_red_bar = bool((recent_bars_close < recent_bars_open).any())
            if rsi5_last > tcfg.max_rsi_overextended:
                out["has_recent_rsi_pullback"] = bool(had_dip or had_red_bar)
            else:
                out["has_recent_rsi_pullback"] = bool(
                    had_dip or had_red_bar or (arr_r <= tcfg.rsi_pullback_threshold).any()
                )

    ema21_5m_series = _safe_ema(c5, fcfg.ema_mid)
    ema21_5m = _last_finite(ema21_5m_series)
    out["ema21_5m"] = ema21_5m
    if np.isfinite(ema21_5m) and np.isfinite(atr_last) and atr_last > MIN_EPS:
        out["ema21_distance_atr"] = float((close_last - ema21_5m) / atr_last)

    # --- Volume z-score (median/MAD), RVOL, and expanded candle count in last 3 ---
    out["volume_5m"] = float(v5.iloc[-1])
    if bars_5m >= fcfg.vol_ma_period + 1:
        prior_vol_mean = float(v5.iloc[-(fcfg.vol_ma_period + 1) : -1].mean())
        if np.isfinite(prior_vol_mean) and prior_vol_mean > MIN_EPS:
            out["rvol_5m"] = float(v5.iloc[-1] / prior_vol_mean)

    vol_z_last = _robust_vol_zscore(v5, bars_5m - 1, fcfg.vol_z_lookback, fcfg.mad_scale_factor)
    out["vol_zscore_5m"] = vol_z_last

    expanded_cnt = 0
    start_k = max(0, bars_5m - fcfg.vol_expanded_window)
    for k in range(start_k, bars_5m):
        zk = _robust_vol_zscore(v5, k, fcfg.vol_z_lookback, fcfg.mad_scale_factor)
        if np.isfinite(zk) and zk >= fcfg.vol_expanded_z_threshold:
            expanded_cnt += 1
    out["vol_expanded_count_3"] = int(expanded_cnt)

    # --- Move / ATR(14) over last 3-6 candles & single-candle spike dominance ---
    if np.isfinite(atr_last) and atr_last > MIN_EPS:
        bar_range = max(0.0, high_last - low_last)
        out["last_candle_atr_ratio"] = float(bar_range / atr_last)
        recent_ranges = (h5.iloc[-3:] - l5.iloc[-3:]).clip(lower=0.0)
        out["max_candle_atr_ratio_3"] = float(recent_ranges.max() / atr_last) if not recent_ranges.empty else float("nan")

        s_win = fcfg.move_atr_short_window
        l_win = fcfg.move_atr_long_window
        if bars_5m >= s_win + 1:
            move_3 = close_last - float(c5.iloc[-(s_win + 1)])
            out["move_3_atr"] = float(move_3 / atr_last)
        if bars_5m >= l_win + 1:
            move_6 = close_last - float(c5.iloc[-(l_win + 1)])
            out["move_6_atr"] = float(move_6 / atr_last)

        candidates_mv = [v for v in (out["move_3_atr"], out["move_6_atr"]) if np.isfinite(v)]
        if candidates_mv:
            out["move_3_6_max_atr"] = float(max(candidates_mv))

        # Single-candle spike dominance over recent l_win candles.
        if bars_5m >= l_win + 1:
            diffs = c5.diff().iloc[-l_win:].clip(lower=0.0)
            max_single_gain = float(diffs.max()) if not diffs.empty else 0.0
            net_move_pos = max(
                close_last - float(c5.iloc[-(l_win + 1)]),
                close_last - float(c5.iloc[-(s_win + 1)]) if bars_5m >= s_win + 1 else 0.0,
                0.0,
            )
            sum_pos_gains = float(diffs.sum())
            if net_move_pos > MIN_EPS and sum_pos_gains > MIN_EPS:
                share_vs_gains = max_single_gain / sum_pos_gains
                share_vs_net = min(1.0, max_single_gain / max(net_move_pos, MIN_EPS))
                out["single_candle_move_share"] = float(np.clip(max(share_vs_gains, share_vs_net), 0.0, 1.0))
            elif sum_pos_gains > MIN_EPS:
                out["single_candle_move_share"] = float(np.clip(max_single_gain / sum_pos_gains, 0.0, 1.0))
            else:
                out["single_candle_move_share"] = 0.0

    # --- Candle geometry (close in top 30%, upper wick, body ratio, consecutive green) ---
    bar_range = high_last - low_last
    if bar_range > MIN_EPS:
        close_pos = float(np.clip((close_last - low_last) / bar_range, 0.0, 1.0))
        upper_wick = float(max(0.0, high_last - max(open_last, close_last)) / bar_range)
        body_ratio = float(np.clip(abs(close_last - open_last) / bar_range, 0.0, 1.0))
    else:
        close_pos = 0.5
        upper_wick = 0.0
        body_ratio = 0.0
    out["close_pos_in_bar_5m"] = close_pos
    out["close_in_top_30pct"] = bool(close_pos >= fcfg.breakout_min_close_pos)
    out["upper_wick_ratio_5m"] = upper_wick
    out["candle_body_ratio_5m"] = body_ratio

    consec_green = 0
    for idx in range(bars_5m - 1, -1, -1):
        if float(c5.iloc[idx]) > float(o5.iloc[idx]):
            consec_green += 1
        else:
            break
    out["consecutive_green_5m"] = int(consec_green)

    # --- Breakout of N-candle high (strictly prior closed candles) ---
    n_brk = fcfg.breakout_lookback
    if bars_5m >= n_brk + 1:
        prior_high = float(h5.iloc[-(n_brk + 1) : -1].max())
        if np.isfinite(prior_high) and prior_high > 0.0:
            out["breakout_level_5m"] = prior_high
            out["breakout_pct_5m"] = float(((close_last - prior_high) / prior_high) * PCT_SCALE)
            out["is_n_candle_breakout_5m"] = bool(close_last > prior_high)

    # --- Bollinger bandwidth percentile (100 candles) & expansion ---
    if bars_5m >= fcfg.bb_period + 2:
        bb = BollingerBands(close=c5, window=fcfg.bb_period, window_dev=fcfg.bb_std, fillna=False)
        bb_h = bb.bollinger_hband()
        bb_l = bb.bollinger_lband()
        bb_m = bb.bollinger_mavg()
        bb_width = ((bb_h - bb_l) / bb_m.replace(0.0, np.nan)).astype("float64")
        cur_bb_w = _last_finite(bb_width)
        out["bb_width_5m"] = cur_bb_w

        valid_bw = bb_width.dropna()
        if len(valid_bw) >= 10:
            bw_win = valid_bw.tail(fcfg.bb_percentile_window)
            pct_ranks = bw_win.rank(pct=True) * PCT_SCALE
            out["bb_width_pct_rank_100"] = float(pct_ranks.iloc[-1])
            if len(pct_ranks) > 1:
                prior_ranks = pct_ranks.iloc[max(0, len(pct_ranks) - 1 - fcfg.compression_lookback) : -1]
                if not prior_ranks.empty:
                    out["bb_prior_min_pct_rank_100"] = float(prior_ranks.min())

        if len(valid_bw) >= fcfg.bb_expansion_lookback + 1:
            base_bw = float(valid_bw.iloc[-(fcfg.bb_expansion_lookback + 1) : -1].mean())
            if np.isfinite(cur_bb_w) and np.isfinite(base_bw) and base_bw > MIN_EPS:
                exp_ratio = float(cur_bb_w / base_bw)
                out["bb_width_expansion_ratio"] = exp_ratio
                out["bb_expanding"] = bool(exp_ratio > 1.05 and cur_bb_w > float(valid_bw.iloc[-2]))

    # --- Taker buy ratio (mean last 3, slope) ---
    if "taker_buy_base" in d5.columns:
        tb_ratio = pd.Series(
            np.where(v5 > MIN_EPS, (d5["taker_buy_base"] / v5).clip(0.0, 1.0), np.nan),
            index=d5.index,
            dtype="float64",
        )
        out["taker_buy_ratio_last_5m"] = _last_finite(tb_ratio)
        tb_recent = tb_ratio.tail(fcfg.taker_buy_mean_window).dropna()
        if not tb_recent.empty:
            out["taker_buy_ratio_mean_3"] = float(tb_recent.mean())
        tb_slope_arr = tb_ratio.tail(fcfg.taker_buy_slope_window).to_numpy(dtype=np.float64)
        out["taker_buy_slope_5m"] = _ols_slope(tb_slope_arr)

    # --- 1h relative strength vs BTC ---
    if bars_5m >= fcfg.rel_strength_1h_bars_5m + 1:
        c_1h_ago = float(c5.iloc[-(fcfg.rel_strength_1h_bars_5m + 1)])
        if c_1h_ago > 0.0:
            coin_ret_1h = ((close_last / c_1h_ago) - 1.0) * PCT_SCALE
            out["coin_ret_1h_pct"] = float(coin_ret_1h)
            btc_1h = out["btc_ret_1h_pct"]
            if np.isfinite(btc_1h):
                out["rel_strength_1h_vs_btc_pct"] = float(coin_ret_1h - btc_1h)

    # --- VWAP distance in ATR ---
    vwap_val = _compute_vwap(d5, fcfg)
    out["vwap_5m"] = vwap_val
    if np.isfinite(vwap_val) and vwap_val > 0.0:
        out["vwap_distance_pct"] = float(((close_last - vwap_val) / vwap_val) * PCT_SCALE)
        if np.isfinite(atr_last) and atr_last > MIN_EPS:
            out["vwap_distance_atr"] = float((close_last - vwap_val) / atr_last)

    # --- Nearest overhead swing resistance in ATR (fractal lookback 3) ---
    swing_prices_list: list[np.ndarray] = []
    if bars_15m >= 2 * fcfg.swing_fractal_lookback + 1:
        swing_prices_list.append(_detect_fractal_swing_highs(d15["high"], fcfg.swing_fractal_lookback))
    if bars_5m >= 2 * fcfg.swing_fractal_lookback + 1:
        swing_prices_list.append(_detect_fractal_swing_highs(h5, fcfg.swing_fractal_lookback))

    if swing_prices_list:
        all_swings = np.concatenate(swing_prices_list)
        overhead = all_swings[np.isfinite(all_swings) & (all_swings > close_last)]
        if overhead.size > 0:
            nearest = float(np.min(overhead))
            out["overhead_resistance_price"] = nearest
            if np.isfinite(atr_last) and atr_last > MIN_EPS:
                out["overhead_resistance_atr"] = float((nearest - close_last) / atr_last)

    # --- Wash-trade proxies (volume vs num_trades, avg trade size vs own median) ---
    if "num_trades" in d5.columns:
        trades = d5["num_trades"].astype("float64")
        cur_trades = int(trades.iloc[-1])
        out["num_trades_5m"] = cur_trades
        notional = c5 * v5
        avg_trade_usdt = pd.Series(
            np.where(trades > 0.0, notional / trades, np.nan),
            index=d5.index,
            dtype="float64",
        )
        out["avg_trade_usdt_5m"] = _last_finite(avg_trade_usdt)

        w_base = fcfg.wash_baseline_window
        if bars_5m >= 6:
            base_slice = slice(max(0, bars_5m - 1 - w_base), bars_5m - 1)
            prior_avg_trade = avg_trade_usdt.iloc[base_slice].dropna()
            prior_vol = v5.iloc[base_slice]
            prior_trades = trades.iloc[base_slice]
            if not prior_avg_trade.empty:
                med_trade_usdt = float(prior_avg_trade.median())
                out["median_trade_usdt_5m"] = med_trade_usdt
                if np.isfinite(out["avg_trade_usdt_5m"]) and med_trade_usdt > MIN_EPS:
                    out["avg_trade_size_ratio"] = float(out["avg_trade_usdt_5m"] / med_trade_usdt)

            med_vol = float(prior_vol.median()) if not prior_vol.empty else 0.0
            med_tr = float(prior_trades.median()) if not prior_trades.empty else 0.0
            if med_vol > MIN_EPS and med_tr > MIN_EPS:
                vol_mult = float(v5.iloc[-1]) / med_vol
                tr_mult = max(float(cur_trades) / med_tr, 0.1)
                out["vol_to_trades_ratio"] = float(vol_mult / tr_mult)

    # --- Rolling-over detection (lower highs after recent spike) ---
    roll_window = min(6, bars_5m)
    if roll_window >= tcfg.rolling_over_min_lower_highs + 2 and np.isfinite(atr_last) and atr_last > MIN_EPS:
        rec_h = h5.iloc[-roll_window:].to_numpy(dtype=np.float64)
        rec_c = c5.iloc[-roll_window:].to_numpy(dtype=np.float64)
        rec_l = l5.iloc[-roll_window:].to_numpy(dtype=np.float64)
        peak_idx = int(np.argmax(rec_h))
        bars_after_peak = (roll_window - 1) - peak_idx
        if bars_after_peak >= tcfg.rolling_over_min_lower_highs:
            pre_low = float(np.min(rec_l[: peak_idx + 1]))
            peak_high = float(rec_h[peak_idx])
            peak_impulse_atr = (peak_high - pre_low) / atr_last
            # Count consecutive descending highs AND non-reclaiming lower highs below the spike peak.
            consec_lower = 0
            below_peak_lower = 0
            for j in range(peak_idx + 1, roll_window):
                if rec_h[j] < rec_h[j - 1]:
                    consec_lower += 1
                else:
                    consec_lower = 0
                if rec_h[j] < peak_high:
                    below_peak_lower += 1
            effective_lh = max(consec_lower, below_peak_lower if float(rec_h[-1]) < float(rec_h[peak_idx + 1]) else 0)
            out["lower_highs_after_spike"] = int(effective_lh)
            if (
                peak_impulse_atr >= tcfg.rolling_over_min_peak_atr
                and effective_lh >= tcfg.rolling_over_min_lower_highs
                and float(rec_h[-1]) < peak_high
                and float(rec_c[-1]) < float(rec_c[peak_idx])
            ):
                out["is_rolling_over_5m"] = True

    # --- Weighted 0-100 early_score with per-component contributions ---
    early_score, breakdown = _compute_early_score(out, fcfg)

    # --- Optional candle-context bonus points and trap penalty (OFF by default) ---
    if cp_cfg.enabled:
        ctx_df = candle_context(
            d5,
            cp_cfg,
            breakout_level=out.get("breakout_level_5m"),
        )
        if not ctx_df.empty:
            last_row = ctx_df.iloc[-1]
            active_patterns: list[str] = []
            bonus_map = {
                "bullish_engulfing": float(cp_cfg.bonus_bullish_engulfing),
                "pin_bar_rejection": float(cp_cfg.bonus_pin_bar_rejection),
                "inside_bar_breakout": float(cp_cfg.bonus_inside_bar_breakout),
                "strong_close_breakout": float(cp_cfg.bonus_strong_close_breakout),
            }
            raw_bonus = 0.0
            for pname in BULLISH_PATTERN_NAMES:
                if bool(last_row.get(pname, False)):
                    active_patterns.append(pname)
                    raw_bonus += bonus_map.get(pname, 0.0)
            bonus_pts = min(float(cp_cfg.max_total_bonus_points), raw_bonus)

            failed_trap = bool(last_row.get("failed_breakout_wick", False))
            penalty_pts = float(cp_cfg.trap_penalty_failed_breakout_wick) if failed_trap else 0.0
            if failed_trap:
                active_patterns.append("failed_breakout_wick")

            out["candle_context_patterns"] = active_patterns
            out["candle_pattern_bonus"] = round(bonus_pts, 2)
            out["candle_pattern_penalty"] = round(penalty_pts, 2)
            out["candle_failed_breakout_wick"] = failed_trap

            net_delta = round(bonus_pts - penalty_pts, 2)
            if abs(net_delta) > 0.0:
                breakdown["candle_context_net"] = net_delta
                early_score = float(np.clip(round(early_score + net_delta, 2), 0.0, PCT_SCALE))

    out["early_score"] = early_score
    out["score_breakdown"] = breakdown
    return out
