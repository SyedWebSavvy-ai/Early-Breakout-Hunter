"""Vectorized, closed-candle-only candle-context detectors and candle stop helper.

All detectors are strictly causal (no shift(-k), no in-progress candles) and
standalone patterns NEVER generate a trade signal on their own: `candle_context`
counts a pattern only when it occurs at a breakout-retest zone or confirmed
causal swing support, with sufficient relative volume and taker buy aggression.
No streamlit imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from ta.volatility import AverageTrueRange

from config import CandlePatternConfig, ScanConfig

MIN_EPS = 1e-12
PCT_SCALE = 100.0

BULLISH_PATTERN_NAMES: tuple[str, ...] = (
    "bullish_engulfing",
    "pin_bar_rejection",
    "inside_bar_breakout",
    "strong_close_breakout",
)
TRAP_PATTERN_NAMES: tuple[str, ...] = ("failed_breakout_wick",)
ALL_PATTERN_NAMES: tuple[str, ...] = BULLISH_PATTERN_NAMES + TRAP_PATTERN_NAMES


def _resolve_cp_config(cfg: ScanConfig | CandlePatternConfig | None) -> CandlePatternConfig:
    if isinstance(cfg, ScanConfig):
        return cfg.candle_patterns
    if isinstance(cfg, CandlePatternConfig):
        return cfg
    return CandlePatternConfig()


def _ensure_utc_ts(ts: datetime | pd.Timestamp | str) -> pd.Timestamp:
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        return parsed.tz_localize(timezone.utc)
    return parsed.tz_convert(timezone.utc)


def drop_in_progress_candles(
    df: pd.DataFrame | None,
    *,
    now_utc: datetime | pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Return a clean copy containing strictly valid, closed candles sorted chronologically.

    Excludes:
    - Any row with `is_closed == False` (when `is_closed` column exists).
    - Any row with `close_time > now_utc` (when `now_utc` is supplied), preventing
      in-progress or future candle leakage.
    - Any row with NaN/Inf or invalid OHLCV invariants.
    Preserves `_orig_pos` so vectorized results align cleanly back to caller index.
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()

    required = {"open", "high", "low", "close", "volume"}
    if not required.issubset(df.columns):
        return pd.DataFrame()

    out = df.copy()
    out["_orig_pos"] = np.arange(len(out), dtype=np.int64)

    if "is_closed" in out.columns:
        is_closed = out["is_closed"].astype("bool")
        out = out.loc[is_closed]
        if out.empty:
            return pd.DataFrame()

    if "open_time" in out.columns:
        out["open_time"] = pd.to_datetime(out["open_time"], utc=True, errors="coerce")
        out = out.dropna(subset=["open_time"])
    if "close_time" in out.columns:
        out["close_time"] = pd.to_datetime(out["close_time"], utc=True, errors="coerce")

    if now_utc is not None:
        cutoff = _ensure_utc_ts(now_utc)
        if "close_time" in out.columns:
            out = out.loc[out["close_time"].notna() & (out["close_time"] <= cutoff)]
        elif "open_time" in out.columns:
            out = out.loc[out["open_time"] <= cutoff]
        if out.empty:
            return pd.DataFrame()

    for col in ("open", "high", "low", "close", "volume", "taker_buy_base"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")

    valid = (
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
    )
    out = out.loc[valid]
    if out.empty:
        return pd.DataFrame()

    if "open_time" in out.columns:
        out = out.sort_values("open_time", ascending=True)
    return out


def _map_to_input_index(
    input_df: pd.DataFrame | None,
    closed_df: pd.DataFrame,
    mask: pd.Series,
) -> pd.Series:
    """Map closed-candle boolean series back to caller `input_df.index` safely."""
    if input_df is None or not isinstance(input_df, pd.DataFrame) or input_df.empty:
        return pd.Series(dtype="bool")
    arr = np.zeros(len(input_df), dtype=bool)
    if not closed_df.empty and not mask.empty:
        pos = closed_df["_orig_pos"].to_numpy(dtype=np.int64)
        arr[pos] = mask.fillna(False).to_numpy(dtype=bool)
    return pd.Series(arr, index=input_df.index, dtype="bool")


def _candle_geometry(closed_df: pd.DataFrame) -> dict[str, pd.Series]:
    o = closed_df["open"]
    h = closed_df["high"]
    l = closed_df["low"]
    c = closed_df["close"]
    rng = (h - l).where((h - l) > MIN_EPS, np.nan)
    body = (c - o).abs()
    upper_wick = (h - np.maximum(o, c)).clip(lower=0.0)
    lower_wick = (np.minimum(o, c) - l).clip(lower=0.0)
    close_pos = ((c - l) / rng).clip(0.0, 1.0)
    body_ratio = (body / rng).clip(0.0, 1.0)
    upper_wick_ratio = (upper_wick / rng).clip(0.0, 1.0)
    lower_wick_ratio = (lower_wick / rng).clip(0.0, 1.0)
    return {
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "rng": rng,
        "body": body,
        "close_pos": close_pos,
        "body_ratio": body_ratio,
        "upper_wick_ratio": upper_wick_ratio,
        "lower_wick_ratio": lower_wick_ratio,
    }


def _compute_engulfing_closed(closed_df: pd.DataFrame, cp: CandlePatternConfig) -> pd.Series:
    if len(closed_df) < 2:
        return pd.Series(False, index=closed_df.index, dtype="bool")
    g = _candle_geometry(closed_df)
    o, c, body, body_ratio = g["open"], g["close"], g["body"], g["body_ratio"]
    prev_o = o.shift(1)
    prev_c = c.shift(1)
    prev_body = (prev_c - prev_o).abs()

    is_bull = c > o
    prev_bear = prev_c < prev_o
    engulfs = (o <= prev_c * (1.0 + 1e-9)) & (c >= prev_o * (1.0 - 1e-9))
    body_ok = body_ratio >= cp.engulf_min_body_ratio
    exp_ok = (prev_body > MIN_EPS) & (body >= prev_body * cp.engulf_min_body_expansion)
    return (is_bull & prev_bear & engulfs & body_ok & exp_ok).fillna(False).astype("bool")


def _compute_pin_bar_closed(closed_df: pd.DataFrame, cp: CandlePatternConfig) -> pd.Series:
    if closed_df.empty:
        return pd.Series(False, index=closed_df.index, dtype="bool")
    g = _candle_geometry(closed_df)
    res = (
        g["rng"].notna()
        & (g["lower_wick_ratio"] >= cp.pin_min_lower_wick_ratio)
        & (g["close_pos"] >= cp.pin_min_close_pos)
        & (g["upper_wick_ratio"] <= cp.pin_max_upper_wick_ratio)
    )
    return res.fillna(False).astype("bool")


def _compute_inside_bar_breakout_closed(closed_df: pd.DataFrame, cp: CandlePatternConfig) -> pd.Series:
    if len(closed_df) < 3:
        return pd.Series(False, index=closed_df.index, dtype="bool")
    g = _candle_geometry(closed_df)
    h, l, c, o, close_pos = g["high"], g["low"], g["close"], g["open"], g["close_pos"]
    mother_h = h.shift(2)
    mother_l = l.shift(2)
    inside_h = h.shift(1)
    inside_l = l.shift(1)

    valid_mother = (mother_h - mother_l) > MIN_EPS
    is_inside_prev = (inside_h <= mother_h) & (inside_l >= mother_l)
    breaks_mother = (c > o) & (c > mother_h) & (close_pos >= cp.inside_min_close_pos)
    return (valid_mother & is_inside_prev & breaks_mother).fillna(False).astype("bool")


def _compute_strong_close_breakout_closed(closed_df: pd.DataFrame, cp: CandlePatternConfig) -> pd.Series:
    n = int(cp.strong_breakout_lookback)
    if len(closed_df) < n + 1:
        return pd.Series(False, index=closed_df.index, dtype="bool")
    g = _candle_geometry(closed_df)
    h, c, o = g["high"], g["close"], g["open"]
    prior_high = h.rolling(n, min_periods=n).max().shift(1)
    res = (
        prior_high.notna()
        & (c > o)
        & (c > prior_high)
        & (g["body_ratio"] >= cp.strong_min_body_ratio)
        & (g["close_pos"] >= cp.strong_min_close_pos)
    )
    return res.fillna(False).astype("bool")


def _compute_failed_breakout_wick_closed(closed_df: pd.DataFrame, cp: CandlePatternConfig) -> pd.Series:
    n = int(cp.failed_breakout_lookback)
    if len(closed_df) < n + 1:
        return pd.Series(False, index=closed_df.index, dtype="bool")
    g = _candle_geometry(closed_df)
    h, c = g["high"], g["close"]
    prior_high = h.rolling(n, min_periods=n).max().shift(1)
    # Breakout probe above prior N-bar high followed by upper-wick rejection back below level or weak close.
    probed = prior_high.notna() & (h > prior_high)
    rejected = (c <= prior_high) | (g["close_pos"] <= cp.failed_max_close_pos)
    wick_ok = g["upper_wick_ratio"] >= cp.failed_min_upper_wick_ratio
    return (g["rng"].notna() & probed & rejected & wick_ok).fillna(False).astype("bool")


def bullish_engulfing(
    df: pd.DataFrame | None,
    cfg: ScanConfig | CandlePatternConfig | None = None,
    *,
    now_utc: datetime | pd.Timestamp | str | None = None,
) -> pd.Series:
    """Vectorized closed-candle bullish engulfing detector."""
    cp = _resolve_cp_config(cfg)
    closed = drop_in_progress_candles(df, now_utc=now_utc)
    if closed.empty:
        return _map_to_input_index(df, closed, pd.Series(dtype="bool"))
    return _map_to_input_index(df, closed, _compute_engulfing_closed(closed, cp))


def pin_bar_rejection(
    df: pd.DataFrame | None,
    cfg: ScanConfig | CandlePatternConfig | None = None,
    *,
    now_utc: datetime | pd.Timestamp | str | None = None,
) -> pd.Series:
    """Vectorized closed-candle pin bar rejection detector (long lower wick, close in top 30%)."""
    cp = _resolve_cp_config(cfg)
    closed = drop_in_progress_candles(df, now_utc=now_utc)
    if closed.empty:
        return _map_to_input_index(df, closed, pd.Series(dtype="bool"))
    return _map_to_input_index(df, closed, _compute_pin_bar_closed(closed, cp))


def inside_bar_breakout(
    df: pd.DataFrame | None,
    cfg: ScanConfig | CandlePatternConfig | None = None,
    *,
    now_utc: datetime | pd.Timestamp | str | None = None,
) -> pd.Series:
    """Vectorized closed-candle inside-bar breakout detector (strictly causal t-2 mother, t-1 inside, t breakout)."""
    cp = _resolve_cp_config(cfg)
    closed = drop_in_progress_candles(df, now_utc=now_utc)
    if closed.empty:
        return _map_to_input_index(df, closed, pd.Series(dtype="bool"))
    return _map_to_input_index(df, closed, _compute_inside_bar_breakout_closed(closed, cp))


def strong_close_breakout(
    df: pd.DataFrame | None,
    cfg: ScanConfig | CandlePatternConfig | None = None,
    *,
    now_utc: datetime | pd.Timestamp | str | None = None,
) -> pd.Series:
    """Vectorized closed-candle N-bar high breakout closing strongly in top 30% of range."""
    cp = _resolve_cp_config(cfg)
    closed = drop_in_progress_candles(df, now_utc=now_utc)
    if closed.empty:
        return _map_to_input_index(df, closed, pd.Series(dtype="bool"))
    return _map_to_input_index(df, closed, _compute_strong_close_breakout_closed(closed, cp))


def failed_breakout_wick(
    df: pd.DataFrame | None,
    cfg: ScanConfig | CandlePatternConfig | None = None,
    *,
    now_utc: datetime | pd.Timestamp | str | None = None,
) -> pd.Series:
    """Vectorized closed-candle failed-breakout upper-wick rejection detector (trap)."""
    cp = _resolve_cp_config(cfg)
    closed = drop_in_progress_candles(df, now_utc=now_utc)
    if closed.empty:
        return _map_to_input_index(df, closed, pd.Series(dtype="bool"))
    return _map_to_input_index(df, closed, _compute_failed_breakout_wick_closed(closed, cp))


def _causal_confirmed_swing_lows(low: pd.Series, lookback: int) -> pd.Series:
    """Return latest confirmed causal fractal swing low visible at each bar (shifted by `lookback`)."""
    n = len(low)
    L = max(1, int(lookback))
    if n < 2 * L + 1:
        return pd.Series(np.nan, index=low.index, dtype="float64")

    # Confirmed pivot at bar s requires L left bars and L right bars (no shift(-k) exposure at bar s).
    # We inspect window of size (2*L + 1) ending at current bar t, so pivot s = t - L is strictly causal at bar t!
    win_size = 2 * L + 1
    arr = low.to_numpy(dtype=np.float64)
    confirmed = np.full(n, np.nan, dtype=np.float64)
    for t in range(win_size - 1, n):
        s = t - L
        center = arr[s]
        if not np.isfinite(center):
            continue
        left = arr[s - L : s]
        right = arr[s + 1 : t + 1]
        if np.all(center <= left) and np.all(center < right):
            confirmed[t] = center
    return pd.Series(confirmed, index=low.index, dtype="float64").ffill()


def _causal_zone_masks(
    closed_df: pd.DataFrame,
    cp: CandlePatternConfig,
    *,
    breakout_level: float | pd.Series | None = None,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute strictly causal location masks: (at_retest_or_breakout, at_swing_support, at_any_zone)."""
    h = closed_df["high"]
    l = closed_df["low"]
    c = closed_df["close"]
    o = closed_df["open"]

    atr_win = int(cp.context_atr_period)
    if len(closed_df) >= atr_win + 2:
        atr = AverageTrueRange(high=h, low=l, close=c, window=atr_win, fillna=False).average_true_range().astype("float64")
    else:
        atr = (h - l).rolling(5, min_periods=1).mean().astype("float64")

    zone_tol = pd.Series(
        np.where(
            atr.notna() & (atr > MIN_EPS),
            cp.context_zone_atr_tolerance * atr,
            c * (cp.context_zone_pct_tolerance / PCT_SCALE),
        ),
        index=closed_df.index,
        dtype="float64",
    ).clip(lower=MIN_EPS)

    # 1. Causal swing low support (only confirmed L bars after pivot, never future).
    swing_sup = _causal_confirmed_swing_lows(l, cp.context_swing_lookback)
    at_swing_support = (
        swing_sup.notna()
        & (l <= swing_sup + zone_tol)
        & (c >= swing_sup - 0.5 * zone_tol)
    ).fillna(False)

    # 2. Causal breakout / retest zone:
    # Either breaking/probing the prior N-bar resistance level OR retesting a recently broken N-bar level.
    n_brk = int(cp.context_breakout_lookback)
    prior_high = h.rolling(n_brk, min_periods=max(3, min(n_brk, len(closed_df)))).max().shift(1)

    broke_above = prior_high.notna() & (c > prior_high)
    broken_level = prior_high.where(broke_above)
    max_age = max(1, int(cp.context_retest_max_age_bars))
    active_retest_level = broken_level.shift(1).ffill(limit=max_age)

    # Active breakout bar probing/clearing prior_high from below/near resistance:
    at_breakout_bar = (
        prior_high.notna()
        & (h > prior_high)
        & ((l <= prior_high + zone_tol) | (o <= prior_high + zone_tol) | (c.shift(1) <= prior_high + zone_tol))
    )
    # Retest bar dipping back to recently broken resistance turned support:
    at_retest_bar = (
        active_retest_level.notna()
        & (l <= active_retest_level + zone_tol)
        & (c >= active_retest_level - 0.5 * zone_tol)
    )

    at_explicit = pd.Series(False, index=closed_df.index, dtype="bool")
    if breakout_level is not None:
        if isinstance(breakout_level, pd.Series):
            lvl_s = pd.to_numeric(breakout_level.reindex(closed_df.index), errors="coerce").astype("float64")
        else:
            val = float(breakout_level) if np.isfinite(float(breakout_level)) else float("nan")
            lvl_s = pd.Series(val, index=closed_df.index, dtype="float64")
        at_explicit = (
            lvl_s.notna()
            & (lvl_s > 0.0)
            & (l <= lvl_s + zone_tol)
            & (c >= lvl_s - 0.5 * zone_tol)
        ).fillna(False)

    at_breakout_or_retest = (at_breakout_bar | at_retest_bar | at_explicit).fillna(False).astype("bool")
    at_any_zone = (at_breakout_or_retest | at_swing_support).fillna(False).astype("bool")
    return at_breakout_or_retest, at_swing_support.astype("bool"), at_any_zone


def candle_context(
    df: pd.DataFrame | None,
    cfg: ScanConfig | CandlePatternConfig | None = None,
    *,
    breakout_level: float | pd.Series | None = None,
    now_utc: datetime | pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Evaluate closed-candle patterns gated strictly by location, RVOL, and taker buy ratio.

    Standalone patterns NEVER count: a pattern is True in the returned DataFrame
    only if ALL required context conditions hold:
      (a) Location: at a breakout-retest zone or confirmed causal swing support
      (b) Relative volume (current vol / prior rolling mean) >= context_min_rvol
      (c) Taker buy ratio (taker_buy_base / volume) >= context_min_taker_buy_ratio
          (for `failed_breakout_wick`, traps fire at breakout resistance with RVOL
          by default unless `context_require_taker_buy_for_trap=True`).
    """
    cp = _resolve_cp_config(cfg)
    cols = list(ALL_PATTERN_NAMES) + [
        "raw_bullish_engulfing",
        "raw_pin_bar_rejection",
        "raw_inside_bar_breakout",
        "raw_strong_close_breakout",
        "raw_failed_breakout_wick",
        "at_breakout_retest_zone",
        "at_swing_support",
        "at_context_zone",
        "rvol",
        "taker_buy_ratio",
        "volume_ok",
        "taker_buy_ok",
    ]
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame(columns=cols)

    out = pd.DataFrame(index=df.index)
    for c_name in ALL_PATTERN_NAMES:
        out[c_name] = False
        out[f"raw_{c_name}"] = False
    for flag in ("at_breakout_retest_zone", "at_swing_support", "at_context_zone", "volume_ok", "taker_buy_ok"):
        out[flag] = False
    out["rvol"] = np.nan
    out["taker_buy_ratio"] = np.nan

    closed = drop_in_progress_candles(df, now_utc=now_utc)
    if closed.empty:
        return out

    raw_engulf = _compute_engulfing_closed(closed, cp)
    raw_pin = _compute_pin_bar_closed(closed, cp)
    raw_inside = _compute_inside_bar_breakout_closed(closed, cp)
    raw_strong = _compute_strong_close_breakout_closed(closed, cp)
    raw_failed = _compute_failed_breakout_wick_closed(closed, cp)

    at_brk_retest, at_swing, at_zone = _causal_zone_masks(closed, cp, breakout_level=breakout_level)

    vol = closed["volume"]
    vol_ma_p = max(2, int(cp.context_vol_ma_period))
    prior_vol_mean = vol.rolling(vol_ma_p, min_periods=min(5, vol_ma_p)).mean().shift(1)
    rvol = pd.Series(
        np.where(prior_vol_mean > MIN_EPS, vol / prior_vol_mean, np.nan),
        index=closed.index,
        dtype="float64",
    )
    volume_ok = (rvol.notna() & (rvol >= cp.context_min_rvol)).fillna(False)

    if "taker_buy_base" in closed.columns:
        tb_ratio = pd.Series(
            np.where(vol > MIN_EPS, (closed["taker_buy_base"] / vol).clip(0.0, 1.0), np.nan),
            index=closed.index,
            dtype="float64",
        )
    else:
        tb_ratio = pd.Series(np.nan, index=closed.index, dtype="float64")
    taker_ok = (tb_ratio.notna() & (tb_ratio >= cp.context_min_taker_buy_ratio)).fillna(False)

    bull_gate = at_zone & volume_ok & taker_ok
    trap_gate = at_brk_retest & volume_ok & (taker_ok if cp.context_require_taker_buy_for_trap else True)

    pos = closed["_orig_pos"].to_numpy(dtype=np.int64)

    def _assign_bool(col_name: str, series: pd.Series) -> None:
        arr = np.zeros(len(df), dtype=bool)
        arr[pos] = series.fillna(False).to_numpy(dtype=bool)
        out[col_name] = arr

    def _assign_float(col_name: str, series: pd.Series) -> None:
        arr = np.full(len(df), np.nan, dtype=np.float64)
        arr[pos] = series.to_numpy(dtype=np.float64)
        out[col_name] = arr

    _assign_bool("raw_bullish_engulfing", raw_engulf)
    _assign_bool("raw_pin_bar_rejection", raw_pin)
    _assign_bool("raw_inside_bar_breakout", raw_inside)
    _assign_bool("raw_strong_close_breakout", raw_strong)
    _assign_bool("raw_failed_breakout_wick", raw_failed)

    _assign_bool("bullish_engulfing", raw_engulf & bull_gate)
    _assign_bool("pin_bar_rejection", raw_pin & bull_gate)
    _assign_bool("inside_bar_breakout", raw_inside & bull_gate)
    _assign_bool("strong_close_breakout", raw_strong & at_brk_retest & volume_ok & taker_ok)
    _assign_bool("failed_breakout_wick", raw_failed & trap_gate)

    _assign_bool("at_breakout_retest_zone", at_brk_retest)
    _assign_bool("at_swing_support", at_swing)
    _assign_bool("at_context_zone", at_zone)
    _assign_bool("volume_ok", volume_ok)
    _assign_bool("taker_buy_ok", taker_ok)
    _assign_float("rvol", rvol)
    _assign_float("taker_buy_ratio", tb_ratio)

    return out


@dataclass(frozen=True)
class CandleStopResult:
    """Stop-loss validation result anchored to signal-candle/base low minus ATR buffer."""

    approved: bool
    stop_price: float
    entry_price: float
    anchor_low: float
    stop_distance: float
    stop_distance_atr: float
    stop_pct: float
    reason: str


def candle_stop(
    df: pd.DataFrame | None,
    signal_idx: int,
    atr: float,
    cfg: ScanConfig | CandlePatternConfig | None = None,
) -> CandleStopResult:
    """Compute stop below signal-candle/base low minus ATR buffer; reject noise or oversized stops.

    Uses strictly causal bars <= `signal_idx` (no future look-ahead).
    Rejects if:
      - `stop_distance_atr < cfg.min_stop_atr` (noise zone)
      - `stop_distance_atr > cfg.max_stop_atr` (R:R destroyed)
    """
    cp = _resolve_cp_config(cfg)
    if df is None or not isinstance(df, pd.DataFrame) or df.empty or not {"low", "close"}.issubset(df.columns):
        return CandleStopResult(
            approved=False,
            stop_price=0.0,
            entry_price=0.0,
            anchor_low=0.0,
            stop_distance=0.0,
            stop_distance_atr=0.0,
            stop_pct=0.0,
            reason="invalid_frame: candle DataFrame missing required low/close columns",
        )

    n = len(df)
    pos = int(signal_idx)
    if pos < 0:
        pos += n
    if pos < 0 or pos >= n:
        return CandleStopResult(
            approved=False,
            stop_price=0.0,
            entry_price=0.0,
            anchor_low=0.0,
            stop_distance=0.0,
            stop_distance_atr=0.0,
            stop_pct=0.0,
            reason=f"invalid_signal_idx: index {signal_idx} out of bounds for length {n}",
        )

    atr_val = float(atr) if atr is not None else float("nan")
    if not np.isfinite(atr_val) or atr_val <= MIN_EPS:
        return CandleStopResult(
            approved=False,
            stop_price=0.0,
            entry_price=0.0,
            anchor_low=0.0,
            stop_distance=0.0,
            stop_distance_atr=0.0,
            stop_pct=0.0,
            reason="invalid_atr: ATR must be finite and positive",
        )

    lookback = max(1, int(cp.stop_base_lookback))
    base_start = max(0, pos - lookback + 1)
    base_slice = df.iloc[base_start : pos + 1]

    entry_px = float(pd.to_numeric(df["close"].iloc[pos], errors="coerce"))
    anchor_low = float(pd.to_numeric(base_slice["low"], errors="coerce").min())
    if not np.isfinite(entry_px) or entry_px <= 0.0 or not np.isfinite(anchor_low) or anchor_low <= 0.0:
        return CandleStopResult(
            approved=False,
            stop_price=0.0,
            entry_price=0.0,
            anchor_low=0.0,
            stop_distance=0.0,
            stop_distance_atr=0.0,
            stop_pct=0.0,
            reason="invalid_price: signal candle entry/low contains NaN or non-positive values",
        )

    stop_price = anchor_low - float(cp.stop_atr_buffer) * atr_val
    stop_distance = entry_px - stop_price
    if stop_price <= 0.0 or stop_distance <= MIN_EPS:
        return CandleStopResult(
            approved=False,
            stop_price=max(0.0, float(stop_price)),
            entry_price=entry_px,
            anchor_low=anchor_low,
            stop_distance=float(stop_distance),
            stop_distance_atr=0.0,
            stop_pct=0.0,
            reason="invalid_stop: stop price non-positive or above entry",
        )

    stop_atr = stop_distance / atr_val
    stop_pct = (stop_distance / entry_px) * PCT_SCALE

    if stop_atr < cp.min_stop_atr:
        return CandleStopResult(
            approved=False,
            stop_price=float(stop_price),
            entry_price=entry_px,
            anchor_low=anchor_low,
            stop_distance=float(stop_distance),
            stop_distance_atr=float(stop_atr),
            stop_pct=float(stop_pct),
            reason=f"noise_zone: stop distance {stop_atr:.2f} ATR < min {cp.min_stop_atr:.2f} ATR",
        )

    if stop_atr > cp.max_stop_atr:
        return CandleStopResult(
            approved=False,
            stop_price=float(stop_price),
            entry_price=entry_px,
            anchor_low=anchor_low,
            stop_distance=float(stop_distance),
            stop_distance_atr=float(stop_atr),
            stop_pct=float(stop_pct),
            reason=f"rr_destroyed: stop distance {stop_atr:.2f} ATR > max {cp.max_stop_atr:.2f} ATR",
        )

    return CandleStopResult(
        approved=True,
        stop_price=float(stop_price),
        entry_price=entry_px,
        anchor_low=anchor_low,
        stop_distance=float(stop_distance),
        stop_distance_atr=float(stop_atr),
        stop_pct=float(stop_pct),
        reason="ok",
    )
