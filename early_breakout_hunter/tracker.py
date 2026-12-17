"""SQLite signal journal and causal post-signal outcome evaluator.

Logs every CONFIRMED setup and final BUY trade plan with full scores, reasons,
and filter states. Evaluates realized outcomes across +15m/+30m/+60m/+4h using
strictly subsequent closed candles, accounting for taker fees and slippage.
No streamlit imports.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import sqlite3
import threading
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from config import BacktestConfig, FeatureConfig, ScanConfig, TrackerConfig, TradeConfig

PCT_SCALE = 100.0
MIN_EPS = 1e-12


def _resolve_configs(
    cfg: ScanConfig | TrackerConfig | None,
) -> tuple[TrackerConfig, TradeConfig]:
    if isinstance(cfg, ScanConfig):
        return cfg.tracker, cfg.trade
    if isinstance(cfg, TrackerConfig):
        return cfg, TradeConfig()
    return TrackerConfig(), TradeConfig()


def _resolve_all_configs(
    cfg: ScanConfig | TrackerConfig | None,
) -> tuple[TrackerConfig, TradeConfig, FeatureConfig, BacktestConfig]:
    if isinstance(cfg, ScanConfig):
        return cfg.tracker, cfg.trade, cfg.features, cfg.backtest
    if isinstance(cfg, TrackerConfig):
        return cfg, TradeConfig(), FeatureConfig(), BacktestConfig()
    return TrackerConfig(), TradeConfig(), FeatureConfig(), BacktestConfig()


def _ensure_utc(dt: datetime | str | pd.Timestamp | None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if isinstance(dt, pd.Timestamp):
        ts = dt.tz_localize(timezone.utc) if dt.tzinfo is None else dt.tz_convert(timezone.utc)
        return ts.to_pydatetime()
    if isinstance(dt, str):
        parsed = datetime.fromisoformat(dt)
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _to_json(obj: Any) -> str:
    return json.dumps(obj, default=str, ensure_ascii=True)


def _prepare_candle_frame(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if "open_time" not in out.columns:
        return pd.DataFrame()
    out["open_time"] = pd.to_datetime(out["open_time"], utc=True, errors="coerce")
    if "close_time" in out.columns:
        out["close_time"] = pd.to_datetime(out["close_time"], utc=True, errors="coerce")
    for col in ("open", "high", "low", "close", "volume"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    required = ["open_time", "high", "low", "close"]
    out = out.dropna(subset=required).sort_values("open_time", ascending=True).reset_index(drop=True)
    return out


def _compute_causal_series(
    prior_df: pd.DataFrame,
    fut_h: pd.DataFrame,
    feat_cfg: FeatureConfig,
    trade_cfg: TradeConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute causal per-bar VWAP, ATR(14), and EMA(trailing_ema_period) aligned to `fut_h` rows."""
    if fut_h.empty:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty

    first_open = pd.Timestamp(fut_h["open_time"].iloc[0])
    if not prior_df.empty:
        hist = prior_df.loc[prior_df["open_time"] < first_open]
        stitched = pd.concat([hist, fut_h], ignore_index=True) if not hist.empty else fut_h.copy()
        offset = int(len(hist))
    else:
        stitched = fut_h.copy()
        offset = 0

    n = len(stitched)
    high = stitched["high"].to_numpy(dtype=np.float64)
    low = stitched["low"].to_numpy(dtype=np.float64)
    close = stitched["close"].to_numpy(dtype=np.float64)

    # Wilder ATR(atr_period)
    atr_arr = np.full(n, np.nan, dtype=np.float64)
    atr_win = max(2, int(feat_cfg.atr_period))
    if n >= atr_win + 1:
        tr = np.empty(n, dtype=np.float64)
        tr[0] = high[0] - low[0]
        for k in range(1, n):
            tr[k] = max(high[k] - low[k], abs(high[k] - close[k - 1]), abs(low[k] - close[k - 1]))
        atr_arr[atr_win - 1] = float(np.mean(tr[:atr_win]))
        for k in range(atr_win, n):
            atr_arr[k] = ((atr_arr[k - 1] * (atr_win - 1)) + tr[k]) / atr_win

    # EMA(trailing_ema_period)
    ema_win = max(2, int(trade_cfg.trailing_ema_period))
    ema_series = pd.Series(close, dtype="float64").ewm(span=ema_win, adjust=False, min_periods=ema_win).mean()
    ema_arr = ema_series.to_numpy(dtype=np.float64)

    # Causal VWAP aligned with features._compute_vwap (session VWAP if >= vwap_min_session_bars, else rolling)
    vwap_arr = np.full(n, np.nan, dtype=np.float64)
    if "volume" in stitched.columns:
        vol = np.nan_to_num(stitched["volume"].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        tp = (high + low + close) / 3.0
        days = stitched["open_time"].dt.floor("D").to_numpy()
        min_sess = max(1, int(feat_cfg.vwap_min_session_bars))
        roll_win = max(min_sess, int(feat_cfg.vwap_rolling_window))
        sess_start = 0
        for k in range(n):
            if k > 0 and days[k] != days[k - 1]:
                sess_start = k
            sess_len = k - sess_start + 1
            if sess_len >= min_sess:
                start_k = sess_start
            elif k + 1 >= min_sess:
                start_k = max(0, k - roll_win + 1)
            else:
                continue
            v_slice = vol[start_k : k + 1]
            v_sum = float(np.sum(v_slice))
            if np.isfinite(v_sum) and v_sum > MIN_EPS:
                vwap_arr[k] = float(np.sum(tp[start_k : k + 1] * v_slice) / v_sum)

    return vwap_arr[offset:], atr_arr[offset:], ema_arr[offset:]


def evaluate_single_outcome(
    *,
    signal_time: datetime | str,
    entry_price: float,
    stop_price: float,
    tp1_price: float,
    tp2_price: float,
    future_candles: pd.DataFrame | None,
    cfg: ScanConfig | TrackerConfig | None = None,
    slippage_pct: float | None = None,
    tp1_close_pct: float | None = None,
    entry_low: float | None = None,
    entry_high: float | None = None,
    plan_expiry_time: datetime | str | pd.Timestamp | None = None,
    require_limit_fill: bool | None = None,
    breakout_level: float | None = None,
    prior_candles: pd.DataFrame | None = None,
    apply_plan_exits: bool = True,
) -> dict[str, Any]:
    """Evaluate limit fill verification, MFE/MAE horizons, and multi-exit net R outcome.

    Uses ONLY closed candles whose open_time >= signal_time (never leaks future bars).
    Enforces:
      - Passive limit-zone fill check (low <= limit_price before plan expiry) when require_limit_fill=True
      - No same-entry-bar TP1 credit (conservative intrabar ambiguity rule)
      - Conservative same-bar SL > TP priority (records `same_bar_conflict=True`)
      - Plan exits (`apply_plan_exits=True`): breakout/VWAP invalidation, time stop, and post-TP1 causal ATR/EMA21 trail
      - Entry/exit taker fees and entry/exit slippage from config
    """
    tr_cfg, trade_cfg, feat_cfg, bt_cfg = _resolve_all_configs(cfg)
    sig_dt = _ensure_utc(signal_time)
    sig_ts = pd.Timestamp(sig_dt)

    entry_slip_pct = float(tr_cfg.default_eval_slippage_pct if slippage_pct is None else slippage_pct)
    fee_rate = max(0.0, float(trade_cfg.fee_pct_per_side)) / PCT_SCALE
    entry_slip_rate = max(0.0, entry_slip_pct) / PCT_SCALE
    exit_slip_rate = max(0.0, float(trade_cfg.exit_slippage_pct)) / PCT_SCALE
    tp1_frac = float(trade_cfg.tp1_close_pct if tp1_close_pct is None else tp1_close_pct) / PCT_SCALE
    tp1_frac = float(np.clip(tp1_frac, 0.0, 1.0))

    use_limit_fill = bool(bt_cfg.require_limit_fill if require_limit_fill is None else require_limit_fill)

    base_result: dict[str, Any] = {
        "status": "INSUFFICIENT_DATA",
        "first_hit": "NONE",
        "r_multiple": 0.0,
        "exit_time": None,
        "bars_evaluated": 0,
        "filled": False,
        "fill_time": None,
        "entry_fill_price": None,
        "same_bar_conflict": False,
        "mfe_15m_r": None,
        "mae_15m_r": None,
        "ret_15m_pct": None,
        "mfe_30m_r": None,
        "mae_30m_r": None,
        "ret_30m_pct": None,
        "mfe_60m_r": None,
        "mae_60m_r": None,
        "ret_60m_pct": None,
        "mfe_4h_r": None,
        "mae_4h_r": None,
        "ret_4h_pct": None,
        "mfe_max_r": 0.0,
        "mae_max_r": 0.0,
    }

    if future_candles is None or future_candles.empty or entry_price <= 0.0:
        return base_result

    df = _prepare_candle_frame(future_candles)
    if df.empty:
        return base_result

    mask = df["open_time"] >= sig_ts
    if "close_time" in df.columns:
        mask &= df["close_time"].isna() | (df["close_time"] > sig_ts)
    fut = df.loc[mask].reset_index(drop=True)
    if fut.empty:
        return base_result

    max_horizon_min = max(tr_cfg.eval_horizons_minutes)
    max_horizon_ts = sig_ts + pd.Timedelta(minutes=max_horizon_min)
    time_col = "close_time" if ("close_time" in fut.columns and fut["close_time"].notna().all()) else "open_time"
    fut_h = fut.loc[fut[time_col] <= max_horizon_ts].reset_index(drop=True)
    if fut_h.empty:
        fut_h = fut.loc[fut["open_time"] < max_horizon_ts].reset_index(drop=True)
    if fut_h.empty:
        return base_result

    base_result["bars_evaluated"] = int(len(fut_h))
    max_observed_ts = pd.Timestamp(fut_h[time_col].iloc[-1])

    # Determine limit price anchor & expiry window.
    if (
        bt_cfg.limit_fill_anchor == "entry_high"
        and entry_high is not None
        and np.isfinite(entry_high)
        and float(entry_high) > 0.0
    ):
        limit_price = float(entry_high)
    elif (
        entry_low is not None
        and entry_high is not None
        and np.isfinite(entry_low)
        and np.isfinite(entry_high)
        and float(entry_low) > 0.0
        and float(entry_high) >= float(entry_low)
    ):
        limit_price = 0.5 * (float(entry_low) + float(entry_high))
    else:
        limit_price = float(entry_price)

    exp_ts = (
        pd.Timestamp(_ensure_utc(plan_expiry_time))
        if plan_expiry_time is not None
        else sig_ts + pd.Timedelta(seconds=int(trade_cfg.plan_expiry_seconds))
    )

    fill_idx: int | None = None
    if use_limit_fill:
        for idx, row in fut_h.iterrows():
            bar_open_ts = pd.Timestamp(row["open_time"])
            if bar_open_ts >= exp_ts:
                break
            if float(row["low"]) <= limit_price:
                fill_idx = int(idx)
                break

        if fill_idx is None:
            tol_ts = exp_ts - pd.Timedelta(seconds=tr_cfg.horizon_close_tolerance_sec)
            if max_observed_ts >= tol_ts or len(fut) > len(fut_h):
                base_result["status"] = "UNFILLED_EXPIRED"
                base_result["exit_time"] = min(max_observed_ts, exp_ts).to_pydatetime()
            return base_result
    else:
        fill_idx = 0

    fill_row = fut_h.iloc[fill_idx]
    eff_entry = float(limit_price if use_limit_fill else entry_price) * (1.0 + entry_slip_rate)
    eff_stop = (
        float(stop_price)
        if (stop_price > 0.0 and stop_price < eff_entry)
        else eff_entry * (1.0 - trade_cfg.min_stop_pct / PCT_SCALE)
    )
    risk = max(eff_entry - eff_stop, MIN_EPS)
    eff_tp1 = float(tp1_price) if tp1_price > eff_entry else eff_entry + trade_cfg.tp1_rr * risk
    eff_tp2 = float(tp2_price) if tp2_price > eff_tp1 else eff_entry + trade_cfg.tp2_rr * risk

    base_result["filled"] = True
    base_result["fill_time"] = pd.Timestamp(fill_row[time_col]).to_pydatetime()
    base_result["entry_fill_price"] = float(eff_entry)

    fut_active = fut_h.iloc[fill_idx:].reset_index(drop=True)
    base_result["mfe_max_r"] = float(max(0.0, (float(fut_active["high"].max()) - eff_entry) / risk))
    base_result["mae_max_r"] = float(max(0.0, (eff_entry - float(fut_active["low"].min())) / risk))

    horizon_map = {15: "15m", 30: "30m", 60: "60m", 240: "4h"}
    for mins in tr_cfg.eval_horizons_minutes:
        label = horizon_map.get(mins, f"{mins}m")
        cutoff = sig_ts + pd.Timedelta(minutes=mins)
        win = fut_active.loc[fut_active[time_col] <= cutoff]
        if win.empty:
            win = fut_active.loc[fut_active["open_time"] < cutoff]
        if not win.empty and max_observed_ts >= cutoff - pd.Timedelta(seconds=tr_cfg.horizon_close_tolerance_sec):
            hi_w = float(win["high"].max())
            lo_w = float(win["low"].min())
            cl_w = float(win["close"].iloc[-1])
            base_result[f"mfe_{label}_r"] = float(max(0.0, (hi_w - eff_entry) / risk))
            base_result[f"mae_{label}_r"] = float(max(0.0, (eff_entry - lo_w) / risk))
            base_result[f"ret_{label}_pct"] = float(((cl_w - eff_entry) / eff_entry) * PCT_SCALE)

    prior_clean = _prepare_candle_frame(prior_candles)
    vwap_arr, atr_arr, ema_arr = _compute_causal_series(prior_clean, fut_h, feat_cfg, trade_cfg)

    brk_lvl = float(breakout_level) if (breakout_level is not None and np.isfinite(breakout_level) and breakout_level > 0.0) else None
    time_stop_bars = max(1, int(trade_cfg.time_stop_candles_5m))
    time_stop_min_r = float(trade_cfg.time_stop_min_progress_r)

    exit_reason: str = "OPEN_HORIZON"
    first_hit: str = "NONE"
    exit_px_raw: float = float(fut_h["close"].iloc[-1])
    exit_ts: pd.Timestamp = pd.Timestamp(fut_h[time_col].iloc[-1])
    tp1_bar_idx: int | None = None
    same_bar_conflict = False
    highest_high_since_fill = -float("inf")

    for idx in range(fill_idx, len(fut_h)):
        row = fut_h.iloc[idx]
        bar_low = float(row["low"])
        bar_high = float(row["high"])
        bar_close = float(row["close"])
        bar_ts = pd.Timestamp(row[time_col])
        highest_high_since_fill = max(highest_high_since_fill, bar_high)

        can_hit_tp1 = (not use_limit_fill) or (idx > fill_idx)

        # 1. Conservative intrabar stop priority.
        if bar_low <= eff_stop:
            if can_hit_tp1 and bar_high >= eff_tp1:
                same_bar_conflict = True
            exit_reason = "SL_FIRST"
            first_hit = "SL"
            exit_px_raw = eff_stop
            exit_ts = bar_ts
            break

        # 2. TP1 hit (never on same limit-entry bar because intrabar order is unknown).
        if can_hit_tp1 and bar_high >= eff_tp1:
            first_hit = "TP1"
            tp1_bar_idx = idx
            break

        # 3. Structural / VWAP / time-stop invalidation on bar close.
        if apply_plan_exits:
            if brk_lvl is not None and bar_close < brk_lvl:
                exit_reason = "INVALIDATED_BREAKOUT"
                first_hit = "NONE"
                exit_px_raw = bar_close
                exit_ts = bar_ts
                break

            vwap_val = float(vwap_arr[idx]) if idx < len(vwap_arr) else float("nan")
            if np.isfinite(vwap_val) and bar_close < vwap_val:
                exit_reason = "INVALIDATED_VWAP"
                first_hit = "NONE"
                exit_px_raw = bar_close
                exit_ts = bar_ts
                break

            bars_since_fill = idx - fill_idx + 1
            mfe_so_far_r = (highest_high_since_fill - eff_entry) / risk
            if bars_since_fill >= time_stop_bars and mfe_so_far_r < time_stop_min_r:
                exit_reason = "TIME_STOP"
                first_hit = "NONE"
                exit_px_raw = bar_close
                exit_ts = bar_ts
                break

    entry_fee = eff_entry * fee_rate
    base_result["same_bar_conflict"] = same_bar_conflict

    if first_hit == "TP1" and tp1_bar_idx is not None:
        tp1_exit_px = eff_tp1 * (1.0 - exit_slip_rate)
        tp1_pnl = (tp1_exit_px - eff_entry) - (entry_fee + tp1_exit_px * fee_rate)

        # Residual tranche moves stop to breakeven and trails with causal ATR(14) & EMA21 toward TP2.
        rem_exit_px = float(fut_h["close"].iloc[-1]) * (1.0 - exit_slip_rate)
        rem_status = "TP1_FIRST"
        rem_exit_ts = pd.Timestamp(fut_h[time_col].iloc[-1])
        trail_stop = eff_entry

        for j in range(tp1_bar_idx + 1, len(fut_h)):
            row2 = fut_h.iloc[j]
            b_low = float(row2["low"])
            b_high = float(row2["high"])
            b_close = float(row2["close"])
            b_ts = pd.Timestamp(row2[time_col])

            if apply_plan_exits:
                prev_close = float(fut_h["close"].iloc[j - 1])
                prev_atr = float(atr_arr[j - 1]) if (j - 1) < len(atr_arr) else float("nan")
                if np.isfinite(prev_atr) and prev_atr > 0.0:
                    cand_trail = prev_close - float(trade_cfg.trailing_atr_multiple) * prev_atr
                    trail_stop = max(trail_stop, cand_trail)

            if b_low <= trail_stop:
                if b_high >= eff_tp2:
                    same_bar_conflict = True
                rem_exit_px = trail_stop * (1.0 - exit_slip_rate)
                rem_status = (
                    "TRAILING_STOP_AFTER_TP1"
                    if trail_stop > eff_entry * (1.0 + 1e-6)
                    else "TP1_FIRST"
                )
                rem_exit_ts = b_ts
                break

            if b_high >= eff_tp2:
                rem_exit_px = eff_tp2 * (1.0 - exit_slip_rate)
                rem_status = "TP2_AFTER_TP1"
                rem_exit_ts = b_ts
                break

            if apply_plan_exits:
                ema_val = float(ema_arr[j]) if j < len(ema_arr) else float("nan")
                if np.isfinite(ema_val) and b_close < ema_val:
                    rem_exit_px = b_close * (1.0 - exit_slip_rate)
                    rem_status = "TRAILING_STOP_AFTER_TP1"
                    rem_exit_ts = b_ts
                    break

        rem_pnl = (rem_exit_px - eff_entry) - (entry_fee + rem_exit_px * fee_rate)
        blended_r = (tp1_frac * tp1_pnl + (1.0 - tp1_frac) * rem_pnl) / risk
        base_result["status"] = rem_status
        base_result["first_hit"] = "TP1"
        base_result["r_multiple"] = float(blended_r)
        base_result["exit_time"] = rem_exit_ts.to_pydatetime()
        base_result["same_bar_conflict"] = same_bar_conflict
        return base_result

    exit_px = exit_px_raw * (1.0 - exit_slip_rate)
    exit_fee = exit_px * fee_rate
    net_r = ((exit_px - eff_entry) - (entry_fee + exit_fee)) / risk
    base_result["status"] = exit_reason
    base_result["first_hit"] = first_hit
    base_result["r_multiple"] = float(net_r)
    base_result["exit_time"] = exit_ts.to_pydatetime()
    return base_result


def compute_outcome_stats(
    records: pd.DataFrame | Sequence[Mapping[str, Any]],
    cfg: ScanConfig | TrackerConfig | None = None,
) -> dict[str, Any]:
    """Compute win rate, avg R, expectancy, profit factor, max drawdown, fill rate, and score-bucket stats."""
    tr_cfg, _ = _resolve_configs(cfg)
    df = pd.DataFrame(records) if not isinstance(records, pd.DataFrame) else records.copy()

    empty_buckets = [
        {"bucket": label, "signal_count": 0, "win_rate": 0.0, "avg_r": 0.0, "profit_factor": 0.0}
        for label, _, _ in tr_cfg.score_buckets
    ]
    empty_stats = {
        "signal_count": 0,
        "total_signals": 0,
        "filled_count": 0,
        "unfilled_count": 0,
        "fill_rate": 0.0,
        "win_rate": 0.0,
        "avg_r": 0.0,
        "expectancy": 0.0,
        "profit_factor": 0.0,
        "max_drawdown_r": 0.0,
        "total_r": 0.0,
        "score_bucket_breakdown": empty_buckets,
    }
    if df.empty or "r_multiple" not in df.columns:
        return empty_stats

    if "status" in df.columns:
        df = df.loc[df["status"] != "INSUFFICIENT_DATA"].copy()
    df["r_multiple"] = pd.to_numeric(df["r_multiple"], errors="coerce")
    df = df.dropna(subset=["r_multiple"]).reset_index(drop=True)
    if df.empty:
        return empty_stats

    total_signals = int(len(df))
    if "status" in df.columns:
        unfilled_mask = df["status"].astype(str) == "UNFILLED_EXPIRED"
        unfilled_count = int(unfilled_mask.sum())
        df_exec = df.loc[~unfilled_mask].reset_index(drop=True)
    else:
        unfilled_count = 0
        df_exec = df

    filled_count = int(len(df_exec))
    fill_rate = float(filled_count / total_signals) if total_signals > 0 else 0.0
    n = filled_count
    if n == 0:
        return {
            **empty_stats,
            "total_signals": total_signals,
            "filled_count": 0,
            "unfilled_count": unfilled_count,
            "fill_rate": fill_rate,
        }

    if "timestamp" in df_exec.columns:
        df_exec = df_exec.sort_values("timestamp", ascending=True).reset_index(drop=True)

    r_vals = df_exec["r_multiple"].to_numpy(dtype=np.float64)
    wins = r_vals[r_vals > 0.0]
    losses = r_vals[r_vals <= 0.0]

    win_rate = float(len(wins) / n)
    avg_r = float(np.mean(r_vals))
    avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
    avg_loss = float(np.mean(np.abs(losses))) if len(losses) > 0 else 0.0
    expectancy = float((win_rate * avg_win) - ((1.0 - win_rate) * avg_loss))

    gross_win = float(np.sum(wins))
    gross_loss = float(np.sum(np.abs(losses)))
    if gross_loss > MIN_EPS:
        profit_factor = float(gross_win / gross_loss)
    elif gross_win > 0.0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    # Peak-to-trough max drawdown on cumulative R curve (reported as non-negative magnitude).
    cum_r = np.cumsum(r_vals)
    running_peak = np.maximum.accumulate(np.insert(cum_r, 0, 0.0))[1:]
    drawdowns = np.maximum(0.0, running_peak - cum_r)
    max_drawdown_r = float(np.max(drawdowns)) if drawdowns.size > 0 else 0.0

    buckets: list[dict[str, Any]] = []
    scores = (
        pd.to_numeric(df_exec.get("early_score"), errors="coerce")
        if "early_score" in df_exec.columns
        else pd.Series(np.nan, index=df_exec.index)
    )
    for label, lo, hi in tr_cfg.score_buckets:
        b_mask = scores.notna() & (scores >= lo) & (scores < hi)
        b_r = r_vals[b_mask.to_numpy(dtype=bool)]
        b_n = int(b_r.size)
        if b_n == 0:
            buckets.append({"bucket": label, "signal_count": 0, "win_rate": 0.0, "avg_r": 0.0, "profit_factor": 0.0})
            continue
        b_wins = b_r[b_r > 0.0]
        b_losses = b_r[b_r <= 0.0]
        b_gw = float(np.sum(b_wins))
        b_gl = float(np.sum(np.abs(b_losses)))
        b_pf = float(b_gw / b_gl) if b_gl > MIN_EPS else (float("inf") if b_gw > 0.0 else 0.0)
        buckets.append(
            {
                "bucket": label,
                "signal_count": b_n,
                "win_rate": float(len(b_wins) / b_n),
                "avg_r": float(np.mean(b_r)),
                "profit_factor": b_pf,
            }
        )

    return {
        "signal_count": n,
        "total_signals": total_signals,
        "filled_count": filled_count,
        "unfilled_count": unfilled_count,
        "fill_rate": fill_rate,
        "win_rate": win_rate,
        "avg_r": avg_r,
        "expectancy": expectancy,
        "profit_factor": profit_factor,
        "max_drawdown_r": max_drawdown_r,
        "total_r": float(np.sum(r_vals)),
        "score_bucket_breakdown": buckets,
    }


class SignalJournal:
    """Thread-safe SQLite journal for CONFIRMED setups, BUY signals, and outcome tracking."""

    def __init__(self, db_path: str | None = None, cfg: ScanConfig | TrackerConfig | None = None) -> None:
        self.tr_cfg, self.trade_cfg, self.feat_cfg, self.bt_cfg = _resolve_all_configs(cfg)
        self.db_path = db_path or self.tr_cfg.journal_db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    signal_uid TEXT UNIQUE NOT NULL,
                    symbol TEXT NOT NULL,
                    signal_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    price REAL NOT NULL,
                    entry_low REAL,
                    entry_high REAL,
                    stop_price REAL,
                    tp1_price REAL,
                    tp2_price REAL,
                    early_score REAL NOT NULL,
                    net_score REAL NOT NULL,
                    grade TEXT,
                    reasons_for TEXT NOT NULL,
                    risks_against TEXT NOT NULL,
                    filter_states TEXT NOT NULL,
                    trade_plan_json TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS outcomes (
                    signal_id INTEGER PRIMARY KEY REFERENCES signals(id) ON DELETE CASCADE,
                    evaluated_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    first_hit TEXT NOT NULL,
                    r_multiple REAL NOT NULL,
                    filled INTEGER,
                    fill_time TEXT,
                    same_bar_conflict INTEGER,
                    mfe_15m_r REAL,
                    mae_15m_r REAL,
                    ret_15m_pct REAL,
                    mfe_30m_r REAL,
                    mae_30m_r REAL,
                    ret_30m_pct REAL,
                    mfe_60m_r REAL,
                    mae_60m_r REAL,
                    ret_60m_pct REAL,
                    mfe_4h_r REAL,
                    mae_4h_r REAL,
                    ret_4h_pct REAL,
                    mfe_max_r REAL,
                    mae_max_r REAL,
                    bars_evaluated INTEGER NOT NULL
                );
                """
            )
            # Safely migrate existing DBs missing new nullable diagnostic columns.
            cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(outcomes)").fetchall()
            }
            for col_name, col_type in (
                ("filled", "INTEGER"),
                ("fill_time", "TEXT"),
                ("same_bar_conflict", "INTEGER"),
            ):
                if col_name not in cols:
                    self._conn.execute(f"ALTER TABLE outcomes ADD COLUMN {col_name} {col_type};")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> SignalJournal:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def log_signal(
        self,
        *,
        symbol: str,
        signal_type: str,
        timestamp: datetime | str,
        price: float,
        early_score: float,
        net_score: float | None = None,
        reasons_for: Sequence[str] = (),
        risks_against: Sequence[str] = (),
        filter_states: Mapping[str, Any] | None = None,
        trade_plan: Any | None = None,
        grade: str | None = None,
    ) -> int:
        """Persist a CONFIRMED or BUY signal idempotently and return its row id."""
        sym = str(symbol).strip().upper()
        sig_type = str(signal_type).strip().upper()
        if sig_type not in ("CONFIRMED", "BUY"):
            raise ValueError(f"signal_type must be 'CONFIRMED' or 'BUY', got {signal_type!r}")

        ts_utc = _ensure_utc(timestamp)
        ts_iso = ts_utc.isoformat()
        uid = f"{sym}:{sig_type}:{ts_iso}"

        plan_dict: dict[str, Any] | None = None
        if trade_plan is not None:
            plan_dict = trade_plan.to_dict() if hasattr(trade_plan, "to_dict") else dict(trade_plan)

        entry_low = float(plan_dict["entry_low"]) if plan_dict and plan_dict.get("entry_low") else None
        entry_high = float(plan_dict["entry_high"]) if plan_dict and plan_dict.get("entry_high") else None
        stop_price = float(plan_dict["stop_price"]) if plan_dict and plan_dict.get("stop_price") else None
        tp1_price = float(plan_dict["tp1_price"]) if plan_dict and plan_dict.get("tp1_price") else None
        tp2_price = float(plan_dict["tp2_price"]) if plan_dict and plan_dict.get("tp2_price") else None
        resolved_grade = grade or (str(plan_dict.get("grade")) if plan_dict and plan_dict.get("grade") else None)
        resolved_net = float(early_score if net_score is None else net_score)
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._lock:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO signals (
                    signal_uid, symbol, signal_type, timestamp, price,
                    entry_low, entry_high, stop_price, tp1_price, tp2_price,
                    early_score, net_score, grade,
                    reasons_for, risks_against, filter_states, trade_plan_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uid,
                    sym,
                    sig_type,
                    ts_iso,
                    float(price),
                    entry_low,
                    entry_high,
                    stop_price,
                    tp1_price,
                    tp2_price,
                    float(early_score),
                    resolved_net,
                    resolved_grade,
                    _to_json(list(reasons_for)),
                    _to_json(list(risks_against)),
                    _to_json(dict(filter_states or {})),
                    _to_json(plan_dict) if plan_dict is not None else None,
                    now_iso,
                ),
            )
            self._conn.commit()
            cur = self._conn.execute("SELECT id FROM signals WHERE signal_uid = ?", (uid,))
            row = cur.fetchone()
            return int(row["id"])

    def log_confirmed(
        self,
        entry: Any,
        *,
        early_score: float | None = None,
        filter_states: Mapping[str, Any] | None = None,
    ) -> int:
        """Convenience wrapper to log a WatchlistEntry reaching CONFIRMED."""
        raw_early = float(entry.latest_score if early_score is None else early_score)
        return self.log_signal(
            symbol=entry.symbol,
            signal_type="CONFIRMED",
            timestamp=entry.last_seen_at,
            price=entry.last_price,
            early_score=raw_early,
            net_score=entry.latest_score,
            reasons_for=entry.reasons_for,
            risks_against=entry.risks_against,
            filter_states=filter_states or {"state": entry.state.value, "transition_reason": entry.transition_reason},
        )

    def log_buy_plan(
        self,
        plan: Any,
        *,
        early_score: float,
        net_score: float | None = None,
        timestamp: datetime | None = None,
        filter_states: Mapping[str, Any] | None = None,
    ) -> int:
        """Convenience wrapper to log an approved BUY TradePlan."""
        return self.log_signal(
            symbol=plan.symbol,
            signal_type="BUY",
            timestamp=timestamp or datetime.now(timezone.utc),
            price=plan.entry_mid,
            early_score=early_score,
            net_score=net_score,
            reasons_for=plan.reasons_for,
            risks_against=plan.risks_against,
            filter_states=filter_states or {"filters_passed": True},
            trade_plan=plan,
            grade=plan.grade,
        )

    def get_signals(self, signal_type: str | None = None) -> pd.DataFrame:
        """Return logged signals ordered chronologically."""
        with self._lock:
            if signal_type:
                rows = self._conn.execute(
                    "SELECT * FROM signals WHERE signal_type = ? ORDER BY timestamp ASC",
                    (signal_type.strip().upper(),),
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM signals ORDER BY timestamp ASC").fetchall()
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame([dict(r) for r in rows])

    def get_outcomes(self, signal_type: str | None = None) -> pd.DataFrame:
        """Return joined signal + outcome records, optionally filtered by signal_type."""
        with self._lock:
            if signal_type:
                rows = self._conn.execute(
                    """
                    SELECT s.symbol, s.signal_type, s.timestamp, s.price, s.early_score, s.net_score, s.grade,
                           o.*
                    FROM outcomes o
                    JOIN signals s ON s.id = o.signal_id
                    WHERE s.signal_type = ?
                    ORDER BY s.timestamp ASC
                    """,
                    (signal_type.strip().upper(),),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT s.symbol, s.signal_type, s.timestamp, s.price, s.early_score, s.net_score, s.grade,
                           o.*
                    FROM outcomes o
                    JOIN signals s ON s.id = o.signal_id
                    ORDER BY s.timestamp ASC
                    """
                ).fetchall()
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame([dict(r) for r in rows])

    def evaluate_outcomes(
        self,
        klines_by_symbol: Mapping[str, pd.DataFrame],
        cfg: ScanConfig | TrackerConfig | None = None,
        *,
        signal_type: str | None = "BUY",
    ) -> pd.DataFrame:
        """Evaluate logged signals against subsequent closed candles without erasing completed rows."""
        active_cfg = cfg or self.tr_cfg
        _, _, _, bt_cfg = _resolve_all_configs(active_cfg)
        signals_df = self.get_signals(signal_type=signal_type)
        if signals_df.empty:
            return pd.DataFrame()

        now_iso = datetime.now(timezone.utc).isoformat()
        results: list[dict[str, Any]] = []

        for _, sig in signals_df.iterrows():
            sig_id = int(sig["id"])
            sym = str(sig["symbol"]).upper()
            sig_type_str = str(sig["signal_type"]).upper()
            fut_df = klines_by_symbol.get(sym)

            entry_px = float(sig["price"])
            entry_low = float(sig["entry_low"]) if pd.notna(sig.get("entry_low")) else None
            entry_high = float(sig["entry_high"]) if pd.notna(sig.get("entry_high")) else None
            stop_px = float(sig["stop_price"]) if pd.notna(sig["stop_price"]) else entry_px * (1.0 - self.trade_cfg.min_stop_pct / PCT_SCALE)
            risk = max(entry_px - stop_px, MIN_EPS)
            tp1_px = float(sig["tp1_price"]) if pd.notna(sig["tp1_price"]) else entry_px + self.trade_cfg.tp1_rr * risk
            tp2_px = float(sig["tp2_price"]) if pd.notna(sig["tp2_price"]) else entry_px + self.trade_cfg.tp2_rr * risk

            plan_exp: str | None = None
            slip_pct: float | None = None
            tp1_close_pct: float | None = None
            if sig.get("trade_plan_json"):
                try:
                    parsed_plan = json.loads(str(sig["trade_plan_json"]))
                    if isinstance(parsed_plan, Mapping):
                        if parsed_plan.get("expiry_utc"):
                            plan_exp = str(parsed_plan["expiry_utc"])
                        if parsed_plan.get("estimated_slippage_pct") is not None:
                            slip_pct = float(parsed_plan["estimated_slippage_pct"])
                        if parsed_plan.get("tp1_close_pct") is not None:
                            tp1_close_pct = float(parsed_plan["tp1_close_pct"])
                except (ValueError, TypeError):
                    pass

            brk_lvl: float | None = None
            if sig.get("filter_states"):
                try:
                    fs = json.loads(str(sig["filter_states"]))
                    if isinstance(fs, Mapping) and fs.get("breakout_level_5m") is not None:
                        brk_lvl = float(fs["breakout_level_5m"])
                except (ValueError, TypeError):
                    pass

            req_limit = bool(bt_cfg.require_limit_fill) if sig_type_str == "BUY" else False

            with self._lock:
                existing_row = self._conn.execute(
                    "SELECT * FROM outcomes WHERE signal_id = ?",
                    (sig_id,),
                ).fetchone()

            ev = evaluate_single_outcome(
                signal_time=str(sig["timestamp"]),
                entry_price=entry_px,
                stop_price=stop_px,
                tp1_price=tp1_px,
                tp2_price=tp2_px,
                future_candles=fut_df,
                cfg=active_cfg,
                slippage_pct=slip_pct,
                tp1_close_pct=tp1_close_pct,
                entry_low=entry_low,
                entry_high=entry_high,
                plan_expiry_time=plan_exp,
                require_limit_fill=req_limit,
                breakout_level=brk_lvl,
                prior_candles=fut_df,
                apply_plan_exits=(sig_type_str == "BUY"),
            )

            # Never overwrite a previously evaluated non-INSUFFICIENT_DATA outcome with INSUFFICIENT_DATA
            # or a shorter partial candle slice.
            if existing_row is not None:
                prev = dict(existing_row)
                prev_status = str(prev.get("status", "INSUFFICIENT_DATA"))
                prev_bars = int(prev.get("bars_evaluated") or 0)
                new_status = str(ev["status"])
                new_bars = int(ev["bars_evaluated"])
                if (prev_status != "INSUFFICIENT_DATA" and (new_status == "INSUFFICIENT_DATA" or new_bars < prev_bars)) or (
                    new_status == "INSUFFICIENT_DATA" and prev_bars > new_bars
                ):
                    preserved = {
                        **prev,
                        "filled": bool(prev["filled"]) if prev.get("filled") is not None else (prev_status not in ("INSUFFICIENT_DATA", "UNFILLED_EXPIRED")),
                        "same_bar_conflict": bool(prev["same_bar_conflict"]) if prev.get("same_bar_conflict") is not None else False,
                        "signal_id": sig_id,
                        "symbol": sym,
                        "signal_type": sig_type_str,
                        "timestamp": str(sig["timestamp"]),
                        "early_score": float(sig["early_score"]),
                    }
                    results.append(preserved)
                    continue

            ev["signal_id"] = sig_id
            ev["symbol"] = sym
            ev["signal_type"] = sig_type_str
            ev["timestamp"] = str(sig["timestamp"])
            ev["early_score"] = float(sig["early_score"])
            results.append(ev)

            fill_time_iso = (
                _ensure_utc(ev["fill_time"]).isoformat() if ev.get("fill_time") is not None else None
            )

            with self._lock:
                self._conn.execute(
                    """
                    INSERT INTO outcomes (
                        signal_id, evaluated_at, status, first_hit, r_multiple,
                        filled, fill_time, same_bar_conflict,
                        mfe_15m_r, mae_15m_r, ret_15m_pct,
                        mfe_30m_r, mae_30m_r, ret_30m_pct,
                        mfe_60m_r, mae_60m_r, ret_60m_pct,
                        mfe_4h_r, mae_4h_r, ret_4h_pct,
                        mfe_max_r, mae_max_r, bars_evaluated
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(signal_id) DO UPDATE SET
                        evaluated_at = excluded.evaluated_at,
                        status = excluded.status,
                        first_hit = excluded.first_hit,
                        r_multiple = excluded.r_multiple,
                        filled = excluded.filled,
                        fill_time = excluded.fill_time,
                        same_bar_conflict = excluded.same_bar_conflict,
                        mfe_15m_r = excluded.mfe_15m_r,
                        mae_15m_r = excluded.mae_15m_r,
                        ret_15m_pct = excluded.ret_15m_pct,
                        mfe_30m_r = excluded.mfe_30m_r,
                        mae_30m_r = excluded.mae_30m_r,
                        ret_30m_pct = excluded.ret_30m_pct,
                        mfe_60m_r = excluded.mfe_60m_r,
                        mae_60m_r = excluded.mae_60m_r,
                        ret_60m_pct = excluded.ret_60m_pct,
                        mfe_4h_r = excluded.mfe_4h_r,
                        mae_4h_r = excluded.mae_4h_r,
                        ret_4h_pct = excluded.ret_4h_pct,
                        mfe_max_r = excluded.mfe_max_r,
                        mae_max_r = excluded.mae_max_r,
                        bars_evaluated = excluded.bars_evaluated
                    """,
                    (
                        sig_id,
                        now_iso,
                        ev["status"],
                        ev["first_hit"],
                        ev["r_multiple"],
                        1 if ev["filled"] else 0,
                        fill_time_iso,
                        1 if ev["same_bar_conflict"] else 0,
                        ev["mfe_15m_r"],
                        ev["mae_15m_r"],
                        ev["ret_15m_pct"],
                        ev["mfe_30m_r"],
                        ev["mae_30m_r"],
                        ev["ret_30m_pct"],
                        ev["mfe_60m_r"],
                        ev["mae_60m_r"],
                        ev["ret_60m_pct"],
                        ev["mfe_4h_r"],
                        ev["mae_4h_r"],
                        ev["ret_4h_pct"],
                        ev["mfe_max_r"],
                        ev["mae_max_r"],
                        ev["bars_evaluated"],
                    ),
                )
                self._conn.commit()

        return pd.DataFrame(results)

    def get_stats(
        self,
        cfg: ScanConfig | TrackerConfig | None = None,
        *,
        signal_type: str | None = "BUY",
    ) -> dict[str, Any]:
        """Compute aggregate performance statistics (defaults to executed BUY trades only)."""
        outcomes = self.get_outcomes(signal_type=signal_type)
        return compute_outcome_stats(outcomes, cfg or self.tr_cfg)


def evaluate_outcomes(
    journal: SignalJournal,
    klines_by_symbol: Mapping[str, pd.DataFrame],
    cfg: ScanConfig | TrackerConfig | None = None,
    *,
    signal_type: str | None = "BUY",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Top-level outcome evaluator returning (outcomes_df, stats_dict)."""
    df = journal.evaluate_outcomes(klines_by_symbol, cfg=cfg, signal_type=signal_type)
    stats = compute_outcome_stats(df, cfg or journal.tr_cfg)
    return df, stats

