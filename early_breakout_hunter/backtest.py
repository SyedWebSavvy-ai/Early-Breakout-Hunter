"""Causal walk-forward historical backtester for Early Breakout Hunter.

Replays the exact Layer 1 + Layer 4 + Layer 5 + Layer 6 + Layer 7 pipeline over
historical closed 5m/15m (and optional 1m) klines using `slice_as_of(df, ts)`
to strictly prevent look-ahead leakage. Tunes parameters ONLY on the first 60%
of the timeline and reports performance ONLY on the final 40% out-of-sample split.
No streamlit imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from binance_client import BinanceClient
from config import ScanConfig
from features import compute_btc_context, compute_features
from tracker import compute_outcome_stats, evaluate_single_outcome
from trade_plan import build_trade_plan
from trap_filters import run_all_filters
from watchlist import SetupState, WatchlistStateMachine


def _ensure_utc_ts(ts: datetime | pd.Timestamp | str) -> pd.Timestamp:
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        return parsed.tz_localize(timezone.utc)
    return parsed.tz_convert(timezone.utc)


def download_historical_klines(
    symbols: Sequence[str],
    start_time: datetime | pd.Timestamp | str,
    end_time: datetime | pd.Timestamp | str | None = None,
    cfg: ScanConfig | None = None,
    *,
    intervals: Sequence[str] = ("5m", "15m"),
    client: BinanceClient | None = None,
    use_cache: bool = True,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Download and cache paginated closed historical klines for walk-forward backtests."""
    active_cfg = cfg or ScanConfig()
    owns_client = client is None
    active_client = client or BinanceClient(active_cfg)
    clean_symbols = list(
        dict.fromkeys(
            [s.strip().upper() for s in symbols if str(s).strip()] + [active_cfg.features.btc_symbol.upper()]
        )
    )
    out: dict[str, dict[str, pd.DataFrame]] = {}
    try:
        btc_sym = active_cfg.features.btc_symbol.upper()
        for sym in clean_symbols:
            req_intervals = (
                [active_cfg.features.btc_interval]
                if sym == btc_sym and active_cfg.features.btc_interval not in intervals
                else list(intervals)
            )
            tf_map: dict[str, pd.DataFrame] = {}
            for interval in req_intervals:
                tf_map[interval] = active_client.get_historical_klines(
                    sym,
                    interval,
                    start_time=start_time,
                    end_time=end_time,
                    cache_dir=active_cfg.backtest.history_cache_dir,
                    use_cache=use_cache,
                )
            out[sym] = tf_map
        return out
    finally:
        if owns_client:
            active_client.close()


def slice_as_of(df: pd.DataFrame | None, timestamp: datetime | pd.Timestamp | str) -> pd.DataFrame:
    """Return ONLY closed candles whose close_time <= timestamp (zero future leakage)."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame(columns=list(df.columns)) if isinstance(df, pd.DataFrame) else pd.DataFrame()

    cutoff = _ensure_utc_ts(timestamp)
    out = df.copy()
    if "close_time" not in out.columns:
        raise ValueError("DataFrame passed to slice_as_of must contain 'close_time'")

    out["close_time"] = pd.to_datetime(out["close_time"], utc=True, errors="coerce")
    if "open_time" in out.columns:
        out["open_time"] = pd.to_datetime(out["open_time"], utc=True, errors="coerce")

    sliced = out.loc[out["close_time"].notna() & (out["close_time"] <= cutoff)].copy()
    if sliced.empty:
        return sliced.reset_index(drop=True)
    sort_col = "open_time" if "open_time" in sliced.columns else "close_time"
    return sliced.sort_values(sort_col, ascending=True).reset_index(drop=True)


@dataclass(frozen=True)
class WalkForwardResult:
    """Out-of-sample (last 40%) walk-forward backtest report. Never exposes IS numbers as proof."""

    oos_start_utc: datetime
    oos_end_utc: datetime
    oos_stats: dict[str, Any]
    oos_trades: pd.DataFrame
    selected_params: dict[str, Any]
    tuned_on_in_sample: bool


def _collect_timeline(
    klines_by_symbol: Mapping[str, Mapping[str, pd.DataFrame]],
    btc_symbol: str,
) -> list[pd.Timestamp]:
    """Build sorted unique 5m close_time grid across non-BTC symbols."""
    ts_set: set[pd.Timestamp] = set()
    for sym, tf_map in klines_by_symbol.items():
        if sym.upper() == btc_symbol.upper():
            continue
        df5m = tf_map.get("5m")
        if df5m is None or df5m.empty or "close_time" not in df5m.columns:
            continue
        close_times = pd.to_datetime(df5m["close_time"], utc=True, errors="coerce").dropna()
        ts_set.update(close_times.tolist())
    return sorted(ts_set)


def _replay_window(
    symbols: Sequence[str],
    klines_by_symbol: Mapping[str, Mapping[str, pd.DataFrame]],
    timeline: Sequence[pd.Timestamp],
    eval_start_ts: pd.Timestamp,
    eval_end_ts: pd.Timestamp,
    cfg: ScanConfig,
) -> pd.DataFrame:
    """Causal replay emitting trades only within [eval_start_ts, eval_end_ts]."""
    btc_sym = cfg.features.btc_symbol.upper()
    btc_15m_full = klines_by_symbol.get(btc_sym, {}).get("15m")

    has_any_1m = any(
        tf_map.get("1m") is not None and not tf_map["1m"].empty
        for sym, tf_map in klines_by_symbol.items()
        if sym.upper() != btc_sym
    )
    active_cfg = (
        cfg
        if has_any_1m
        else replace(cfg, features=replace(cfg.features, require_1m_history=False))
    )

    sm = WatchlistStateMachine(active_cfg)
    cooldown_until: dict[str, pd.Timestamp] = {}
    trades: list[dict[str, Any]] = []

    replay_times = [t for t in timeline if eval_start_ts <= t <= eval_end_ts]
    if not replay_times:
        return pd.DataFrame()

    for ts in replay_times:
        btc_15m_slice = slice_as_of(btc_15m_full, ts)
        btc_ctx = compute_btc_context(btc_15m_slice, active_cfg)
        now_dt = ts.to_pydatetime()

        for raw_sym in symbols:
            sym = raw_sym.strip().upper()
            if sym == btc_sym:
                continue

            cd_ts = cooldown_until.get(sym)
            if cd_ts is not None and ts <= cd_ts:
                continue

            tf_map = klines_by_symbol.get(sym, {})
            df5m_full = tf_map.get("5m")
            df15m_full = tf_map.get("15m")
            df1m_full = tf_map.get("1m")
            if df5m_full is None or df15m_full is None:
                continue

            df5m_slice = slice_as_of(df5m_full, ts)
            if len(df5m_slice) < active_cfg.backtest.min_warmup_bars_5m:
                continue
            df15m_slice = slice_as_of(df15m_full, ts)
            df1m_slice = slice_as_of(df1m_full, ts) if df1m_full is not None else None

            features = compute_features(df1m_slice, df5m_slice, df15m_slice, btc_ctx, active_cfg)
            causal_ticker: dict[str, Any] | None = None
            bars_24h = int(active_cfg.backtest.bars_24h_5m)
            if len(df5m_slice) >= bars_24h + 1:
                px_now = float(df5m_slice["close"].iloc[-1])
                px_24h = float(df5m_slice["close"].iloc[-(bars_24h + 1)])
                if px_24h > 0.0:
                    causal_ticker = {"price_change_24h_pct": ((px_now / px_24h) - 1.0) * 100.0}
            passed, reject_reasons, soft_penalties = run_all_filters(
                features,
                active_cfg,
                ticker_info=causal_ticker,
            )

            entry = sm.update_symbol(
                sym,
                features,
                filters_passed=passed,
                reject_reasons=reject_reasons,
                soft_penalties=soft_penalties,
                df5m=df5m_slice,
                now_utc=now_dt,
            )
            if entry is None:
                continue
            if entry.state.is_terminal:
                sm.remove(sym)
                continue
            if entry.state != SetupState.CONFIRMED:
                continue

            plan = build_trade_plan(
                sym,
                features,
                df5m_slice,
                active_cfg,
                soft_penalties=soft_penalties,
                now_utc=now_dt,
            )
            if not plan.approved:
                sm.remove(sym)
                continue

            raw_brk = features.get("breakout_level_5m")
            brk_lvl = float(raw_brk) if raw_brk is not None and np.isfinite(raw_brk) and float(raw_brk) > 0.0 else None

            # Evaluate trade outcome strictly on candles after `ts` (bounded by eval_end_ts so IS tuning never touches OOS!).
            bounded_future = slice_as_of(df5m_full, eval_end_ts)
            outcome = evaluate_single_outcome(
                signal_time=now_dt,
                entry_price=plan.entry_mid,
                stop_price=plan.stop_price,
                tp1_price=plan.tp1_price,
                tp2_price=plan.tp2_price,
                future_candles=bounded_future,
                cfg=active_cfg,
                slippage_pct=plan.estimated_slippage_pct,
                tp1_close_pct=plan.tp1_close_pct,
                entry_low=plan.entry_low,
                entry_high=plan.entry_high,
                plan_expiry_time=plan.expiry_utc,
                require_limit_fill=active_cfg.backtest.require_limit_fill,
                breakout_level=brk_lvl,
                prior_candles=df5m_slice,
                apply_plan_exits=True,
            )

            exit_dt = outcome.get("exit_time")
            exit_ts = _ensure_utc_ts(exit_dt) if exit_dt is not None else ts
            cooldown_until[sym] = exit_ts + pd.Timedelta(minutes=5 * active_cfg.backtest.reentry_cooldown_bars_5m)
            sm.remove(sym)

            trades.append(
                {
                    "symbol": sym,
                    "timestamp": now_dt.isoformat(),
                    "entry_low": plan.entry_low,
                    "entry_high": plan.entry_high,
                    "entry_mid": plan.entry_mid,
                    "stop_price": plan.stop_price,
                    "tp1_price": plan.tp1_price,
                    "tp2_price": plan.tp2_price,
                    "grade": plan.grade,
                    "early_score": float(features.get("early_score", 0.0)),
                    "rr_to_resistance": plan.rr_to_resistance,
                    "net_rr": plan.net_rr,
                    "estimated_slippage_pct": plan.estimated_slippage_pct,
                    **outcome,
                }
            )

    return pd.DataFrame(trades)


def run_walk_forward_backtest(
    symbols: Sequence[str],
    klines_by_symbol: Mapping[str, Mapping[str, pd.DataFrame]],
    cfg: ScanConfig | None = None,
    *,
    tune_in_sample: bool = True,
) -> WalkForwardResult:
    """Run causal walk-forward backtest: tune ONLY on first 60%, report ONLY on last 40%."""
    base_cfg = cfg or ScanConfig()
    timeline = _collect_timeline(klines_by_symbol, base_cfg.features.btc_symbol)
    if len(timeline) < base_cfg.backtest.min_warmup_bars_5m + 10:
        now_utc = datetime.now(timezone.utc)
        return WalkForwardResult(
            oos_start_utc=now_utc,
            oos_end_utc=now_utc,
            oos_stats=compute_outcome_stats(pd.DataFrame(), base_cfg.tracker),
            oos_trades=pd.DataFrame(),
            selected_params={
                "min_confirm_score": base_cfg.confirm.min_confirm_score,
                "min_reward_risk_ratio": base_cfg.trade.min_reward_risk_ratio,
            },
            tuned_on_in_sample=False,
        )

    split_idx = int(len(timeline) * base_cfg.backtest.in_sample_ratio)
    split_idx = max(base_cfg.backtest.min_warmup_bars_5m, min(split_idx, len(timeline) - 2))

    is_start = timeline[base_cfg.backtest.min_warmup_bars_5m - 1]
    is_end = timeline[split_idx - 1]
    oos_start = timeline[split_idx]
    oos_end = timeline[-1]

    chosen_cfg = base_cfg
    tuned = False
    if tune_in_sample and is_end > is_start:
        best_objective = float("-inf")
        best_cfg = base_cfg
        for score_th in base_cfg.backtest.tune_min_confirm_scores:
            for rr_th in base_cfg.backtest.tune_min_rr_ratios:
                cand_cfg = replace(
                    base_cfg,
                    confirm=replace(base_cfg.confirm, min_confirm_score=score_th),
                    trade=replace(base_cfg.trade, min_reward_risk_ratio=rr_th),
                )
                is_trades = _replay_window(symbols, klines_by_symbol, timeline, is_start, is_end, cand_cfg)
                is_stats = compute_outcome_stats(is_trades, cand_cfg.tracker)
                if is_stats["signal_count"] >= base_cfg.backtest.tune_min_trades:
                    # Select purely internally on IS expectancy minus drawdown penalty; never surface IS stats.
                    objective = is_stats["expectancy"] - base_cfg.backtest.tune_drawdown_penalty_weight * is_stats["max_drawdown_r"]
                    if objective > best_objective:
                        best_objective = objective
                        best_cfg = cand_cfg
                        tuned = True
        chosen_cfg = best_cfg

    # Report results ONLY on the final 40% out-of-sample window.
    oos_trades = _replay_window(symbols, klines_by_symbol, timeline, oos_start, oos_end, chosen_cfg)
    oos_stats = compute_outcome_stats(oos_trades, chosen_cfg.tracker)

    return WalkForwardResult(
        oos_start_utc=oos_start.to_pydatetime(),
        oos_end_utc=oos_end.to_pydatetime(),
        oos_stats=oos_stats,
        oos_trades=oos_trades,
        selected_params={
            "min_confirm_score": chosen_cfg.confirm.min_confirm_score,
            "min_reward_risk_ratio": chosen_cfg.trade.min_reward_risk_ratio,
        },
        tuned_on_in_sample=tuned,
    )
