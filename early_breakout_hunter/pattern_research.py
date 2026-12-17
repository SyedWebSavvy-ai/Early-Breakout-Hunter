"""Walk-forward candle-pattern research harness for Early Breakout Hunter.

Evaluates each contextual candle detector (`bullish_engulfing`,
`pin_bar_rejection`, `inside_bar_breakout`, `strong_close_breakout`,
`failed_breakout_wick`) across multi-symbol historical klines using:
  - Stop loss via `candle_stop()` (signal-candle/base low minus ATR buffer)
  - Targets at 1.5R (TP1) / 3.0R (TP2)
  - Taker fees and slippage from ScanConfig
  - Strict 60% / 40% walk-forward split (tunes on first 60%, reports ONLY last 40%)
  - Automatic "NO EDGE - disabled" flag when OOS expectancy is not clearly positive

No streamlit imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from ta.volatility import AverageTrueRange

from candle_patterns import (
    ALL_PATTERN_NAMES,
    candle_context,
    candle_stop,
    drop_in_progress_candles,
)
from config import CandlePatternConfig, ScanConfig
from tracker import compute_outcome_stats, evaluate_single_outcome

PCT_SCALE = 100.0


def _ensure_utc_ts(ts: datetime | pd.Timestamp | str) -> pd.Timestamp:
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        return parsed.tz_localize(timezone.utc)
    return parsed.tz_convert(timezone.utc)


def _extract_symbol_df(item: pd.DataFrame | Mapping[str, pd.DataFrame] | None) -> pd.DataFrame:
    if item is None:
        return pd.DataFrame()
    if isinstance(item, pd.DataFrame):
        return item
    if isinstance(item, Mapping):
        for tf in ("5m", "15m", "1m"):
            sub = item.get(tf)
            if isinstance(sub, pd.DataFrame) and not sub.empty:
                return sub
    return pd.DataFrame()


def _prepare_research_frame(raw_df: pd.DataFrame, cp: CandlePatternConfig) -> pd.DataFrame:
    closed = drop_in_progress_candles(raw_df)
    if closed.empty:
        return pd.DataFrame()
    df = closed.drop(columns=["_orig_pos"], errors="ignore").reset_index(drop=True)
    if "close_time" in df.columns and df["close_time"].notna().all():
        df["bar_ts"] = pd.to_datetime(df["close_time"], utc=True)
    elif "open_time" in df.columns and df["open_time"].notna().all():
        df["bar_ts"] = pd.to_datetime(df["open_time"], utc=True)
    else:
        return pd.DataFrame()

    atr_win = int(cp.context_atr_period)
    if len(df) >= atr_win + 2:
        df["atr"] = (
            AverageTrueRange(
                high=df["high"],
                low=df["low"],
                close=df["close"],
                window=atr_win,
                fillna=False,
            )
            .average_true_range()
            .astype("float64")
        )
    else:
        df["atr"] = np.nan
    return df


@dataclass(frozen=True)
class PatternResearchResult:
    """Out-of-sample (final 40%) walk-forward candle pattern research report."""

    oos_start_utc: datetime
    oos_end_utc: datetime
    summary: pd.DataFrame
    oos_trades: pd.DataFrame
    selected_params: dict[str, dict[str, float]]


def _simulate_pattern_window(
    prepared_by_symbol: Mapping[str, pd.DataFrame],
    pattern_name: str,
    cp_cfg: CandlePatternConfig,
    scan_cfg: ScanConfig,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
) -> pd.DataFrame:
    """Evaluate a single pattern causally across symbols strictly within [window_start, window_end]."""
    trades: list[dict[str, Any]] = []
    horizon_bars = max(1, int(cp_cfg.research_horizon_bars))
    slip_pct = float(scan_cfg.tracker.default_eval_slippage_pct)

    for sym, df in prepared_by_symbol.items():
        if df.empty or len(df) < max(int(cp_cfg.context_breakout_lookback), int(cp_cfg.context_atr_period)) + 2:
            continue

        # Bound visible history at window_end so IS tuning never touches OOS bars.
        df_win = df.loc[df["bar_ts"] <= window_end].reset_index(drop=True)
        if len(df_win) < 5:
            continue

        ctx = candle_context(df_win, cp_cfg)
        if pattern_name not in ctx.columns:
            continue

        sig_mask = ctx[pattern_name].fillna(False).to_numpy(dtype=bool)
        bar_ts_arr = df_win["bar_ts"]
        cooldown_until: pd.Timestamp | None = None

        for i in range(len(df_win) - 1):
            if not sig_mask[i]:
                continue
            sig_ts = pd.Timestamp(bar_ts_arr.iloc[i])
            if sig_ts < window_start or sig_ts > window_end:
                continue
            if cooldown_until is not None and sig_ts <= cooldown_until:
                continue

            atr_val = float(df_win["atr"].iloc[i])
            stop_res = candle_stop(df_win, i, atr_val, cp_cfg)
            if not stop_res.approved:
                continue

            entry_px = stop_res.entry_price
            risk = stop_res.stop_distance
            tp1_px = entry_px + float(cp_cfg.research_tp1_rr) * risk
            tp2_px = entry_px + float(cp_cfg.research_tp2_rr) * risk

            fut_df = df_win.iloc[i + 1 : min(len(df_win), i + 1 + horizon_bars)].copy()
            if fut_df.empty:
                continue

            outcome = evaluate_single_outcome(
                signal_time=sig_ts,
                entry_price=entry_px,
                stop_price=stop_res.stop_price,
                tp1_price=tp1_px,
                tp2_price=tp2_px,
                future_candles=fut_df,
                cfg=scan_cfg,
                slippage_pct=slip_pct,
                tp1_close_pct=cp_cfg.research_tp1_close_pct,
                require_limit_fill=False,
                apply_plan_exits=False,
            )
            if outcome["status"] == "INSUFFICIENT_DATA":
                continue

            fwd_close = float(fut_df["close"].iloc[-1])
            fwd_ret_pct = ((fwd_close / entry_px) - 1.0) * PCT_SCALE if entry_px > 0.0 else 0.0

            exit_dt = outcome.get("exit_time")
            cooldown_until = _ensure_utc_ts(exit_dt) if exit_dt is not None else sig_ts

            trades.append(
                {
                    "pattern": pattern_name,
                    "symbol": sym,
                    "timestamp": sig_ts.isoformat(),
                    "entry_price": entry_px,
                    "stop_price": stop_res.stop_price,
                    "stop_distance_atr": stop_res.stop_distance_atr,
                    "tp1_price": tp1_px,
                    "tp2_price": tp2_px,
                    "fwd_horizon_ret_pct": float(fwd_ret_pct),
                    **outcome,
                }
            )

    return pd.DataFrame(trades)


def format_research_table(summary_df: pd.DataFrame) -> str:
    """Format out-of-sample pattern research metrics as a readable plain-text table."""
    if summary_df is None or summary_df.empty:
        return "No out-of-sample pattern results to report."

    headers = ["Pattern", "Count", "WinRate", "AvgR", "Expectancy", "PF", "AvgFwdRet%", "Status"]
    rows: list[list[str]] = []
    for _, row in summary_df.iterrows():
        pf_val = float(row["profit_factor"])
        pf_str = "inf" if pf_val == float("inf") else f"{pf_val:.2f}"
        rows.append(
            [
                str(row["pattern"]),
                str(int(row["count"])),
                f"{float(row['win_rate']) * 100.0:.1f}%",
                f"{float(row['avg_r']):+.3f}R",
                f"{float(row['expectancy']):+.3f}R",
                pf_str,
                f"{float(row['avg_forward_ret_pct']):+.2f}%",
                str(row["status"]),
            ]
        )

    widths = [max(len(headers[c]), *(len(r[c]) for r in rows)) for c in range(len(headers))]
    sep = " | "
    lines = [
        sep.join(headers[c].ljust(widths[c]) for c in range(len(headers))),
        "-+-".join("-" * widths[c] for c in range(len(headers))),
    ]
    for r in rows:
        lines.append(sep.join(r[c].ljust(widths[c]) for c in range(len(headers))))
    return "\n".join(lines)


def print_research_report(result: PatternResearchResult) -> str:
    """Print the out-of-sample research table to stdout and return the formatted string."""
    header = (
        f"Candle Pattern Walk-Forward OOS Report "
        f"({result.oos_start_utc.isoformat()} -> {result.oos_end_utc.isoformat()})"
    )
    table = format_research_table(result.summary)
    full = f"{header}\n{table}"
    print(full)
    return full


def run_pattern_research(
    klines_by_symbol: Mapping[str, pd.DataFrame | Mapping[str, pd.DataFrame]],
    cfg: ScanConfig | None = None,
    *,
    patterns: Sequence[str] = ALL_PATTERN_NAMES,
    tune_in_sample: bool = True,
    print_table: bool = False,
) -> PatternResearchResult:
    """Run 60/40 walk-forward research per contextual candle pattern across multiple symbols.

    Tunes thresholds strictly inside the first 60% in-sample window, evaluates and
    reports metrics strictly on the final 40% out-of-sample window, and flags any
    pattern without clearly positive OOS expectancy as "NO EDGE - disabled".
    """
    scan_cfg = cfg or ScanConfig()
    cp_base = scan_cfg.candle_patterns

    prepared: dict[str, pd.DataFrame] = {}
    all_timestamps: set[pd.Timestamp] = set()
    for sym, raw_item in klines_by_symbol.items():
        raw_df = _extract_symbol_df(raw_item)
        prep = _prepare_research_frame(raw_df, cp_base)
        if not prep.empty:
            prepared[str(sym).strip().upper()] = prep
            all_timestamps.update(prep["bar_ts"].tolist())

    timeline = sorted(all_timestamps)
    summary_cols = [
        "pattern",
        "count",
        "win_rate",
        "avg_r",
        "expectancy",
        "profit_factor",
        "avg_forward_ret_pct",
        "max_drawdown_r",
        "status",
    ]
    if len(timeline) < 30 or not prepared:
        now_utc = datetime.now(timezone.utc)
        empty_summary = pd.DataFrame(
            [
                {
                    "pattern": p,
                    "count": 0,
                    "win_rate": 0.0,
                    "avg_r": 0.0,
                    "expectancy": 0.0,
                    "profit_factor": 0.0,
                    "avg_forward_ret_pct": 0.0,
                    "max_drawdown_r": 0.0,
                    "status": "NO EDGE - disabled",
                }
                for p in patterns
            ],
            columns=summary_cols,
        )
        res = PatternResearchResult(
            oos_start_utc=now_utc,
            oos_end_utc=now_utc,
            summary=empty_summary,
            oos_trades=pd.DataFrame(),
            selected_params={},
        )
        if print_table:
            print_research_report(res)
        return res

    split_idx = int(len(timeline) * cp_base.research_in_sample_ratio)
    split_idx = max(20, min(split_idx, len(timeline) - 5))

    is_start = timeline[0]
    is_end = timeline[split_idx - 1]
    oos_start = timeline[split_idx]
    oos_end = timeline[-1]

    summary_rows: list[dict[str, Any]] = []
    oos_trade_frames: list[pd.DataFrame] = []
    selected_params: dict[str, dict[str, float]] = {}

    for pat in patterns:
        chosen_cp = cp_base
        if tune_in_sample and is_end > is_start:
            best_obj = float("-inf")
            best_cp = cp_base
            for rvol_th in cp_base.research_tune_rvol_grid:
                for tb_th in cp_base.research_tune_taker_buy_grid:
                    cand_cp = replace(
                        cp_base,
                        context_min_rvol=float(rvol_th),
                        context_min_taker_buy_ratio=float(tb_th),
                    )
                    is_trades = _simulate_pattern_window(
                        prepared,
                        pat,
                        cand_cp,
                        scan_cfg,
                        is_start,
                        is_end,
                    )
                    is_stats = compute_outcome_stats(is_trades, scan_cfg.tracker)
                    if is_stats["signal_count"] >= cp_base.research_tune_min_trades:
                        obj = is_stats["expectancy"] - cp_base.research_tune_dd_penalty * is_stats["max_drawdown_r"]
                        if obj > best_obj:
                            best_obj = obj
                            best_cp = cand_cp
            chosen_cp = best_cp

        selected_params[pat] = {
            "context_min_rvol": float(chosen_cp.context_min_rvol),
            "context_min_taker_buy_ratio": float(chosen_cp.context_min_taker_buy_ratio),
        }

        oos_trades = _simulate_pattern_window(
            prepared,
            pat,
            chosen_cp,
            scan_cfg,
            oos_start,
            oos_end,
        )
        if not oos_trades.empty:
            oos_trade_frames.append(oos_trades)

        oos_stats = compute_outcome_stats(oos_trades, scan_cfg.tracker)
        count = int(oos_stats["signal_count"])
        win_rate = float(oos_stats["win_rate"])
        avg_r = float(oos_stats["avg_r"])
        expectancy = float(oos_stats["expectancy"])
        profit_factor = float(oos_stats["profit_factor"])
        max_dd_r = float(oos_stats["max_drawdown_r"])
        avg_fwd_ret = (
            float(pd.to_numeric(oos_trades["fwd_horizon_ret_pct"], errors="coerce").mean())
            if not oos_trades.empty and "fwd_horizon_ret_pct" in oos_trades.columns
            else 0.0
        )

        has_edge = (
            count >= cp_base.research_min_oos_trades
            and expectancy >= cp_base.research_min_oos_expectancy
            and profit_factor >= cp_base.research_min_oos_profit_factor
        )
        status = "ACTIVE (EDGE)" if has_edge else "NO EDGE - disabled"

        summary_rows.append(
            {
                "pattern": pat,
                "count": count,
                "win_rate": win_rate,
                "avg_r": avg_r,
                "expectancy": expectancy,
                "profit_factor": profit_factor,
                "avg_forward_ret_pct": avg_fwd_ret,
                "max_drawdown_r": max_dd_r,
                "status": status,
            }
        )

    all_oos_trades = pd.concat(oos_trade_frames, ignore_index=True) if oos_trade_frames else pd.DataFrame()
    summary_df = pd.DataFrame(summary_rows, columns=summary_cols)
    result = PatternResearchResult(
        oos_start_utc=oos_start.to_pydatetime(),
        oos_end_utc=oos_end.to_pydatetime(),
        summary=summary_df,
        oos_trades=all_oos_trades,
        selected_params=selected_params,
    )
    if print_table:
        print_research_report(result)
    return result
