"""End-to-end 7-layer scan orchestrator for Early Breakout Hunter.

Coordinates:
1) BTC market gate
2) Universe construction (/ticker/24hr + /bookTicker)
3) Cheap screen ranking (top N snapshot deltas)
4) Multi-timeframe kline feature computation (1m/5m/15m) with ThreadPoolExecutor
5) Hard trap filters & soft penalties
6) Confirmation state machine (DETECTED -> CONFIRMING -> CONFIRMED / terminal)
7) Trade plan, live depth verification, secondary depth persistence, and SQLite journal

No streamlit imports.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import time
from typing import Any

import pandas as pd

from binance_client import BinanceClient, DataFetchError
from config import ScanConfig
from features import compute_btc_context, compute_features
from tracker import SignalJournal
from trade_plan import (
    DepthPersistenceResult,
    TradePlan,
    build_trade_plan,
    check_depth_persistence,
)
from trap_filters import SoftPenalty, run_all_filters
from universe import build_universe, cheap_screen
from watchlist import SetupState, WatchlistStateMachine

logger = logging.getLogger(__name__)


@dataclass
class _SymbolEval:
    symbol: str
    df5m: pd.DataFrame
    features: dict[str, Any]
    filters_passed: bool
    reject_reasons: list[str]
    soft_penalties: list[SoftPenalty]


@dataclass
class ScanResult:
    """Structured output from a single 7-layer scanner pass."""

    scan_time_utc: datetime
    duration_sec: float
    data_health: str
    btc_context: dict[str, Any]
    universe_count: int
    screened_symbols: list[str]
    new_snapshot: pd.DataFrame
    watchlist: WatchlistStateMachine
    buy_signals: list[TradePlan] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    symbol_errors: dict[str, str] = field(default_factory=dict)
    weight_status: dict[str, Any] = field(default_factory=dict)
    evaluated_features: dict[str, dict[str, Any]] = field(default_factory=dict)


def _evaluate_candidate_symbol(
    symbol: str,
    client: BinanceClient,
    btc_ctx: dict[str, Any],
    ticker_meta: dict[str, Any],
    cfg: ScanConfig,
) -> _SymbolEval:
    """Worker routine fetching 1m/5m/15m closed klines and evaluating Layers 4 & 5."""
    df1m = client.get_klines(symbol, "1m", cfg.features.kline_limit_1m)
    df5m = client.get_klines(symbol, "5m", cfg.features.kline_limit_5m)
    df15m = client.get_klines(symbol, "15m", cfg.features.kline_limit_15m)

    features = compute_features(df1m, df5m, df15m, btc_ctx, cfg)
    if ticker_meta:
        features["price_change_24h_pct"] = ticker_meta.get("price_change_pct")
        features["spread_pct"] = ticker_meta.get("spread_pct")
        features["quote_volume_24h"] = ticker_meta.get("quote_volume")

    passed, reject_reasons, soft_penalties = run_all_filters(
        features,
        cfg,
        ticker_info=ticker_meta,
    )
    return _SymbolEval(
        symbol=symbol,
        df5m=df5m,
        features=features,
        filters_passed=passed,
        reject_reasons=reject_reasons,
        soft_penalties=soft_penalties,
    )


def run_scan(
    cfg: ScanConfig | None = None,
    *,
    client: BinanceClient | None = None,
    prev_snapshot: pd.DataFrame | None = None,
    watchlist: WatchlistStateMachine | None = None,
    journal: SignalJournal | None = None,
    now_utc: datetime | None = None,
) -> ScanResult:
    """Execute one complete Layers 1-7 scan pass safely."""
    active_cfg = cfg or ScanConfig()
    started_mono = time.monotonic()
    scan_time = now_utc or datetime.now(timezone.utc)
    if scan_time.tzinfo is None:
        scan_time = scan_time.replace(tzinfo=timezone.utc)
    else:
        scan_time = scan_time.astimezone(timezone.utc)

    active_watchlist = watchlist or WatchlistStateMachine(active_cfg)
    owns_client = client is None
    active_client = client or BinanceClient(active_cfg)

    buy_signals: list[TradePlan] = []
    rejected: list[dict[str, Any]] = []
    symbol_errors: dict[str, str] = {}
    evaluated_features: dict[str, dict[str, Any]] = {}
    klines_5m_cache: dict[str, pd.DataFrame] = {}

    try:
        # --- Layer 1: BTC Market Gate ---
        try:
            btc_df = active_client.get_klines(
                active_cfg.features.btc_symbol,
                active_cfg.features.btc_interval,
                active_cfg.features.btc_kline_limit,
            )
            btc_ctx = compute_btc_context(btc_df, active_cfg)
        except Exception as exc:
            logger.exception("Layer 1 BTC market gate fetch failed: %s", exc)
            btc_ctx = {
                "btc_available": False,
                "btc_close": float("nan"),
                "btc_ret_15m_pct": float("nan"),
                "btc_ret_1h_pct": float("nan"),
                "btc_atr_15m": float("nan"),
                "btc_atr_spike_ratio": float("nan"),
                "btc_trend": "UNKNOWN",
                "btc_dump_blocked": True,
                "btc_gate_reason": f"BTC data fetch failed: {exc}",
            }
            active_watchlist.expire_stale(now_utc=scan_time)
            return ScanResult(
                scan_time_utc=scan_time,
                duration_sec=time.monotonic() - started_mono,
                data_health="ERROR",
                btc_context=btc_ctx,
                universe_count=0,
                screened_symbols=[],
                new_snapshot=prev_snapshot.copy() if prev_snapshot is not None else pd.DataFrame(),
                watchlist=active_watchlist,
                buy_signals=[],
                rejected=[
                    {
                        "symbol": active_cfg.features.btc_symbol,
                        "stage": "Layer 1: BTC Gate",
                        "reasons": [btc_ctx["btc_gate_reason"]],
                        "early_score": 0.0,
                        "price": 0.0,
                        "price_change_24h_pct": 0.0,
                    }
                ],
                symbol_errors={"BTCUSDT": str(exc)},
                weight_status=active_client.get_weight_status(),
            )

        # --- Layer 2 & 3: Universe + Cheap Screen ---
        try:
            universe_df = build_universe(active_cfg.universe, client=active_client, now_utc=scan_time)
            top_symbols, new_snapshot = cheap_screen(prev_snapshot, universe_df, active_cfg.universe)
        except Exception as exc:
            logger.exception("Layer 2/3 universe or cheap screen failed: %s", exc)
            active_watchlist.expire_stale(now_utc=scan_time)
            return ScanResult(
                scan_time_utc=scan_time,
                duration_sec=time.monotonic() - started_mono,
                data_health="ERROR",
                btc_context=btc_ctx,
                universe_count=0,
                screened_symbols=[],
                new_snapshot=prev_snapshot.copy() if prev_snapshot is not None else pd.DataFrame(),
                watchlist=active_watchlist,
                buy_signals=[],
                rejected=[],
                symbol_errors={"UNIVERSE": str(exc)},
                weight_status=active_client.get_weight_status(),
            )

        universe_count = int(len(universe_df))

        # If Layer 1 BTC gate blocks longs, stop altcoin scanning early (save API weight).
        if bool(btc_ctx.get("btc_dump_blocked", False)):
            gate_msg = str(btc_ctx.get("btc_gate_reason", "BTC dump gate blocked longs"))
            for sym in list(active_watchlist.entries.keys()):
                entry = active_watchlist.entries[sym]
                if not entry.state.is_terminal:
                    active_watchlist.update_symbol(
                        sym,
                        {"close_5m": entry.last_price, "btc_dump_blocked": True, "btc_gate_reason": gate_msg},
                        filters_passed=False,
                        reject_reasons=[f"btc_dump_gate: {gate_msg}"],
                        now_utc=scan_time,
                    )
            active_watchlist.expire_stale(now_utc=scan_time)
            rejected.append(
                {
                    "symbol": "ALL",
                    "stage": "Layer 1: BTC Gate",
                    "reasons": [gate_msg],
                    "early_score": 0.0,
                    "price": float(btc_ctx.get("btc_close", 0.0) or 0.0),
                    "price_change_24h_pct": float(btc_ctx.get("btc_ret_1h_pct", 0.0) or 0.0),
                }
            )
            return ScanResult(
                scan_time_utc=scan_time,
                duration_sec=time.monotonic() - started_mono,
                data_health="OK",
                btc_context=btc_ctx,
                universe_count=universe_count,
                screened_symbols=top_symbols,
                new_snapshot=new_snapshot,
                watchlist=active_watchlist,
                buy_signals=[],
                rejected=rejected,
                symbol_errors={},
                weight_status=active_client.get_weight_status(),
            )

        ticker_lookup: dict[str, dict[str, Any]] = {}
        if not universe_df.empty:
            for row in universe_df.to_dict(orient="records"):
                ticker_lookup[str(row["symbol"]).upper()] = {
                    "price_change_pct": row.get("price_change_pct"),
                    "price_change_24h_pct": row.get("price_change_pct"),
                    "spread_pct": row.get("spread_pct"),
                    "quote_volume": row.get("quote_volume"),
                    "last_price": row.get("last_price"),
                }

        # Ensure any previously active (non-terminal) watchlist symbols stay monitored even if they drop out of top N.
        symbols_to_eval = list(dict.fromkeys(
            top_symbols + [
                sym
                for sym, ent in active_watchlist.entries.items()
                if not ent.state.is_terminal
            ]
        ))

        # --- Layer 4 & 5: Concurrent kline features + trap filters (6 workers) ---
        eval_results: dict[str, _SymbolEval] = {}
        workers = max(1, int(active_cfg.max_workers))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(
                    _evaluate_candidate_symbol,
                    sym,
                    active_client,
                    btc_ctx,
                    ticker_lookup.get(sym, {}),
                    active_cfg,
                ): sym
                for sym in symbols_to_eval
            }
            for fut in as_completed(future_map):
                sym = future_map[fut]
                try:
                    ev = fut.result()
                    eval_results[sym] = ev
                    evaluated_features[sym] = ev.features
                    klines_5m_cache[sym] = ev.df5m
                except DataFetchError as exc:
                    symbol_errors[sym] = str(exc)
                    logger.warning("DataFetchError for %s: %s", sym, exc)
                except Exception as exc:
                    symbol_errors[sym] = str(exc)
                    logger.exception("Unexpected error evaluating %s: %s", sym, exc)

        # --- Layer 6 & 7: State machine + Depth + Trade plan + Journal ---
        for sym in symbols_to_eval:
            ev = eval_results.get(sym)
            if ev is None:
                continue

            entry = active_watchlist.update_symbol(
                sym,
                ev.features,
                filters_passed=ev.filters_passed,
                reject_reasons=ev.reject_reasons,
                soft_penalties=ev.soft_penalties,
                df5m=ev.df5m,
                now_utc=scan_time,
            )

            if not ev.filters_passed:
                rejected.append(
                    {
                        "symbol": sym,
                        "stage": "Layer 5: Trap Filter",
                        "reasons": list(ev.reject_reasons),
                        "early_score": float(ev.features.get("early_score", 0.0)),
                        "price": float(ev.features.get("close_5m", 0.0) or 0.0),
                        "price_change_24h_pct": float(ev.features.get("price_change_24h_pct", 0.0) or 0.0),
                    }
                )
                continue

            if entry is None:
                continue

            if entry.state.is_terminal:
                rejected.append(
                    {
                        "symbol": sym,
                        "stage": f"Layer 6: {entry.state.value}",
                        "reasons": [entry.transition_reason],
                        "early_score": float(ev.features.get("early_score", 0.0)),
                        "price": float(ev.features.get("close_5m", 0.0) or 0.0),
                        "price_change_24h_pct": float(ev.features.get("price_change_24h_pct", 0.0) or 0.0),
                    }
                )
                continue

            if entry.state != SetupState.CONFIRMED:
                continue

            if journal is not None and not entry.confirmed_logged:
                journal.log_confirmed(
                    entry,
                    early_score=float(ev.features.get("early_score", 0.0)),
                    filter_states={
                        "filters_passed": True,
                        "state": entry.state.value,
                        "consecutive_clean_scans": entry.consecutive_clean_scans,
                    },
                )
                entry.confirmed_logged = True

            if entry.buy_logged and entry.cached_plan is not None:
                cached = TradePlan.from_dict(entry.cached_plan)
                if scan_time >= cached.expiry_utc:
                    active_watchlist.mark_terminal(
                        sym,
                        SetupState.EXPIRED,
                        "Approved trade plan expired before execution",
                        now_utc=scan_time,
                    )
                elif cached.approved:
                    buy_signals.append(cached)
                continue

            # Fetch live order book depth for newly CONFIRMED candidate.
            depth_info: dict[str, Any] | None = None
            dp_res: DepthPersistenceResult | None = None
            try:
                depth_info = active_client.get_depth(sym, limit=active_cfg.traps.depth_limit)
                depth_ok, depth_rejects, depth_soft = run_all_filters(
                    ev.features,
                    active_cfg,
                    ticker_info=ticker_lookup.get(sym, {}),
                    depth_info=depth_info,
                )
                if not depth_ok:
                    active_watchlist.mark_terminal(
                        sym,
                        SetupState.INVALIDATED,
                        "; ".join(depth_rejects),
                        now_utc=scan_time,
                    )
                    rejected.append(
                        {
                            "symbol": sym,
                            "stage": "Layer 5: Depth Liquidity",
                            "reasons": depth_rejects,
                            "early_score": float(ev.features.get("early_score", 0.0)),
                            "price": float(ev.features.get("close_5m", 0.0) or 0.0),
                            "price_change_24h_pct": float(ev.features.get("price_change_24h_pct", 0.0) or 0.0),
                        }
                    )
                    continue
                combined_soft = list(depth_soft)
            except Exception as exc:
                logger.warning("Depth fetch failed for %s: %s", sym, exc)
                combined_soft = list(ev.soft_penalties)

            if active_cfg.enable_depth_persistence_check:
                dp_res = check_depth_persistence(sym, active_client, active_cfg)

            plan = build_trade_plan(
                sym,
                ev.features,
                ev.df5m,
                active_cfg,
                soft_penalties=combined_soft,
                depth_info=depth_info,
                depth_persistence=dp_res,
                now_utc=scan_time,
            )

            if plan.approved:
                buy_signals.append(plan)
                entry.buy_logged = True
                entry.cached_plan = plan.to_dict()
                if journal is not None:
                    journal.log_buy_plan(
                        plan,
                        early_score=float(ev.features.get("early_score", 0.0)),
                        net_score=entry.latest_score,
                        timestamp=scan_time,
                        filter_states={
                            "filters_passed": True,
                            "state": entry.state.value,
                            "depth_spoof_warning": bool(dp_res.spoof_warning) if dp_res else False,
                            "breakout_level_5m": ev.features.get("breakout_level_5m"),
                        },
                    )
            else:
                term_state = SetupState.LATE if "entry_chasing" in plan.rejection_reason else SetupState.INVALIDATED
                active_watchlist.mark_terminal(sym, term_state, plan.rejection_reason, now_utc=scan_time)
                rejected.append(
                    {
                        "symbol": sym,
                        "stage": f"Layer 7: {plan.action}",
                        "reasons": [plan.rejection_reason],
                        "early_score": float(ev.features.get("early_score", 0.0)),
                        "price": float(ev.features.get("close_5m", 0.0) or 0.0),
                        "price_change_24h_pct": float(ev.features.get("price_change_24h_pct", 0.0) or 0.0),
                    }
                )

        active_watchlist.expire_stale(now_utc=scan_time)

        if journal is not None and klines_5m_cache:
            try:
                journal.evaluate_outcomes(klines_5m_cache, active_cfg, signal_type="BUY")
            except Exception as exc:
                logger.warning("Outcome evaluation failed: %s", exc)

        data_health = "DEGRADED" if symbol_errors else "OK"
        return ScanResult(
            scan_time_utc=scan_time,
            duration_sec=time.monotonic() - started_mono,
            data_health=data_health,
            btc_context=btc_ctx,
            universe_count=universe_count,
            screened_symbols=top_symbols,
            new_snapshot=new_snapshot,
            watchlist=active_watchlist,
            buy_signals=buy_signals,
            rejected=rejected,
            symbol_errors=symbol_errors,
            weight_status=active_client.get_weight_status(),
            evaluated_features=evaluated_features,
        )
    finally:
        if owns_client:
            active_client.close()
