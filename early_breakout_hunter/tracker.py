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

from config import ScanConfig, TrackerConfig, TradeConfig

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
) -> dict[str, Any]:
    """Evaluate MFE/MAE at +15m/+30m/+60m/+4h and SL-vs-TP1 net R outcome.

    Uses ONLY closed candles whose open_time >= signal_time (never leaks current
    or earlier bars). Applies entry/exit slippage and taker fees from config.
    """
    tr_cfg, trade_cfg = _resolve_configs(cfg)
    sig_dt = _ensure_utc(signal_time)
    sig_ts = pd.Timestamp(sig_dt)

    slip_pct = float(tr_cfg.default_eval_slippage_pct if slippage_pct is None else slippage_pct)
    fee_rate = float(trade_cfg.fee_pct_per_side) / PCT_SCALE
    slip_rate = max(0.0, slip_pct) / PCT_SCALE
    tp1_frac = float(trade_cfg.tp1_close_pct if tp1_close_pct is None else tp1_close_pct) / PCT_SCALE
    tp1_frac = float(np.clip(tp1_frac, 0.0, 1.0))

    base_result: dict[str, Any] = {
        "status": "INSUFFICIENT_DATA",
        "first_hit": "NONE",
        "r_multiple": 0.0,
        "exit_time": None,
        "bars_evaluated": 0,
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

    df = future_candles.copy()
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True, errors="coerce")
    if "close_time" in df.columns:
        df["close_time"] = pd.to_datetime(df["close_time"], utc=True, errors="coerce")
    for col in ("high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    df = df.dropna(subset=["open_time", "high", "low", "close"]).sort_values("open_time", ascending=True)
    # Strictly future closed candles only.
    mask = df["open_time"] >= sig_ts
    if "close_time" in df.columns:
        mask &= df["close_time"].isna() | (df["close_time"] > sig_ts)
    fut = df.loc[mask].reset_index(drop=True)
    if fut.empty:
        return base_result

    # Execution price with entry slippage.
    eff_entry = float(entry_price) * (1.0 + slip_rate)
    eff_stop = float(stop_price) if (stop_price > 0.0 and stop_price < eff_entry) else eff_entry * (1.0 - trade_cfg.min_stop_pct / PCT_SCALE)
    risk = max(eff_entry - eff_stop, MIN_EPS)
    eff_tp1 = float(tp1_price) if tp1_price > eff_entry else eff_entry + trade_cfg.tp1_rr * risk
    eff_tp2 = float(tp2_price) if tp2_price > eff_tp1 else eff_entry + trade_cfg.tp2_rr * risk

    max_horizon_min = max(tr_cfg.eval_horizons_minutes)
    max_horizon_ts = sig_ts + pd.Timedelta(minutes=max_horizon_min)
    time_col = "close_time" if ("close_time" in fut.columns and fut["close_time"].notna().all()) else "open_time"
    fut_h = fut.loc[fut[time_col] <= max_horizon_ts].reset_index(drop=True)
    if fut_h.empty:
        fut_h = fut.loc[fut["open_time"] < max_horizon_ts].reset_index(drop=True)
    if fut_h.empty:
        return base_result

    base_result["bars_evaluated"] = int(len(fut_h))
    base_result["mfe_max_r"] = float(max(0.0, (float(fut_h["high"].max()) - eff_entry) / risk))
    base_result["mae_max_r"] = float(max(0.0, (eff_entry - float(fut_h["low"].min())) / risk))

    horizon_map = {15: "15m", 30: "30m", 60: "60m", 240: "4h"}
    max_observed_ts = pd.Timestamp(fut_h[time_col].iloc[-1])
    for mins in tr_cfg.eval_horizons_minutes:
        label = horizon_map.get(mins, f"{mins}m")
        cutoff = sig_ts + pd.Timedelta(minutes=mins)
        win = fut_h.loc[fut_h[time_col] <= cutoff]
        if win.empty:
            win = fut_h.loc[fut_h["open_time"] < cutoff]
        if not win.empty and max_observed_ts >= cutoff - pd.Timedelta(seconds=tr_cfg.horizon_close_tolerance_sec):
            hi_w = float(win["high"].max())
            lo_w = float(win["low"].min())
            cl_w = float(win["close"].iloc[-1])
            base_result[f"mfe_{label}_r"] = float(max(0.0, (hi_w - eff_entry) / risk))
            base_result[f"mae_{label}_r"] = float(max(0.0, (eff_entry - lo_w) / risk))
            base_result[f"ret_{label}_pct"] = float(((cl_w - eff_entry) / eff_entry) * PCT_SCALE)

    # Walk bar-by-bar to determine whether SL or TP1 hit first.
    # Conservative rule: if both SL and TP1 are touched inside the same bar, assume SL hit first.
    first_hit = "NONE"
    tp1_bar_idx: int | None = None
    exit_ts: pd.Timestamp | None = None

    for idx, row in fut_h.iterrows():
        bar_low = float(row["low"])
        bar_high = float(row["high"])
        if bar_low <= eff_stop:
            first_hit = "SL"
            exit_ts = pd.Timestamp(row[time_col])
            break
        if bar_high >= eff_tp1:
            first_hit = "TP1"
            tp1_bar_idx = int(idx)
            break

    entry_fee = eff_entry * fee_rate

    if first_hit == "SL":
        exit_px = eff_stop * (1.0 - slip_rate)
        exit_fee = exit_px * fee_rate
        net_r = ((exit_px - eff_entry) - (entry_fee + exit_fee)) / risk
        base_result["status"] = "SL_FIRST"
        base_result["first_hit"] = "SL"
        base_result["r_multiple"] = float(net_r)
        base_result["exit_time"] = exit_ts.to_pydatetime() if exit_ts is not None else None
        return base_result

    if first_hit == "TP1" and tp1_bar_idx is not None:
        # Half 1 closed at TP1 (taker fee, minimal slippage on limit TP; include conservative half-slip).
        tp1_exit_px = eff_tp1 * (1.0 - slip_rate)
        tp1_pnl = (tp1_exit_px - eff_entry) - (entry_fee + tp1_exit_px * fee_rate)

        # Half 2 moves stop to breakeven (eff_entry) and seeks TP2 across subsequent bars.
        rem_exit_px = float(fut_h["close"].iloc[-1]) * (1.0 - slip_rate)
        rem_status = "TP1_FIRST"
        rem_exit_ts = pd.Timestamp(fut_h[time_col].iloc[-1])

        for j in range(tp1_bar_idx + 1, len(fut_h)):
            row2 = fut_h.iloc[j]
            if float(row2["low"]) <= eff_entry:
                rem_exit_px = eff_entry * (1.0 - slip_rate)
                rem_exit_ts = pd.Timestamp(row2[time_col])
                break
            if float(row2["high"]) >= eff_tp2:
                rem_exit_px = eff_tp2 * (1.0 - slip_rate)
                rem_status = "TP2_AFTER_TP1"
                rem_exit_ts = pd.Timestamp(row2[time_col])
                break

        rem_pnl = (rem_exit_px - eff_entry) - (entry_fee + rem_exit_px * fee_rate)
        blended_r = (tp1_frac * tp1_pnl + (1.0 - tp1_frac) * rem_pnl) / risk
        base_result["status"] = rem_status
        base_result["first_hit"] = "TP1"
        base_result["r_multiple"] = float(blended_r)
        base_result["exit_time"] = rem_exit_ts.to_pydatetime()
        return base_result

    # Neither SL nor TP1 hit within 4h horizon: mark-to-market at horizon close.
    mtm_exit = float(fut_h["close"].iloc[-1]) * (1.0 - slip_rate)
    mtm_fee = mtm_exit * fee_rate
    net_r = ((mtm_exit - eff_entry) - (entry_fee + mtm_fee)) / risk
    base_result["status"] = "OPEN_HORIZON"
    base_result["first_hit"] = "NONE"
    base_result["r_multiple"] = float(net_r)
    base_result["exit_time"] = pd.Timestamp(fut_h[time_col].iloc[-1]).to_pydatetime()
    return base_result


def compute_outcome_stats(
    records: pd.DataFrame | Sequence[Mapping[str, Any]],
    cfg: ScanConfig | TrackerConfig | None = None,
) -> dict[str, Any]:
    """Compute win rate, avg R, expectancy, profit factor, max drawdown, and score-bucket stats."""
    tr_cfg, _ = _resolve_configs(cfg)
    df = pd.DataFrame(records) if not isinstance(records, pd.DataFrame) else records.copy()

    empty_buckets = [
        {"bucket": label, "signal_count": 0, "win_rate": 0.0, "avg_r": 0.0, "profit_factor": 0.0}
        for label, _, _ in tr_cfg.score_buckets
    ]
    if df.empty or "r_multiple" not in df.columns:
        return {
            "signal_count": 0,
            "win_rate": 0.0,
            "avg_r": 0.0,
            "expectancy": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_r": 0.0,
            "total_r": 0.0,
            "score_bucket_breakdown": empty_buckets,
        }

    if "status" in df.columns:
        df = df.loc[df["status"] != "INSUFFICIENT_DATA"].copy()
    df["r_multiple"] = pd.to_numeric(df["r_multiple"], errors="coerce")
    df = df.dropna(subset=["r_multiple"]).reset_index(drop=True)
    n = len(df)
    if n == 0:
        return {
            "signal_count": 0,
            "win_rate": 0.0,
            "avg_r": 0.0,
            "expectancy": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_r": 0.0,
            "total_r": 0.0,
            "score_bucket_breakdown": empty_buckets,
        }

    if "timestamp" in df.columns:
        df = df.sort_values("timestamp", ascending=True).reset_index(drop=True)

    r_vals = df["r_multiple"].to_numpy(dtype=np.float64)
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
    scores = pd.to_numeric(df.get("early_score"), errors="coerce") if "early_score" in df.columns else pd.Series(np.nan, index=df.index)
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
        self.tr_cfg, self.trade_cfg = _resolve_configs(cfg)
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

    def get_outcomes(self) -> pd.DataFrame:
        """Return joined signal + outcome records."""
        with self._lock:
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
        signal_type: str | None = None,
    ) -> pd.DataFrame:
        """Evaluate all logged signals against subsequent closed candles and persist results."""
        active_cfg = cfg or self.tr_cfg
        signals_df = self.get_signals(signal_type=signal_type)
        if signals_df.empty:
            return pd.DataFrame()

        now_iso = datetime.now(timezone.utc).isoformat()
        results: list[dict[str, Any]] = []

        for _, sig in signals_df.iterrows():
            sym = str(sig["symbol"]).upper()
            fut_df = klines_by_symbol.get(sym)
            entry_px = float(sig["price"])
            stop_px = float(sig["stop_price"]) if pd.notna(sig["stop_price"]) else entry_px * (1.0 - self.trade_cfg.min_stop_pct / PCT_SCALE)
            risk = max(entry_px - stop_px, MIN_EPS)
            tp1_px = float(sig["tp1_price"]) if pd.notna(sig["tp1_price"]) else entry_px + self.trade_cfg.tp1_rr * risk
            tp2_px = float(sig["tp2_price"]) if pd.notna(sig["tp2_price"]) else entry_px + self.trade_cfg.tp2_rr * risk

            ev = evaluate_single_outcome(
                signal_time=str(sig["timestamp"]),
                entry_price=entry_px,
                stop_price=stop_px,
                tp1_price=tp1_px,
                tp2_price=tp2_px,
                future_candles=fut_df,
                cfg=active_cfg,
            )
            ev["signal_id"] = int(sig["id"])
            ev["symbol"] = sym
            ev["signal_type"] = str(sig["signal_type"])
            ev["timestamp"] = str(sig["timestamp"])
            ev["early_score"] = float(sig["early_score"])
            results.append(ev)

            with self._lock:
                self._conn.execute(
                    """
                    INSERT INTO outcomes (
                        signal_id, evaluated_at, status, first_hit, r_multiple,
                        mfe_15m_r, mae_15m_r, ret_15m_pct,
                        mfe_30m_r, mae_30m_r, ret_30m_pct,
                        mfe_60m_r, mae_60m_r, ret_60m_pct,
                        mfe_4h_r, mae_4h_r, ret_4h_pct,
                        mfe_max_r, mae_max_r, bars_evaluated
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(signal_id) DO UPDATE SET
                        evaluated_at = excluded.evaluated_at,
                        status = excluded.status,
                        first_hit = excluded.first_hit,
                        r_multiple = excluded.r_multiple,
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
                        int(sig["id"]),
                        now_iso,
                        ev["status"],
                        ev["first_hit"],
                        ev["r_multiple"],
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

    def get_stats(self, cfg: ScanConfig | TrackerConfig | None = None) -> dict[str, Any]:
        """Compute aggregate performance statistics across all evaluated outcomes."""
        outcomes = self.get_outcomes()
        return compute_outcome_stats(outcomes, cfg or self.tr_cfg)


def evaluate_outcomes(
    journal: SignalJournal,
    klines_by_symbol: Mapping[str, pd.DataFrame],
    cfg: ScanConfig | TrackerConfig | None = None,
    *,
    signal_type: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Top-level outcome evaluator returning (outcomes_df, stats_dict)."""
    df = journal.evaluate_outcomes(klines_by_symbol, cfg=cfg, signal_type=signal_type)
    stats = compute_outcome_stats(df, cfg or journal.tr_cfg)
    return df, stats
