"""Layer 6 confirmation state machine for Early Breakout Hunter.

Pure-Python, thread-safe, serializable per-symbol state machine tracking setups
across scans: DETECTED -> CONFIRMING -> CONFIRMED, or INVALIDATED / EXPIRED / LATE.
No streamlit imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from config import ConfirmConfig, ScanConfig, TrapConfig

PCT_SCALE = 100.0


class SetupState(str, Enum):
    """Lifecycle states for a candidate breakout setup."""

    DETECTED = "DETECTED"
    CONFIRMING = "CONFIRMING"
    CONFIRMED = "CONFIRMED"
    INVALIDATED = "INVALIDATED"
    EXPIRED = "EXPIRED"
    LATE = "LATE"

    @property
    def is_terminal(self) -> bool:
        return self in (SetupState.INVALIDATED, SetupState.EXPIRED, SetupState.LATE)


def _ensure_utc(dt: datetime | str | None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if isinstance(dt, str):
        parsed = datetime.fromisoformat(dt)
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _finite_float(mapping: Mapping[str, Any], key: str) -> float | None:
    val = mapping.get(key)
    if val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if np.isfinite(num) else None


def _resolve_configs(cfg: ScanConfig | ConfirmConfig | None) -> tuple[ConfirmConfig, TrapConfig]:
    if isinstance(cfg, ScanConfig):
        return cfg.confirm, cfg.traps
    if isinstance(cfg, ConfirmConfig):
        return cfg, TrapConfig()
    return ConfirmConfig(), TrapConfig()


def _extract_penalty_info(
    soft_penalties: Sequence[Any],
) -> tuple[float, list[str]]:
    total_pts = 0.0
    reasons: list[str] = []
    for item in soft_penalties:
        if hasattr(item, "points") and hasattr(item, "reason"):
            total_pts += float(item.points)
            reasons.append(str(item.reason))
        elif isinstance(item, Mapping):
            total_pts += float(item.get("points", 0.0) or 0.0)
            if item.get("reason"):
                reasons.append(str(item["reason"]))
    return total_pts, reasons


def _build_reasons_for(features: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []
    if features.get("is_n_candle_breakout_5m"):
        brk_pct = _finite_float(features, "breakout_pct_5m")
        if brk_pct is not None:
            reasons.append(f"Closed +{brk_pct:.2f}% above N-candle breakout high")
        else:
            reasons.append("Closed above N-candle breakout resistance")
    vol_z = _finite_float(features, "vol_zscore_5m")
    if vol_z is not None and vol_z > 0.0:
        exp_cnt = int(features.get("vol_expanded_count_3", 0) or 0)
        reasons.append(f"5m volume z-score {vol_z:.2f} ({exp_cnt}/3 recent bars expanded)")
    tb_mean = _finite_float(features, "taker_buy_ratio_mean_3")
    if tb_mean is not None:
        reasons.append(f"3-bar taker buy share {tb_mean * PCT_SCALE:.1f}%")
    rs_1h = _finite_float(features, "rel_strength_1h_vs_btc_pct")
    if rs_1h is not None and rs_1h > 0.0:
        reasons.append(f"1h relative strength +{rs_1h:.2f}% vs BTC")
    if features.get("bb_expanding"):
        reasons.append("Bollinger bandwidth expanding out of compression")
    return reasons or ["Early breakout structure holding above trigger"]


@dataclass
class WatchlistEntry:
    """Persistent state record for a single tracked breakout symbol."""

    symbol: str
    state: SetupState
    breakout_level: float
    detected_price: float
    last_price: float
    detected_at: datetime
    last_seen_at: datetime
    last_candle_time: datetime | None = None
    consecutive_clean_scans: int = 1
    hold_closes: int = 1
    retest_held: bool = False
    latest_score: float = 0.0
    peak_score: float = 0.0
    transition_reason: str = ""
    reasons_for: list[str] = field(default_factory=list)
    risks_against: list[str] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    confirmed_logged: bool = False
    buy_logged: bool = False
    cached_plan: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize entry into JSON-compatible primitives for st.session_state or SQLite."""
        return {
            "symbol": self.symbol,
            "state": self.state.value,
            "breakout_level": float(self.breakout_level),
            "detected_price": float(self.detected_price),
            "last_price": float(self.last_price),
            "detected_at": _ensure_utc(self.detected_at).isoformat(),
            "last_seen_at": _ensure_utc(self.last_seen_at).isoformat(),
            "last_candle_time": _ensure_utc(self.last_candle_time).isoformat() if self.last_candle_time else None,
            "consecutive_clean_scans": int(self.consecutive_clean_scans),
            "hold_closes": int(self.hold_closes),
            "retest_held": bool(self.retest_held),
            "latest_score": float(self.latest_score),
            "peak_score": float(self.peak_score),
            "transition_reason": str(self.transition_reason),
            "reasons_for": list(self.reasons_for),
            "risks_against": list(self.risks_against),
            "history": list(self.history),
            "confirmed_logged": bool(self.confirmed_logged),
            "buy_logged": bool(self.buy_logged),
            "cached_plan": dict(self.cached_plan) if isinstance(self.cached_plan, Mapping) else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WatchlistEntry:
        """Reconstruct WatchlistEntry from serialized dictionary."""
        last_candle_raw = data.get("last_candle_time")
        raw_plan = data.get("cached_plan")
        return cls(
            symbol=str(data["symbol"]).upper(),
            state=SetupState(str(data["state"])),
            breakout_level=float(data["breakout_level"]),
            detected_price=float(data["detected_price"]),
            last_price=float(data["last_price"]),
            detected_at=_ensure_utc(str(data["detected_at"])),
            last_seen_at=_ensure_utc(str(data["last_seen_at"])),
            last_candle_time=_ensure_utc(str(last_candle_raw)) if last_candle_raw else None,
            consecutive_clean_scans=int(data.get("consecutive_clean_scans", 1)),
            hold_closes=int(data.get("hold_closes", 1)),
            retest_held=bool(data.get("retest_held", False)),
            latest_score=float(data.get("latest_score", 0.0)),
            peak_score=float(data.get("peak_score", 0.0)),
            transition_reason=str(data.get("transition_reason", "")),
            reasons_for=[str(x) for x in data.get("reasons_for", [])],
            risks_against=[str(x) for x in data.get("risks_against", [])],
            history=[dict(h) for h in data.get("history", [])],
            confirmed_logged=bool(data.get("confirmed_logged", False)),
            buy_logged=bool(data.get("buy_logged", False)),
            cached_plan=dict(raw_plan) if isinstance(raw_plan, Mapping) else None,
        )


class WatchlistStateMachine:
    """Pure-Python confirmation state machine across consecutive scan cycles."""

    def __init__(
        self,
        cfg: ScanConfig | ConfirmConfig | None = None,
        entries: Mapping[str, WatchlistEntry] | None = None,
    ) -> None:
        self.confirm_cfg, self.trap_cfg = _resolve_configs(cfg)
        self.entries: dict[str, WatchlistEntry] = dict(entries) if entries else {}

    def get(self, symbol: str) -> WatchlistEntry | None:
        return self.entries.get(symbol.strip().upper())

    def remove(self, symbol: str) -> None:
        self.entries.pop(symbol.strip().upper(), None)

    def prune_terminal(self) -> list[str]:
        """Remove INVALIDATED, EXPIRED, and LATE symbols from active watchlist."""
        removed = [sym for sym, entry in self.entries.items() if entry.state.is_terminal]
        for sym in removed:
            del self.entries[sym]
        return removed

    def expire_stale(self, now_utc: datetime | None = None) -> list[str]:
        """Transition any non-terminal setup past state_ttl_seconds to EXPIRED."""
        now = _ensure_utc(now_utc)
        expired: list[str] = []
        for sym, entry in self.entries.items():
            if entry.state.is_terminal:
                continue
            elapsed = (now - entry.detected_at).total_seconds()
            if elapsed > float(self.confirm_cfg.state_ttl_seconds):
                self._transition(
                    entry,
                    SetupState.EXPIRED,
                    f"Setup timed out after {elapsed:.0f}s (>{self.confirm_cfg.state_ttl_seconds}s)",
                    now,
                )
                expired.append(sym)
        return expired

    def _transition(
        self,
        entry: WatchlistEntry,
        new_state: SetupState,
        reason: str,
        now: datetime,
    ) -> None:
        prev_state = entry.state
        entry.state = new_state
        entry.transition_reason = reason
        entry.last_seen_at = now
        if prev_state != new_state:
            entry.history.append(
                {
                    "at": now.isoformat(),
                    "from": prev_state.value,
                    "to": new_state.value,
                    "reason": reason,
                    "price": entry.last_price,
                    "score": entry.latest_score,
                }
            )

    def mark_terminal(
        self,
        symbol: str,
        new_state: SetupState,
        reason: str,
        now_utc: datetime | None = None,
    ) -> WatchlistEntry | None:
        """Explicitly transition an existing tracked symbol to a terminal state."""
        if not new_state.is_terminal:
            raise ValueError(f"Expected terminal SetupState, got {new_state!r}")
        entry = self.get(symbol)
        if entry is None:
            return None
        self._transition(entry, new_state, reason, _ensure_utc(now_utc))
        return entry

    def update_symbol(
        self,
        symbol: str,
        features: Mapping[str, Any],
        *,
        filters_passed: bool,
        reject_reasons: Sequence[str] = (),
        soft_penalties: Sequence[Any] = (),
        df5m: pd.DataFrame | None = None,
        now_utc: datetime | None = None,
        candle_time: datetime | None = None,
    ) -> WatchlistEntry | None:
        """Advance state machine for `symbol` on the latest scan observation."""
        sym = str(symbol).strip().upper()
        now = _ensure_utc(now_utc)
        ccfg = self.confirm_cfg
        tcfg = self.trap_cfg

        close_5m = _finite_float(features, "close_5m")
        low_5m = _finite_float(features, "low_5m")
        vwap_5m = _finite_float(features, "vwap_5m")
        rvol_5m = _finite_float(features, "rvol_5m")
        vol_z_5m = _finite_float(features, "vol_zscore_5m")
        tb_mean = _finite_float(features, "taker_buy_ratio_mean_3")
        tb_last = _finite_float(features, "taker_buy_ratio_last_5m")
        brk_level = _finite_float(features, "breakout_level_5m")

        resolved_candle_time = candle_time
        if df5m is not None and not df5m.empty:
            if close_5m is None and "close" in df5m.columns:
                close_5m = float(df5m["close"].iloc[-1])
            if low_5m is None and "low" in df5m.columns:
                low_5m = float(df5m["low"].iloc[-1])
            if resolved_candle_time is None and "open_time" in df5m.columns:
                raw_ct = pd.to_datetime(df5m["open_time"].iloc[-1], utc=True, errors="coerce")
                if pd.notna(raw_ct):
                    resolved_candle_time = raw_ct.to_pydatetime()

        penalty_pts, penalty_reasons = _extract_penalty_info(soft_penalties)
        raw_score = float(features.get("early_score", 0.0) or 0.0)
        net_score = float(np.clip(raw_score - penalty_pts, 0.0, PCT_SCALE))

        existing = self.entries.get(sym)

        # Terminal entries remain locked until pruned or explicitly removed.
        if existing is not None and existing.state.is_terminal:
            return existing

        # --- Case 1: New candidate registration (not yet tracked) ---
        if existing is None:
            if not filters_passed or close_5m is None or brk_level is None or brk_level <= 0.0:
                return None
            if not bool(features.get("is_n_candle_breakout_5m", False)):
                return None
            if close_5m < brk_level:
                return None
            if net_score < ccfg.min_detect_score:
                return None

            chase_pct = ((close_5m - brk_level) / brk_level) * PCT_SCALE
            if chase_pct > ccfg.max_chase_pct_from_trigger:
                return None

            entry = WatchlistEntry(
                symbol=sym,
                state=SetupState.DETECTED,
                breakout_level=float(brk_level),
                detected_price=float(close_5m),
                last_price=float(close_5m),
                detected_at=now,
                last_seen_at=now,
                last_candle_time=_ensure_utc(resolved_candle_time) if resolved_candle_time else None,
                consecutive_clean_scans=1,
                hold_closes=1,
                retest_held=False,
                latest_score=net_score,
                peak_score=net_score,
                transition_reason="Initial breakout closed above N-candle resistance",
                reasons_for=_build_reasons_for(features),
                risks_against=penalty_reasons or ["Unconfirmed initial scan; awaiting follow-through"],
                history=[
                    {
                        "at": now.isoformat(),
                        "from": None,
                        "to": SetupState.DETECTED.value,
                        "reason": "Initial breakout closed above N-candle resistance",
                        "price": float(close_5m),
                        "score": net_score,
                    }
                ],
            )
            self.entries[sym] = entry
            return entry

        # --- Case 2: Existing active entry (DETECTED / CONFIRMING / CONFIRMED) ---
        if close_5m is not None:
            existing.last_price = float(close_5m)
        existing.latest_score = net_score
        existing.peak_score = max(existing.peak_score, net_score)
        existing.reasons_for = _build_reasons_for(features)
        existing.risks_against = penalty_reasons or ["Standard crypto volatility and BTC correlation risk"]

        # 2a. Wall-clock timeout -> EXPIRED.
        elapsed_sec = (now - existing.detected_at).total_seconds()
        if elapsed_sec > float(ccfg.state_ttl_seconds):
            self._transition(
                existing,
                SetupState.EXPIRED,
                f"Setup timed out after {elapsed_sec:.0f}s (>{ccfg.state_ttl_seconds}s)",
                now,
            )
            return existing

        # 2b. Missing close price -> INVALIDATED (data loss).
        if close_5m is None or close_5m <= 0.0:
            self._transition(existing, SetupState.INVALIDATED, "Missing 5m close price", now)
            return existing

        # 2c. Close below breakout level -> INVALIDATED.
        min_hold_price = existing.breakout_level * (1.0 - ccfg.invalidation_below_level_pct / PCT_SCALE)
        if close_5m < min_hold_price:
            self._transition(
                existing,
                SetupState.INVALIDATED,
                f"Closed at {close_5m:.6g} below breakout level {existing.breakout_level:.6g}",
                now,
            )
            return existing

        # 2d. Loss of VWAP -> INVALIDATED.
        if vwap_5m is not None and close_5m < vwap_5m:
            self._transition(
                existing,
                SetupState.INVALIDATED,
                f"Lost 5m VWAP ({close_5m:.6g} < {vwap_5m:.6g})",
                now,
            )
            return existing

        # 2e. Volume death -> INVALIDATED.
        if rvol_5m is not None and rvol_5m < ccfg.invalidation_min_rvol:
            self._transition(
                existing,
                SetupState.INVALIDATED,
                f"Volume died (RVOL {rvol_5m:.2f} < {ccfg.invalidation_min_rvol:.2f})",
                now,
            )
            return existing

        # 2f. Chase extension -> LATE.
        chase_pct = ((close_5m - existing.breakout_level) / existing.breakout_level) * PCT_SCALE
        is_late_trap = any("late_pump" in r for r in reject_reasons)
        if chase_pct > ccfg.max_chase_pct_from_trigger or is_late_trap:
            self._transition(
                existing,
                SetupState.LATE,
                f"Price extended +{chase_pct:.2f}% above breakout trigger (>{ccfg.max_chase_pct_from_trigger:.2f}%)",
                now,
            )
            return existing

        # 2g. Hard trap rejection -> INVALIDATED.
        if not filters_passed:
            reason_str = "; ".join(reject_reasons) if reject_reasons else "Hard trap filter triggered"
            self._transition(existing, SetupState.INVALIDATED, reason_str, now)
            return existing

        # 2h. Clean scan holding above breakout level: update hold counters.
        existing.consecutive_clean_scans += 1
        existing.last_seen_at = now

        is_new_candle = True
        if resolved_candle_time is not None:
            ct_utc = _ensure_utc(resolved_candle_time)
            is_new_candle = existing.last_candle_time is None or ct_utc > existing.last_candle_time
            if is_new_candle:
                existing.hold_closes += 1
                existing.last_candle_time = ct_utc
        else:
            existing.hold_closes += 1

        # A retest only counts on a NEWLY closed candle; re-reading the breakout
        # candle itself on every 30s scan is not a retest.
        if low_5m is not None and is_new_candle:
            band_lo = existing.breakout_level * (1.0 - ccfg.retest_band_pct / PCT_SCALE)
            band_hi = existing.breakout_level * (1.0 + ccfg.retest_band_pct / PCT_SCALE)
            if band_lo <= low_5m <= band_hi and close_5m >= existing.breakout_level:
                existing.retest_held = True

        level_held = (existing.hold_closes >= ccfg.min_hold_closes) or (
            existing.retest_held and close_5m >= existing.breakout_level
        )
        vol_healthy = (
            rvol_5m is not None
            and rvol_5m >= ccfg.min_confirm_rvol
            and vol_z_5m is not None
            and vol_z_5m >= ccfg.min_confirm_vol_z
        )
        taker_healthy = (
            tb_mean is not None
            and tb_mean >= tcfg.min_taker_buy_ratio
            and tb_last is not None
            and tb_last >= tcfg.min_taker_buy_last_5m
        )
        score_ok = net_score >= ccfg.min_confirm_score

        if (
            existing.consecutive_clean_scans >= ccfg.confirm_scans
            and level_held
            and vol_healthy
            and taker_healthy
            and score_ok
        ):
            if existing.state != SetupState.CONFIRMED:
                self._transition(
                    existing,
                    SetupState.CONFIRMED,
                    f"Confirmed after {existing.consecutive_clean_scans} clean scans "
                    f"(hold_closes={existing.hold_closes}, retest_held={existing.retest_held})",
                    now,
                )
            else:
                existing.transition_reason = "Confirmed breakout holding above trigger"
            return existing

        # Not yet CONFIRMED -> transition DETECTED -> CONFIRMING (or remain CONFIRMING).
        if existing.state == SetupState.DETECTED:
            self._transition(
                existing,
                SetupState.CONFIRMING,
                f"Scan {existing.consecutive_clean_scans}/{ccfg.confirm_scans}: holding above {existing.breakout_level:.6g}",
                now,
            )
        elif existing.state == SetupState.CONFIRMING:
            if existing.hold_closes > ccfg.confirm_window_candles + 1:
                self._transition(
                    existing,
                    SetupState.EXPIRED,
                    f"Failed to confirm within {ccfg.confirm_window_candles} follow-through candles",
                    now,
                )
            else:
                existing.transition_reason = (
                    f"Scan {existing.consecutive_clean_scans}/{ccfg.confirm_scans}: awaiting full confirmation"
                )
        return existing

    def to_dict(self) -> dict[str, Any]:
        """Serialize entire watchlist state machine to a JSON-safe dictionary."""
        return {
            "entries": {sym: entry.to_dict() for sym, entry in self.entries.items()},
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any] | None,
        cfg: ScanConfig | ConfirmConfig | None = None,
    ) -> WatchlistStateMachine:
        """Restore WatchlistStateMachine from a serialized dictionary."""
        if not data or not isinstance(data, Mapping):
            return cls(cfg=cfg)
        raw_entries = data.get("entries", {})
        parsed: dict[str, WatchlistEntry] = {}
        if isinstance(raw_entries, Mapping):
            for sym, payload in raw_entries.items():
                if isinstance(payload, Mapping):
                    entry = WatchlistEntry.from_dict(payload)
                    parsed[str(sym).upper()] = entry
        return cls(cfg=cfg, entries=parsed)
