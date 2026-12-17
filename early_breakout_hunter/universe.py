"""Layer 2 (Universe construction) and Layer 3 (Cheap screen ranking).

Uses a single /ticker/24hr call and a single /ticker/bookTicker call to build
an eligible SPOT universe, then ranks candidates across scan snapshots using
recent quoteVolume deltas relative to 24h average rate, price change, and trade
activity. No streamlit imports.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from binance_client import (
    BOOK_TICKER_COLUMNS,
    TICKER_24H_COLUMNS,
    BinanceClient,
)
from config import ScanConfig, UniverseConfig

UNIVERSE_COLUMNS: tuple[str, ...] = (
    "symbol",
    "base_asset",
    "quote_asset",
    "last_price",
    "bid_price",
    "ask_price",
    "mid_price",
    "spread_pct",
    "price_change",
    "price_change_pct",
    "volume",
    "quote_volume",
    "count",
    "open_time",
    "close_time",
    "snapshot_time",
)

SCREEN_COLUMNS: tuple[str, ...] = UNIVERSE_COLUMNS + (
    "delta_quote_volume",
    "recent_qv_per_sec",
    "avg_qv_per_sec",
    "vol_accel",
    "delta_price_pct",
    "screen_score",
    "screen_rank",
)


def _empty_universe_frame() -> pd.DataFrame:
    """Return an empty universe DataFrame with canonical dtypes."""
    return pd.DataFrame(
        {
            "symbol": pd.Series(dtype="object"),
            "base_asset": pd.Series(dtype="object"),
            "quote_asset": pd.Series(dtype="object"),
            "last_price": pd.Series(dtype="float64"),
            "bid_price": pd.Series(dtype="float64"),
            "ask_price": pd.Series(dtype="float64"),
            "mid_price": pd.Series(dtype="float64"),
            "spread_pct": pd.Series(dtype="float64"),
            "price_change": pd.Series(dtype="float64"),
            "price_change_pct": pd.Series(dtype="float64"),
            "volume": pd.Series(dtype="float64"),
            "quote_volume": pd.Series(dtype="float64"),
            "count": pd.Series(dtype="int64"),
            "open_time": pd.Series(dtype="datetime64[ns, UTC]"),
            "close_time": pd.Series(dtype="datetime64[ns, UTC]"),
            "snapshot_time": pd.Series(dtype="datetime64[ns, UTC]"),
        }
    )


def _normalize_ticker_24h(data: pd.DataFrame | Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Normalize either Binance raw ticker dicts or pre-normalized DataFrames."""
    if isinstance(data, pd.DataFrame):
        if data.empty:
            return pd.DataFrame(columns=list(TICKER_24H_COLUMNS))
        df = data.copy()
    else:
        rows = list(data)
        if not rows:
            return pd.DataFrame(columns=list(TICKER_24H_COLUMNS))
        df = pd.DataFrame(rows)

    if "symbol" not in df.columns:
        return pd.DataFrame(columns=list(TICKER_24H_COLUMNS))

    def _pick(snake: str, camel: str) -> pd.Series:
        if snake in df.columns:
            return df[snake]
        if camel in df.columns:
            return df[camel]
        return pd.Series(np.nan, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    out["price_change"] = pd.to_numeric(_pick("price_change", "priceChange"), errors="coerce").astype("float64")
    out["price_change_pct"] = pd.to_numeric(_pick("price_change_pct", "priceChangePercent"), errors="coerce").astype("float64")
    out["weighted_avg_price"] = pd.to_numeric(_pick("weighted_avg_price", "weightedAvgPrice"), errors="coerce").astype("float64")
    out["last_price"] = pd.to_numeric(_pick("last_price", "lastPrice"), errors="coerce").astype("float64")
    out["open_price"] = pd.to_numeric(_pick("open_price", "openPrice"), errors="coerce").astype("float64")
    out["high_price"] = pd.to_numeric(_pick("high_price", "highPrice"), errors="coerce").astype("float64")
    out["low_price"] = pd.to_numeric(_pick("low_price", "lowPrice"), errors="coerce").astype("float64")
    out["volume"] = pd.to_numeric(_pick("volume", "volume"), errors="coerce").astype("float64")
    out["quote_volume"] = pd.to_numeric(_pick("quote_volume", "quoteVolume"), errors="coerce").astype("float64")
    out["count"] = pd.to_numeric(_pick("count", "count"), errors="coerce").fillna(0).astype("int64")

    for snake, camel in (("open_time", "openTime"), ("close_time", "closeTime")):
        raw_ts = _pick(snake, camel)
        if pd.api.types.is_datetime64_any_dtype(raw_ts):
            out[snake] = pd.to_datetime(raw_ts, utc=True)
        else:
            out[snake] = pd.to_datetime(pd.to_numeric(raw_ts, errors="coerce"), unit="ms", utc=True)

    # Preserve optional listing_time / onboardDate if provided in synthetic or enriched inputs.
    for opt_col in ("listing_time", "onboard_date", "onboardDate"):
        if opt_col in df.columns:
            raw_opt = df[opt_col]
            if pd.api.types.is_datetime64_any_dtype(raw_opt):
                out["listing_time"] = pd.to_datetime(raw_opt, utc=True)
            else:
                out["listing_time"] = pd.to_datetime(pd.to_numeric(raw_opt, errors="coerce"), unit="ms", utc=True)
            break

    return out


def _normalize_book_ticker(data: pd.DataFrame | Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Normalize either Binance raw bookTicker dicts or pre-normalized DataFrames."""
    if isinstance(data, pd.DataFrame):
        if data.empty:
            return pd.DataFrame(columns=list(BOOK_TICKER_COLUMNS))
        df = data.copy()
    else:
        rows = list(data)
        if not rows:
            return pd.DataFrame(columns=list(BOOK_TICKER_COLUMNS))
        df = pd.DataFrame(rows)

    if "symbol" not in df.columns:
        return pd.DataFrame(columns=list(BOOK_TICKER_COLUMNS))

    def _pick(snake: str, camel: str) -> pd.Series:
        if snake in df.columns:
            return df[snake]
        if camel in df.columns:
            return df[camel]
        return pd.Series(np.nan, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    out["bid_price"] = pd.to_numeric(_pick("bid_price", "bidPrice"), errors="coerce").astype("float64")
    out["bid_qty"] = pd.to_numeric(_pick("bid_qty", "bidQty"), errors="coerce").astype("float64")
    out["ask_price"] = pd.to_numeric(_pick("ask_price", "askPrice"), errors="coerce").astype("float64")
    out["ask_qty"] = pd.to_numeric(_pick("ask_qty", "askQty"), errors="coerce").astype("float64")
    return out


def _is_leveraged_base(base_series: pd.Series, cfg: UniverseConfig) -> pd.Series:
    """Vectorized check for leveraged token base assets while protecting known real tokens."""
    if base_series.empty:
        return pd.Series(dtype="bool")
    has_suffix = base_series.str.endswith(cfg.leveraged_suffixes, na=False)
    is_whitelisted = base_series.isin(cfg.known_non_leveraged_bases)
    return has_suffix & ~is_whitelisted


def build_universe(
    cfg: UniverseConfig,
    client: BinanceClient | None = None,
    *,
    ticker_24h: pd.DataFrame | Sequence[Mapping[str, Any]] | None = None,
    book_ticker: pd.DataFrame | Sequence[Mapping[str, Any]] | None = None,
    listing_times_utc: Mapping[str, datetime] | None = None,
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    """Build the Layer 2 eligible SPOT universe using 1 ticker_24h + 1 bookTicker call.

    Excludes:
    - Non-quote_asset pairs (non-USDT)
    - Stablecoins and fiat-pegged base assets
    - Leveraged tokens (UP/DOWN/BULL/BEAR)
    - Pairs younger than cfg.min_listing_age_days (when listing metadata is available)
      or with incomplete < 23h rolling 24h windows
    - Pairs with 24h quote volume < cfg.min_quote_volume_24h ($3M)
    - Pairs with trade count < cfg.min_trade_count_24h
    - Pairs with bid-ask spread > cfg.max_spread_pct (0.15%) or invalid quotes

    No price cap is applied.
    """
    current_utc = now_utc or datetime.now(timezone.utc)
    if current_utc.tzinfo is None:
        current_utc = current_utc.replace(tzinfo=timezone.utc)
    else:
        current_utc = current_utc.astimezone(timezone.utc)

    owns_client = client is None and (ticker_24h is None or book_ticker is None)
    active_client = client
    if owns_client:
        active_client = BinanceClient(ScanConfig(universe=cfg))

    try:
        if ticker_24h is None:
            assert active_client is not None
            raw_ticker = active_client.get_ticker_24h()
        else:
            raw_ticker = ticker_24h

        if book_ticker is None:
            assert active_client is not None
            raw_book = active_client.get_book_ticker()
        else:
            raw_book = book_ticker
    finally:
        if owns_client and active_client is not None:
            active_client.close()

    t24 = _normalize_ticker_24h(raw_ticker)
    bt = _normalize_book_ticker(raw_book)
    if t24.empty or bt.empty:
        return _empty_universe_frame()

    t24 = t24.drop_duplicates(subset=["symbol"], keep="last")
    bt = bt.drop_duplicates(subset=["symbol"], keep="last")

    merged = t24.merge(bt, on="symbol", how="inner")
    if merged.empty:
        return _empty_universe_frame()

    quote = cfg.quote_asset.strip().upper()
    quote_len = len(quote)
    is_quote_pair = merged["symbol"].str.endswith(quote, na=False) & (merged["symbol"].str.len() > quote_len)
    merged = merged.loc[is_quote_pair].copy()
    if merged.empty:
        return _empty_universe_frame()

    merged["base_asset"] = merged["symbol"].str.slice(0, -quote_len)
    merged["quote_asset"] = quote

    # Exclude stablecoins / fiat bases, extra non-crypto bases, self-pairs, and unlabeled stable-like pairs.
    valid_base = ~merged["base_asset"].isin(cfg.excluded_bases | cfg.excluded_bases_extra)
    low_px = merged["low_price"].where(merged["low_price"] > 0.0)
    range_pct = (merged["high_price"] - merged["low_price"]) / low_px * 100.0
    stable_like = (
        merged["last_price"].between(cfg.stable_like_price_min, cfg.stable_like_price_max)
        & (range_pct < cfg.stable_like_max_range_pct)
    ).fillna(False)

    # Exclude leveraged tokens (UP/DOWN/BULL/BEAR).
    not_leveraged = ~_is_leveraged_base(merged["base_asset"], cfg)

    # Exclude invalid/halted quotes and compute spread (%).
    valid_prices = (
        np.isfinite(merged["last_price"])
        & (merged["last_price"] > 0.0)
        & np.isfinite(merged["bid_price"])
        & (merged["bid_price"] > 0.0)
        & np.isfinite(merged["ask_price"])
        & (merged["ask_price"] > 0.0)
        & (merged["ask_price"] >= merged["bid_price"])
        & (merged["bid_qty"].isna() | (merged["bid_qty"] > 0.0))
        & (merged["ask_qty"].isna() | (merged["ask_qty"] > 0.0))
        & np.isfinite(merged["price_change_pct"])
    )
    merged["mid_price"] = (merged["bid_price"] + merged["ask_price"]) / 2.0
    merged["spread_pct"] = np.where(
        merged["mid_price"] > 0.0,
        ((merged["ask_price"] - merged["bid_price"]) / merged["mid_price"]) * 100.0,
        np.nan,
    )
    spread_ok = np.isfinite(merged["spread_pct"]) & (merged["spread_pct"] <= cfg.max_spread_pct)

    # 24h quote volume >= $3M and minimum trade count.
    vol_ok = merged["quote_volume"].notna() & (merged["quote_volume"] >= cfg.min_quote_volume_24h)
    count_ok = merged["count"].notna() & (merged["count"] >= cfg.min_trade_count_24h)

    # Listing age >= cfg.min_listing_age_days (if listing timestamps or incomplete 24h window detected).
    age_ok = pd.Series(True, index=merged.index, dtype="bool")

    # 1) Check rolling ticker window duration when open_time/close_time are present.
    has_window = merged["open_time"].notna() & merged["close_time"].notna()
    if has_window.any():
        window_hours = (merged["close_time"] - merged["open_time"]).dt.total_seconds() / 3600.0
        age_ok &= ~has_window | (window_hours >= cfg.min_ticker_window_hours)

    # 2) Check embedded listing_time column if provided.
    if "listing_time" in merged.columns:
        has_lt = merged["listing_time"].notna()
        if has_lt.any():
            age_days = (pd.Timestamp(current_utc) - merged["listing_time"]).dt.total_seconds() / 86400.0
            age_ok &= ~has_lt | (age_days >= float(cfg.min_listing_age_days))

    # 3) Check explicit listing_times_utc mapping if supplied.
    if listing_times_utc:
        mapped_age_ok = pd.Series(True, index=merged.index, dtype="bool")
        for idx, sym in merged["symbol"].items():
            lt = listing_times_utc.get(sym)
            if lt is not None:
                lt_utc = lt.replace(tzinfo=timezone.utc) if lt.tzinfo is None else lt.astimezone(timezone.utc)
                if (current_utc - lt_utc).total_seconds() / 86400.0 < float(cfg.min_listing_age_days):
                    mapped_age_ok.at[idx] = False
        age_ok &= mapped_age_ok

    keep_mask = valid_base & ~stable_like & not_leveraged & valid_prices & spread_ok & vol_ok & count_ok & age_ok
    filtered = merged.loc[keep_mask].copy()
    if filtered.empty:
        return _empty_universe_frame()

    filtered["snapshot_time"] = pd.Timestamp(current_utc)
    filtered = (
        filtered.loc[:, list(UNIVERSE_COLUMNS)]
        .sort_values(["quote_volume", "symbol"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return filtered


def _minmax_normalize(series: pd.Series) -> pd.Series:
    """Normalize finite values to [0.0, 1.0]; return 0.0 when constant or empty."""
    if series.empty:
        return series.astype("float64")
    clean = pd.to_numeric(series, errors="coerce").astype("float64")
    finite = clean.replace([np.inf, -np.inf], np.nan).dropna()
    if finite.empty:
        return pd.Series(0.0, index=series.index, dtype="float64")
    lo = float(finite.min())
    hi = float(finite.max())
    if hi <= lo:
        return pd.Series(0.0, index=series.index, dtype="float64")
    return ((clean - lo) / (hi - lo)).fillna(0.0).clip(0.0, 1.0)


def _score_early_price_change(pct_series: pd.Series, cfg: UniverseConfig) -> pd.Series:
    """Score 24h price change to favor early positive breakouts and penalize exhausted pumps."""
    pct = pd.to_numeric(pct_series, errors="coerce").fillna(0.0).astype("float64")
    ideal = max(0.5, float(cfg.cheap_screen_ideal_price_change_pct))
    max_pct = max(ideal + 1.0, float(cfg.cheap_screen_max_price_change_pct))
    min_pct = min(-0.5, float(cfg.cheap_screen_min_price_change_pct))

    # Below 0%: mild linear score from 0.0 at min_pct up to 0.25 at 0%.
    neg_score = 0.25 * ((pct - min_pct) / abs(min_pct)).clip(0.0, 1.0)
    # 0% .. ideal%: rising linearly from 0.25 to 1.0.
    early_score = 0.25 + 0.75 * (pct / ideal).clip(0.0, 1.0)
    # Above ideal%: decaying smoothly toward 0.05 to avoid chasing already-pumped coins.
    late_decay = (1.0 - 0.90 * ((pct - ideal) / (max_pct - ideal))).clip(0.05, 1.0)

    return pd.Series(
        np.where(pct <= 0.0, neg_score, np.where(pct <= ideal, early_score, late_decay)),
        index=pct.index,
        dtype="float64",
    )


def cheap_screen(
    prev_snapshot: pd.DataFrame | None,
    curr_snapshot: pd.DataFrame,
    cfg: UniverseConfig,
) -> tuple[list[str], pd.DataFrame]:
    """Layer 3 cheap screen ranking candidates before expensive kline/depth fetches.

    Compares consecutive snapshots when elapsed time is within configured bounds to
    measure recent quoteVolume delta rate vs 24h average rate, combined with early
    positive price change and trade count activity.

    Returns:
        (top_symbols, new_snapshot):
            top_symbols: Top N symbols (up to cfg.cheap_screen_top_n).
            new_snapshot: Current universe DataFrame enriched with screening metrics,
                ready to be passed as prev_snapshot on the next scan.
    """
    if curr_snapshot is None or curr_snapshot.empty:
        empty_screen = pd.DataFrame(columns=list(SCREEN_COLUMNS))
        return [], empty_screen

    curr = curr_snapshot.copy()
    if "snapshot_time" not in curr.columns or curr["snapshot_time"].isna().all():
        curr["snapshot_time"] = pd.Timestamp(datetime.now(timezone.utc))
    else:
        curr["snapshot_time"] = pd.to_datetime(curr["snapshot_time"], utc=True)

    # Filter extreme dumpers and missing critical metrics.
    curr["quote_volume"] = pd.to_numeric(curr["quote_volume"], errors="coerce").astype("float64")
    curr["price_change_pct"] = pd.to_numeric(curr["price_change_pct"], errors="coerce").astype("float64")
    curr["last_price"] = pd.to_numeric(curr["last_price"], errors="coerce").astype("float64")
    curr["count"] = pd.to_numeric(curr["count"], errors="coerce").fillna(0).astype("int64")

    eligible = (
        curr.loc[
            curr["symbol"].notna()
            & curr["quote_volume"].notna()
            & (curr["quote_volume"] > 0.0)
            & curr["price_change_pct"].notna()
            & (curr["price_change_pct"] >= cfg.cheap_screen_min_price_change_pct)
        ]
        .copy()
        .reset_index(drop=True)
    )

    if eligible.empty:
        empty_screen = pd.DataFrame(columns=list(SCREEN_COLUMNS))
        return [], empty_screen

    eligible["avg_qv_per_sec"] = (eligible["quote_volume"] / 86400.0).astype("float64")
    eligible["delta_quote_volume"] = 0.0
    eligible["recent_qv_per_sec"] = eligible["avg_qv_per_sec"]
    eligible["vol_accel"] = 1.0
    eligible["delta_price_pct"] = 0.0
    trade_accel = pd.Series(1.0, index=eligible.index, dtype="float64")

    if prev_snapshot is not None and not prev_snapshot.empty and "symbol" in prev_snapshot.columns:
        prev_cols = ["symbol", "quote_volume", "count", "last_price", "snapshot_time"]
        available_prev_cols = [c for c in prev_cols if c in prev_snapshot.columns]
        if {"symbol", "quote_volume", "snapshot_time"}.issubset(available_prev_cols):
            prev = prev_snapshot.loc[:, available_prev_cols].drop_duplicates(subset=["symbol"], keep="last").copy()
            prev["snapshot_time"] = pd.to_datetime(prev["snapshot_time"], utc=True)
            merged = eligible.merge(prev, on="symbol", how="left", suffixes=("", "_prev"))

            dt_sec = (merged["snapshot_time"] - merged["snapshot_time_prev"]).dt.total_seconds()
            valid_dt = (
                merged["quote_volume_prev"].notna()
                & dt_sec.notna()
                & (dt_sec >= cfg.cheap_screen_min_dt_seconds)
                & (dt_sec <= cfg.cheap_screen_max_dt_seconds)
            )

            delta_qv = (merged["quote_volume"] - merged["quote_volume_prev"]).clip(lower=0.0)
            recent_rate = np.where(valid_dt & (dt_sec > 0.0), delta_qv / dt_sec, merged["avg_qv_per_sec"])
            raw_accel = np.where(
                valid_dt & (merged["avg_qv_per_sec"] > 0.0),
                recent_rate / merged["avg_qv_per_sec"],
                1.0,
            )

            eligible["delta_quote_volume"] = np.where(valid_dt, delta_qv, 0.0).astype("float64")
            eligible["recent_qv_per_sec"] = pd.Series(recent_rate, index=eligible.index, dtype="float64")
            eligible["vol_accel"] = (
                pd.Series(raw_accel, index=eligible.index, dtype="float64")
                .clip(lower=0.0, upper=cfg.vol_accel_cap)
            )

            if "last_price_prev" in merged.columns:
                valid_px = valid_dt & merged["last_price_prev"].notna() & (merged["last_price_prev"] > 0.0)
                d_px = ((merged["last_price"] - merged["last_price_prev"]) / merged["last_price_prev"]) * 100.0
                eligible["delta_price_pct"] = np.where(valid_px, d_px, 0.0).astype("float64")

            if "count_prev" in merged.columns:
                avg_t_rate = (merged["count"] / 86400.0).clip(lower=1e-9)
                delta_t = (merged["count"] - merged["count_prev"]).clip(lower=0.0)
                valid_t = valid_dt & merged["count_prev"].notna()
                t_rate = np.where(valid_t & (dt_sec > 0.0), delta_t / dt_sec, avg_t_rate)
                trade_accel = (
                    pd.Series(np.where(valid_t, t_rate / avg_t_rate, 1.0), index=eligible.index, dtype="float64")
                    .clip(lower=0.0, upper=cfg.vol_accel_cap)
                )

    vol_accel_score = _minmax_normalize(np.log1p(eligible["vol_accel"]))
    # Damp sell-off volume surges so negative-momentum dumps do not displace real breakouts.
    neg_both = (eligible["price_change_pct"] < 0.0) & (eligible["delta_price_pct"] <= 0.0)
    neg_delta = eligible["delta_price_pct"] < 0.0
    dir_mult = np.where(
        neg_both,
        cfg.cheap_screen_neg_price_vol_damping,
        np.where(neg_delta, cfg.cheap_screen_neg_delta_vol_damping, 1.0),
    )
    vol_accel_score = vol_accel_score * pd.Series(dir_mult, index=eligible.index, dtype="float64")

    price_score_24h = _score_early_price_change(eligible["price_change_pct"], cfg)
    has_delta_px = float(eligible["delta_price_pct"].abs().max()) > 0.0
    if has_delta_px:
        delta_px_score = _minmax_normalize(eligible["delta_price_pct"].clip(lower=-1.0, upper=3.0))
        w_d = float(np.clip(cfg.cheap_screen_delta_price_weight, 0.0, 1.0))
        price_score = (1.0 - w_d) * price_score_24h + w_d * delta_px_score
    else:
        price_score = price_score_24h

    # Combine baseline 24h trade count activity with recent trade acceleration if available.
    count_score = _minmax_normalize(np.log1p(eligible["count"].astype("float64")))
    trade_accel_score = _minmax_normalize(np.log1p(trade_accel))
    if float(trade_accel_score.max()) > 0.0:
        trade_score = 0.5 * count_score + 0.5 * trade_accel_score
    else:
        trade_score = count_score

    eligible["screen_score"] = (
        100.0
        * (
            cfg.rank_weight_vol_accel * vol_accel_score
            + cfg.rank_weight_price_change * price_score
            + cfg.rank_weight_trade_count * trade_score
        )
    ).astype("float64")

    ranked = (
        eligible.sort_values(
            ["screen_score", "vol_accel", "quote_volume", "symbol"],
            ascending=[False, False, False, True],
        )
        .reset_index(drop=True)
    )
    ranked["screen_rank"] = np.arange(1, len(ranked) + 1, dtype="int64")

    for col in UNIVERSE_COLUMNS:
        if col not in ranked.columns:
            ranked[col] = np.nan

    new_snapshot = ranked.loc[:, list(SCREEN_COLUMNS)].copy()
    top_symbols = new_snapshot["symbol"].head(cfg.cheap_screen_top_n).tolist()
    return top_symbols, new_snapshot
