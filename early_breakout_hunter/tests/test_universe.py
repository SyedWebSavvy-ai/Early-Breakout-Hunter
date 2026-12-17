"""Unit tests for Layer 2 universe filtering and Layer 3 cheap-screen ranking."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import pytest

from config import UniverseConfig
from universe import build_universe, cheap_screen


def _make_ticker_row(
    symbol: str,
    *,
    last_price: float = 10.0,
    price_change_pct: float = 4.0,
    quote_volume: float = 10_000_000.0,
    count: int = 25_000,
    now_utc: datetime | None = None,
    window_hours: float = 24.0,
) -> dict[str, Any]:
    now = now_utc or datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    open_dt = now - timedelta(hours=window_hours)
    return {
        "symbol": symbol,
        "priceChange": str(last_price * (price_change_pct / 100.0)),
        "priceChangePercent": str(price_change_pct),
        "weightedAvgPrice": str(last_price),
        "lastPrice": str(last_price),
        "openPrice": str(last_price / (1.0 + price_change_pct / 100.0)),
        "highPrice": str(last_price * 1.05),
        "lowPrice": str(last_price * 0.95),
        "volume": str(quote_volume / max(last_price, 1e-12)),
        "quoteVolume": str(quote_volume),
        "openTime": int(open_dt.timestamp() * 1000),
        "closeTime": int(now.timestamp() * 1000),
        "count": count,
    }


def _make_book_row(
    symbol: str,
    *,
    bid_price: float = 10.0,
    ask_price: float = 10.01,
    bid_qty: float = 500.0,
    ask_qty: float = 500.0,
) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "bidPrice": str(bid_price),
        "bidQty": str(bid_qty),
        "askPrice": str(ask_price),
        "askQty": str(ask_qty),
    }


def test_excludes_stablecoins_and_non_usdt_pairs() -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    cfg = UniverseConfig()

    symbols = [
        "SOLUSDT",
        "USDCUSDT",
        "FDUSDUSDT",
        "TUSDUSDT",
        "DAIUSDT",
        "EURUSDT",
        "USDTUSDT",
        "ETHBTC",
    ]
    t24 = [_make_ticker_row(s, now_utc=now) for s in symbols]
    bt = [_make_book_row(s, bid_price=100.0, ask_price=100.05) for s in symbols]

    universe = build_universe(cfg, ticker_24h=t24, book_ticker=bt, now_utc=now)
    assert universe["symbol"].tolist() == ["SOLUSDT"]


def test_excludes_leveraged_tokens_but_keeps_legitimate_up_tickers() -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    cfg = UniverseConfig()

    symbols = [
        "BTCUPUSDT",
        "ETHDOWNUSDT",
        "ETHBULLUSDT",
        "BNBBEARUSDT",
        "JUPUSDT",
        "SYRUPUSDT",
        "AVAXUSDT",
    ]
    t24 = [_make_ticker_row(s, now_utc=now) for s in symbols]
    bt = [_make_book_row(s, bid_price=10.0, ask_price=10.01) for s in symbols]

    universe = build_universe(cfg, ticker_24h=t24, book_ticker=bt, now_utc=now)
    assert set(universe["symbol"].tolist()) == {"JUPUSDT", "SYRUPUSDT", "AVAXUSDT"}


def test_excludes_wide_spread_low_volume_and_young_listings_with_no_price_cap() -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    cfg = UniverseConfig()

    t24 = [
        # Valid low-priced micro-unit coin (no price cap).
        _make_ticker_row("PEPEUSDT", last_price=0.000012, quote_volume=25_000_000.0, now_utc=now),
        # Valid high-priced coin (no price cap).
        _make_ticker_row("BTCUSDT", last_price=95_000.0, quote_volume=500_000_000.0, now_utc=now),
        # Wide spread: (100.20 - 100.00) / 100.10 * 100 = 0.1998% > 0.15%.
        _make_ticker_row("WIDESPREADUSDT", last_price=100.10, quote_volume=15_000_000.0, now_utc=now),
        # Tight edge spread: (100.14 - 100.00) / 100.07 * 100 = 0.1399% <= 0.15%.
        _make_ticker_row("OKSPREADUSDT", last_price=100.07, quote_volume=15_000_000.0, now_utc=now),
        # Below $3M 24h quote volume.
        _make_ticker_row("ILLIQUIDUSDT", last_price=5.0, quote_volume=2_999_999.0, now_utc=now),
        # Young listing (< 14 days via listing_times_utc).
        _make_ticker_row("NEWCOINUSDT", last_price=2.0, quote_volume=20_000_000.0, now_utc=now),
        # Young listing (< 23h rolling window).
        _make_ticker_row("BRANDNEWUSDT", last_price=3.0, quote_volume=20_000_000.0, now_utc=now, window_hours=6.0),
    ]
    bt = [
        _make_book_row("PEPEUSDT", bid_price=0.00001200, ask_price=0.00001201),
        _make_book_row("BTCUSDT", bid_price=95_000.0, ask_price=95_010.0),
        _make_book_row("WIDESPREADUSDT", bid_price=100.00, ask_price=100.20),
        _make_book_row("OKSPREADUSDT", bid_price=100.00, ask_price=100.14),
        _make_book_row("ILLIQUIDUSDT", bid_price=5.00, ask_price=5.005),
        _make_book_row("NEWCOINUSDT", bid_price=2.00, ask_price=2.002),
        _make_book_row("BRANDNEWUSDT", bid_price=3.00, ask_price=3.003),
    ]
    listing_times = {
        "PEPEUSDT": now - timedelta(days=365),
        "BTCUSDT": now - timedelta(days=2000),
        "OKSPREADUSDT": now - timedelta(days=30),
        "NEWCOINUSDT": now - timedelta(days=10),
    }

    universe = build_universe(
        cfg,
        ticker_24h=t24,
        book_ticker=bt,
        listing_times_utc=listing_times,
        now_utc=now,
    )
    assert set(universe["symbol"].tolist()) == {"BTCUSDT", "PEPEUSDT", "OKSPREADUSDT"}


def test_build_universe_makes_single_ticker_and_book_calls() -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    cfg = UniverseConfig()

    class _StubClient:
        def __init__(self) -> None:
            self.ticker_calls = 0
            self.book_calls = 0

        def get_ticker_24h(self) -> list[dict[str, Any]]:
            self.ticker_calls += 1
            return [_make_ticker_row("ARBUSDT", now_utc=now)]

        def get_book_ticker(self) -> list[dict[str, Any]]:
            self.book_calls += 1
            return [_make_book_row("ARBUSDT", bid_price=1.0, ask_price=1.001)]

    stub = _StubClient()
    universe = build_universe(cfg, client=stub, now_utc=now)  # type: ignore[arg-type]

    assert stub.ticker_calls == 1
    assert stub.book_calls == 1
    assert universe["symbol"].tolist() == ["ARBUSDT"]


def test_cheap_screen_ranks_by_volume_delta_price_and_trade_count() -> None:
    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=60)
    cfg = UniverseConfig(cheap_screen_top_n=2)

    # Scan 0: establish baseline snapshot.
    t24_0 = [
        # LARGEUSDT: big 24h volume ($100M), avg rate ~1,157.4/s
        _make_ticker_row("LARGEUSDT", price_change_pct=3.0, quote_volume=100_000_000.0, count=80_000, now_utc=t0),
        # EARLYUSDT: smaller 24h volume ($5M), avg rate ~57.87/s
        _make_ticker_row("EARLYUSDT", price_change_pct=5.5, quote_volume=5_000_000.0, count=40_000, now_utc=t0),
        # QUIETUSDT: moderate 24h volume ($10M), low count, negative change
        _make_ticker_row("QUIETUSDT", price_change_pct=-1.0, quote_volume=10_000_000.0, count=2_000, now_utc=t0),
        # PUMPEDUSDT: already +50% extended
        _make_ticker_row("PUMPEDUSDT", price_change_pct=50.0, quote_volume=20_000_000.0, count=15_000, now_utc=t0),
    ]
    bt_0 = [_make_book_row(r["symbol"], bid_price=10.0, ask_price=10.01) for r in t24_0]
    u0 = build_universe(cfg, ticker_24h=t24_0, book_ticker=bt_0, now_utc=t0)
    top0, snap0 = cheap_screen(None, u0, cfg)

    assert len(top0) == 2
    assert "QUIETUSDT" not in top0

    # Scan 1 (60s later): EARLYUSDT surges +$50,000 in 60s (~833/s vs 57.87/s avg => ~14.4x accel!).
    # LARGEUSDT only adds +$70,000 in 60s (~1,166/s vs 1,157/s avg => ~1.0x accel).
    t24_1 = [
        _make_ticker_row("LARGEUSDT", price_change_pct=3.1, quote_volume=100_070_000.0, count=80_050, now_utc=t1),
        _make_ticker_row("EARLYUSDT", price_change_pct=6.8, quote_volume=5_050_000.0, count=41_500, now_utc=t1),
        _make_ticker_row("QUIETUSDT", price_change_pct=-1.2, quote_volume=10_001_000.0, count=2_005, now_utc=t1),
        _make_ticker_row("PUMPEDUSDT", price_change_pct=50.5, quote_volume=20_010_000.0, count=15_020, now_utc=t1),
    ]
    bt_1 = [_make_book_row(r["symbol"], bid_price=10.0, ask_price=10.01) for r in t24_1]
    u1 = build_universe(cfg, ticker_24h=t24_1, book_ticker=bt_1, now_utc=t1)
    top1, snap1 = cheap_screen(snap0, u1, cfg)

    assert top1[0] == "EARLYUSDT"
    early_row = snap1.loc[snap1["symbol"] == "EARLYUSDT"].iloc[0]
    assert early_row["vol_accel"] > 10.0
    assert early_row["delta_quote_volume"] == pytest.approx(50_000.0)


def test_cheap_screen_handles_empty_input() -> None:
    cfg = UniverseConfig()
    empty = pd.DataFrame()
    top, snap = cheap_screen(None, empty, cfg)
    assert top == []
    assert snap.empty


def test_excludes_extra_bases_and_stable_like_pairs() -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    cfg = UniverseConfig()

    stable_like_row = _make_ticker_row("USDXUSDT", last_price=1.0006, now_utc=now)
    stable_like_row["highPrice"] = "1.0020"
    stable_like_row["lowPrice"] = "0.9990"  # ~0.30% range (< 0.5%)

    active_dollar_row = _make_ticker_row("ONEDOLUSDT", last_price=1.0006, now_utc=now)
    active_dollar_row["highPrice"] = "1.0500"
    active_dollar_row["lowPrice"] = "0.9500"  # ~10.5% range (>= 0.5%)

    missing_hl_row = _make_ticker_row("NOHLUSDT", last_price=1.0006, now_utc=now)
    missing_hl_row.pop("highPrice", None)
    missing_hl_row.pop("lowPrice", None)

    t24 = [
        _make_ticker_row("UUSDT", last_price=25.0, now_utc=now),
        _make_ticker_row("GOOGLBUSDT", last_price=180.0, now_utc=now),
        _make_ticker_row("SNDKBUSDT", last_price=50.0, now_utc=now),
        _make_ticker_row("SOXSBUSDT", last_price=40.0, now_utc=now),
        stable_like_row,
        active_dollar_row,
        missing_hl_row,
    ]
    bt = [
        _make_book_row("UUSDT", bid_price=25.0, ask_price=25.01),
        _make_book_row("GOOGLBUSDT", bid_price=180.0, ask_price=180.10),
        _make_book_row("SNDKBUSDT", bid_price=50.0, ask_price=50.02),
        _make_book_row("SOXSBUSDT", bid_price=40.0, ask_price=40.02),
        _make_book_row("USDXUSDT", bid_price=1.0004, ask_price=1.0008),
        _make_book_row("ONEDOLUSDT", bid_price=1.0004, ask_price=1.0008),
        _make_book_row("NOHLUSDT", bid_price=1.0004, ask_price=1.0008),
    ]

    universe = build_universe(cfg, ticker_24h=t24, book_ticker=bt, now_utc=now)
    assert set(universe["symbol"].tolist()) == {"ONEDOLUSDT", "NOHLUSDT"}
