"""Thread-safe, read-only Binance SPOT public REST client.

Strictly public market data endpoints only (no API keys, no order placement).
Tracks X-MBX-USED-WEIGHT headers, handles HTTP 429/418 rate limits with shared
exponential backoff, and enforces CLOSED-candle-only kline outputs.
"""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import logging
import random
import threading
import time
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from config import ScanConfig

logger = logging.getLogger(__name__)

KLINE_COLUMNS: tuple[str, ...] = (
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "num_trades",
    "taker_buy_base",
    "taker_buy_quote",
)

TICKER_24H_COLUMNS: tuple[str, ...] = (
    "symbol",
    "price_change",
    "price_change_pct",
    "weighted_avg_price",
    "last_price",
    "open_price",
    "high_price",
    "low_price",
    "volume",
    "quote_volume",
    "open_time",
    "close_time",
    "count",
)

BOOK_TICKER_COLUMNS: tuple[str, ...] = (
    "symbol",
    "bid_price",
    "bid_qty",
    "ask_price",
    "ask_qty",
)

VALID_DEPTH_LIMITS: tuple[int, ...] = (5, 10, 20, 50, 100, 500, 1000, 5000)


class DataFetchError(Exception):
    """Raised when public Binance market data cannot be fetched or parsed."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        symbol: str | None = None,
        endpoint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.symbol = symbol
        self.endpoint = endpoint


def _empty_klines_frame() -> pd.DataFrame:
    """Return an empty klines DataFrame with canonical column dtypes."""
    return pd.DataFrame(
        {
            "open_time": pd.Series(dtype="datetime64[ns, UTC]"),
            "open": pd.Series(dtype="float64"),
            "high": pd.Series(dtype="float64"),
            "low": pd.Series(dtype="float64"),
            "close": pd.Series(dtype="float64"),
            "volume": pd.Series(dtype="float64"),
            "close_time": pd.Series(dtype="datetime64[ns, UTC]"),
            "num_trades": pd.Series(dtype="int64"),
            "taker_buy_base": pd.Series(dtype="float64"),
            "taker_buy_quote": pd.Series(dtype="float64"),
        }
    )


def _empty_ticker_24h_frame() -> pd.DataFrame:
    """Return an empty 24h ticker DataFrame with canonical column dtypes."""
    return pd.DataFrame(
        {
            "symbol": pd.Series(dtype="object"),
            "price_change": pd.Series(dtype="float64"),
            "price_change_pct": pd.Series(dtype="float64"),
            "weighted_avg_price": pd.Series(dtype="float64"),
            "last_price": pd.Series(dtype="float64"),
            "open_price": pd.Series(dtype="float64"),
            "high_price": pd.Series(dtype="float64"),
            "low_price": pd.Series(dtype="float64"),
            "volume": pd.Series(dtype="float64"),
            "quote_volume": pd.Series(dtype="float64"),
            "open_time": pd.Series(dtype="datetime64[ns, UTC]"),
            "close_time": pd.Series(dtype="datetime64[ns, UTC]"),
            "count": pd.Series(dtype="int64"),
        }
    )


def _empty_book_ticker_frame() -> pd.DataFrame:
    """Return an empty bookTicker DataFrame with canonical column dtypes."""
    return pd.DataFrame(
        {
            "symbol": pd.Series(dtype="object"),
            "bid_price": pd.Series(dtype="float64"),
            "bid_qty": pd.Series(dtype="float64"),
            "ask_price": pd.Series(dtype="float64"),
            "ask_qty": pd.Series(dtype="float64"),
        }
    )


class BinanceClient:
    """Thread-safe public REST client for Binance SPOT market data."""

    def __init__(self, cfg: ScanConfig | None = None) -> None:
        self.cfg = cfg or ScanConfig()
        self._thread_local = threading.local()
        self._sessions_lock = threading.Lock()
        self._sessions: list[requests.Session] = []
        self._state_lock = threading.Lock()
        self._used_weight_1m: int = 0
        self._used_weight_minute_bucket: int = -1
        self._last_weight_updated_at: datetime | None = None
        self._server_clock_offset_ms: int | None = None
        self._cooldown_until_monotonic: float = 0.0
        self._base_urls: list[str] = self._build_base_url_list()
        self._base_url_index: int = 0

    def _build_base_url_list(self) -> list[str]:
        urls = [self.cfg.base_url.rstrip("/")]
        for url in self.cfg.fallback_base_urls:
            clean = url.rstrip("/")
            if clean and clean not in urls:
                urls.append(clean)
        return urls

    def _get_session(self) -> requests.Session:
        """Return a thread-local requests.Session configured for HTTP keep-alive."""
        session = getattr(self._thread_local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update(
                {
                    "Accept": "application/json",
                    "User-Agent": "EarlyBreakoutHunter/1.0 (ReadOnlySpotScanner)",
                }
            )
            adapter = HTTPAdapter(
                pool_connections=max(4, self.cfg.max_workers),
                pool_maxsize=max(8, self.cfg.max_workers * 2),
            )
            session.mount("https://", adapter)
            session.mount("http://", adapter)
            self._thread_local.session = session
            with self._sessions_lock:
                self._sessions.append(session)
        return session

    def close(self) -> None:
        """Close all thread-local HTTP sessions created by this client."""
        with self._sessions_lock:
            for session in self._sessions:
                try:
                    session.close()
                except Exception:
                    pass
            self._sessions.clear()
        if hasattr(self._thread_local, "session"):
            delattr(self._thread_local, "session")

    def __enter__(self) -> BinanceClient:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @property
    def used_weight(self) -> int:
        """Most recently observed 1-minute IP request weight from Binance."""
        with self._state_lock:
            return self._used_weight_1m

    @property
    def last_weight_updated_at(self) -> datetime | None:
        """Timezone-aware UTC timestamp of the last weight header observation."""
        with self._state_lock:
            return self._last_weight_updated_at

    def get_weight_status(self) -> dict[str, Any]:
        """Return current rate-limit weight telemetry."""
        with self._state_lock:
            return {
                "used_weight_1m": self._used_weight_1m,
                "weight_limit_per_min": self.cfg.weight_limit_per_min,
                "weight_pause_threshold": self.cfg.weight_pause_threshold,
                "last_updated_utc": self._last_weight_updated_at,
            }

    def _update_weight_from_headers(self, headers: requests.structures.CaseInsensitiveDict[str] | dict[str, str]) -> None:
        """Parse X-MBX-USED-WEIGHT-1M, X-MBX-USED-WEIGHT, and server Date clock offset safely."""
        now_utc = datetime.now(timezone.utc)
        now_minute = int(now_utc.timestamp() // 60)

        raw_date = headers.get("Date")
        if raw_date:
            try:
                srv_dt = parsedate_to_datetime(str(raw_date).strip())
                if srv_dt.tzinfo is None:
                    srv_dt = srv_dt.replace(tzinfo=timezone.utc)
                else:
                    srv_dt = srv_dt.astimezone(timezone.utc)
                offset_ms = int((srv_dt.timestamp() - now_utc.timestamp()) * 1000)
                with self._state_lock:
                    self._server_clock_offset_ms = offset_ms
            except (TypeError, ValueError, OverflowError):
                pass

        raw_weight = headers.get("X-MBX-USED-WEIGHT-1M") or headers.get("X-MBX-USED-WEIGHT")
        if raw_weight is None:
            return
        try:
            weight_val = int(str(raw_weight).strip())
        except (TypeError, ValueError):
            return
        with self._state_lock:
            if now_minute > self._used_weight_minute_bucket:
                self._used_weight_1m = max(0, weight_val)
                self._used_weight_minute_bucket = now_minute
            else:
                self._used_weight_1m = max(self._used_weight_1m, max(0, weight_val))
            self._last_weight_updated_at = now_utc

    def _respect_cooldown_and_weight(self) -> None:
        """Pause caller if a shared 429/418 cooldown or soft weight threshold is active."""
        sleep_for = 0.0
        current_weight = 0
        now_utc = datetime.now(timezone.utc)
        now_minute = int(now_utc.timestamp() // 60)
        with self._state_lock:
            if self._used_weight_minute_bucket >= 0 and now_minute > self._used_weight_minute_bucket:
                self._used_weight_1m = 0
                self._used_weight_minute_bucket = now_minute

            now_mono = time.monotonic()
            if self._cooldown_until_monotonic > now_mono:
                sleep_for = self._cooldown_until_monotonic - now_mono
            elif self._used_weight_1m >= self.cfg.weight_pause_threshold:
                sleep_for = self.cfg.weight_pause_sec
                self._cooldown_until_monotonic = max(
                    self._cooldown_until_monotonic,
                    now_mono + self.cfg.weight_pause_sec,
                )
            current_weight = self._used_weight_1m
        if sleep_for > 0.0:
            logger.warning("Throttling Binance REST request for %.2fs (weight=%d)", sleep_for, current_weight)
            time.sleep(sleep_for)

    def _set_shared_cooldown(self, delay_sec: float) -> None:
        with self._state_lock:
            target = time.monotonic() + max(0.0, delay_sec)
            if target > self._cooldown_until_monotonic:
                self._cooldown_until_monotonic = target

    def _current_base_url(self) -> str:
        with self._state_lock:
            return self._base_urls[self._base_url_index]

    def _rotate_base_url(self) -> None:
        with self._state_lock:
            if len(self._base_urls) > 1:
                self._base_url_index = (self._base_url_index + 1) % len(self._base_urls)

    @staticmethod
    def _parse_retry_after(headers: requests.structures.CaseInsensitiveDict[str] | dict[str, str]) -> float | None:
        raw = headers.get("Retry-After")
        if raw is None:
            return None
        try:
            val = float(str(raw).strip())
            return max(0.0, val)
        except (TypeError, ValueError):
            return None

    def _compute_backoff(self, attempt: int, retry_after: float | None = None) -> float:
        exp_delay = min(self.cfg.backoff_max_sec, self.cfg.backoff_base_sec * (2 ** attempt))
        jitter = random.uniform(0.0, 0.25 * exp_delay)
        base = exp_delay + jitter
        if retry_after is not None:
            base = max(base, retry_after)
        return min(self.cfg.backoff_max_sec, base)

    def _request_json(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        *,
        symbol: str | None = None,
    ) -> Any:
        """Execute a GET request with weight tracking, 429/418 backoff, and error handling."""
        last_error: Exception | None = None

        for attempt in range(self.cfg.max_retries + 1):
            self._respect_cooldown_and_weight()
            base_url = self._current_base_url()
            url = f"{base_url}{endpoint}"
            session = self._get_session()

            try:
                response = session.get(url, params=params, timeout=self.cfg.request_timeout_sec)
            except requests.RequestException as exc:
                last_error = exc
                if attempt >= self.cfg.max_retries:
                    raise DataFetchError(
                        f"Network error requesting {endpoint}: {exc}",
                        symbol=symbol,
                        endpoint=endpoint,
                    ) from exc
                delay = self._compute_backoff(attempt)
                self._rotate_base_url()
                logger.warning(
                    "Network error on %s (attempt %d/%d): %s; retrying in %.2fs",
                    endpoint,
                    attempt + 1,
                    self.cfg.max_retries + 1,
                    exc,
                    delay,
                )
                time.sleep(delay)
                continue

            self._update_weight_from_headers(response.headers)

            if response.status_code in (429, 418):
                retry_after = self._parse_retry_after(response.headers)
                delay = self._compute_backoff(attempt, retry_after=retry_after)
                self._set_shared_cooldown(delay)
                if attempt >= self.cfg.max_retries:
                    raise DataFetchError(
                        f"Binance rate limit HTTP {response.status_code} on {endpoint}",
                        status_code=response.status_code,
                        symbol=symbol,
                        endpoint=endpoint,
                    )
                logger.warning(
                    "HTTP %d rate limit on %s (attempt %d/%d); backing off %.2fs",
                    response.status_code,
                    endpoint,
                    attempt + 1,
                    self.cfg.max_retries + 1,
                    delay,
                )
                time.sleep(delay)
                continue

            if response.status_code >= 500 or response.status_code == 408:
                if attempt >= self.cfg.max_retries:
                    raise DataFetchError(
                        f"Binance server error HTTP {response.status_code} on {endpoint}",
                        status_code=response.status_code,
                        symbol=symbol,
                        endpoint=endpoint,
                    )
                delay = self._compute_backoff(attempt)
                self._rotate_base_url()
                logger.warning(
                    "HTTP %d on %s (attempt %d/%d); retrying in %.2fs",
                    response.status_code,
                    endpoint,
                    attempt + 1,
                    self.cfg.max_retries + 1,
                    delay,
                )
                time.sleep(delay)
                continue

            if response.status_code >= 400:
                detail = ""
                try:
                    payload = response.json()
                    if isinstance(payload, dict) and "msg" in payload:
                        detail = f" (code={payload.get('code')}: {payload.get('msg')})"
                except ValueError:
                    detail = f" ({response.text[:200]})"
                raise DataFetchError(
                    f"Binance HTTP {response.status_code} on {endpoint}{detail}",
                    status_code=response.status_code,
                    symbol=symbol,
                    endpoint=endpoint,
                )

            try:
                return response.json()
            except ValueError as exc:
                raise DataFetchError(
                    f"Invalid JSON payload from {endpoint}: {exc}",
                    status_code=response.status_code,
                    symbol=symbol,
                    endpoint=endpoint,
                ) from exc

        raise DataFetchError(
            f"Exhausted retries requesting {endpoint}: {last_error}",
            symbol=symbol,
            endpoint=endpoint,
        )

    def get_klines(
        self,
        symbol: str,
        interval: str,
        limit: int = 200,
    ) -> pd.DataFrame:
        """Fetch historical klines and return CLOSED candles only (UTC, no look-ahead).

        Drops any in-progress candle whose close_time >= current UTC timestamp.
        Columns: open_time, open, high, low, close, volume, close_time,
                 num_trades, taker_buy_base, taker_buy_quote.
        """
        clean_symbol = str(symbol).strip().upper()
        if not clean_symbol:
            raise DataFetchError("Symbol must be non-empty", symbol=symbol, endpoint="/api/v3/klines")
        if limit <= 0:
            raise DataFetchError("limit must be positive", symbol=clean_symbol, endpoint="/api/v3/klines")

        # Request one extra candle so dropping an open trailing candle still preserves `limit` closed bars.
        fetch_limit = min(1000, int(limit) + 1)
        raw = self._request_json(
            "/api/v3/klines",
            params={"symbol": clean_symbol, "interval": interval, "limit": fetch_limit},
            symbol=clean_symbol,
        )

        if raw is None or not isinstance(raw, list):
            raise DataFetchError(
                "Unexpected klines response structure",
                symbol=clean_symbol,
                endpoint="/api/v3/klines",
            )
        if len(raw) == 0:
            return _empty_klines_frame()

        rows: list[list[Any]] = []
        for entry in raw:
            if isinstance(entry, (list, tuple)) and len(entry) >= 11:
                rows.append(
                    [
                        entry[0],  # open_time ms
                        entry[1],  # open
                        entry[2],  # high
                        entry[3],  # low
                        entry[4],  # close
                        entry[5],  # volume
                        entry[6],  # close_time ms
                        entry[8],  # num_trades
                        entry[9],  # taker_buy_base
                        entry[10],  # taker_buy_quote
                    ]
                )

        if not rows:
            return _empty_klines_frame()

        df = pd.DataFrame(rows, columns=list(KLINE_COLUMNS))
        open_ms = pd.to_numeric(df["open_time"], errors="coerce")
        close_ms = pd.to_numeric(df["close_time"], errors="coerce")

        numeric_float_cols = (
            "open",
            "high",
            "low",
            "close",
            "volume",
            "taker_buy_base",
            "taker_buy_quote",
        )
        for col in numeric_float_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        df["num_trades"] = pd.to_numeric(df["num_trades"], errors="coerce").fillna(0).astype("int64")

        # Drop malformed rows, NaN/Inf, or invalid OHLC relationships.
        valid_mask = (
            open_ms.notna()
            & close_ms.notna()
            & (close_ms > open_ms)
            & np.isfinite(df["open"])
            & np.isfinite(df["high"])
            & np.isfinite(df["low"])
            & np.isfinite(df["close"])
            & np.isfinite(df["volume"])
            & (df["open"] > 0.0)
            & (df["high"] > 0.0)
            & (df["low"] > 0.0)
            & (df["close"] > 0.0)
            & (df["high"] >= df["low"])
            & (df["high"] >= np.maximum(df["open"], df["close"]))
            & (df["low"] <= np.minimum(df["open"], df["close"]))
            & (df["volume"] >= 0.0)
        )

        # Enforce CLOSED candles only: guard against local host clock drifting ahead of Binance server time.
        local_now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        with self._state_lock:
            offset_ms = self._server_clock_offset_ms
        if offset_ms is not None and offset_ms < 0:
            # Server Date header is behind local clock (note HTTP Date has 1s resolution: pad 1000ms safely).
            safe_now_ms = min(local_now_ms, local_now_ms + offset_ms - 1000)
        else:
            safe_now_ms = local_now_ms
        closed_mask = close_ms < safe_now_ms

        df = df.loc[valid_mask & closed_mask].copy()
        if df.empty:
            return _empty_klines_frame()

        df["open_time"] = pd.to_datetime(open_ms.loc[df.index].astype("int64"), unit="ms", utc=True)
        df["close_time"] = pd.to_datetime(close_ms.loc[df.index].astype("int64"), unit="ms", utc=True)

        df = (
            df.drop_duplicates(subset=["open_time"], keep="last")
            .sort_values("open_time", ascending=True)
            .tail(int(limit))
            .reset_index(drop=True)
        )
        return df.loc[:, list(KLINE_COLUMNS)]

    def get_ticker_24h(self) -> pd.DataFrame:
        """Fetch 24-hour rolling ticker statistics for all Binance SPOT symbols (1 call)."""
        raw = self._request_json("/api/v3/ticker/24hr")
        if raw is None or not isinstance(raw, list):
            raise DataFetchError(
                "Unexpected /ticker/24hr response structure",
                endpoint="/api/v3/ticker/24hr",
            )
        if len(raw) == 0:
            return _empty_ticker_24h_frame()

        df = pd.DataFrame(raw)
        if df.empty or "symbol" not in df.columns:
            return _empty_ticker_24h_frame()

        out = pd.DataFrame(index=df.index)
        out["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
        out["price_change"] = pd.to_numeric(df.get("priceChange"), errors="coerce").astype("float64")
        out["price_change_pct"] = pd.to_numeric(df.get("priceChangePercent"), errors="coerce").astype("float64")
        out["weighted_avg_price"] = pd.to_numeric(df.get("weightedAvgPrice"), errors="coerce").astype("float64")
        out["last_price"] = pd.to_numeric(df.get("lastPrice"), errors="coerce").astype("float64")
        out["open_price"] = pd.to_numeric(df.get("openPrice"), errors="coerce").astype("float64")
        out["high_price"] = pd.to_numeric(df.get("highPrice"), errors="coerce").astype("float64")
        out["low_price"] = pd.to_numeric(df.get("lowPrice"), errors="coerce").astype("float64")
        out["volume"] = pd.to_numeric(df.get("volume"), errors="coerce").astype("float64")
        out["quote_volume"] = pd.to_numeric(df.get("quoteVolume"), errors="coerce").astype("float64")
        out["open_time"] = pd.to_datetime(
            pd.to_numeric(df.get("openTime"), errors="coerce"),
            unit="ms",
            utc=True,
        )
        out["close_time"] = pd.to_datetime(
            pd.to_numeric(df.get("closeTime"), errors="coerce"),
            unit="ms",
            utc=True,
        )
        out["count"] = pd.to_numeric(df.get("count"), errors="coerce").fillna(0).astype("int64")
        return out.loc[:, list(TICKER_24H_COLUMNS)].reset_index(drop=True)

    def get_book_ticker(self) -> pd.DataFrame:
        """Fetch best bid/ask prices and quantities for all Binance SPOT symbols (1 call)."""
        raw = self._request_json("/api/v3/ticker/bookTicker")
        if raw is None or not isinstance(raw, list):
            raise DataFetchError(
                "Unexpected /ticker/bookTicker response structure",
                endpoint="/api/v3/ticker/bookTicker",
            )
        if len(raw) == 0:
            return _empty_book_ticker_frame()

        df = pd.DataFrame(raw)
        if df.empty or "symbol" not in df.columns:
            return _empty_book_ticker_frame()

        out = pd.DataFrame(index=df.index)
        out["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
        out["bid_price"] = pd.to_numeric(df.get("bidPrice"), errors="coerce").astype("float64")
        out["bid_qty"] = pd.to_numeric(df.get("bidQty"), errors="coerce").astype("float64")
        out["ask_price"] = pd.to_numeric(df.get("askPrice"), errors="coerce").astype("float64")
        out["ask_qty"] = pd.to_numeric(df.get("askQty"), errors="coerce").astype("float64")
        return out.loc[:, list(BOOK_TICKER_COLUMNS)].reset_index(drop=True)

    def get_depth(self, symbol: str, limit: int = 20) -> dict[str, Any]:
        """Fetch order book snapshot for a single SPOT symbol.

        Returns a dict containing symbol, last_update_id, UTC timestamp, and
        sorted bids/asks DataFrames with columns ['price', 'qty', 'notional'].
        """
        clean_symbol = str(symbol).strip().upper()
        if not clean_symbol:
            raise DataFetchError("Symbol must be non-empty", symbol=symbol, endpoint="/api/v3/depth")
        if limit not in VALID_DEPTH_LIMITS:
            # Snap to nearest valid Binance depth limit >= requested limit.
            valid = [v for v in VALID_DEPTH_LIMITS if v >= limit]
            limit = valid[0] if valid else VALID_DEPTH_LIMITS[-1]

        raw = self._request_json(
            "/api/v3/depth",
            params={"symbol": clean_symbol, "limit": limit},
            symbol=clean_symbol,
        )
        if not isinstance(raw, dict) or "bids" not in raw or "asks" not in raw:
            raise DataFetchError(
                "Unexpected /depth response structure",
                symbol=clean_symbol,
                endpoint="/api/v3/depth",
            )

        def _parse_side(levels: Any, ascending: bool) -> pd.DataFrame:
            empty = pd.DataFrame(
                {
                    "price": pd.Series(dtype="float64"),
                    "qty": pd.Series(dtype="float64"),
                    "notional": pd.Series(dtype="float64"),
                }
            )
            if not isinstance(levels, list) or len(levels) == 0:
                return empty
            side_df = pd.DataFrame(levels, columns=["price", "qty"])
            side_df["price"] = pd.to_numeric(side_df["price"], errors="coerce").astype("float64")
            side_df["qty"] = pd.to_numeric(side_df["qty"], errors="coerce").astype("float64")
            side_df = side_df.loc[
                side_df["price"].notna()
                & side_df["qty"].notna()
                & (side_df["price"] > 0.0)
                & (side_df["qty"] > 0.0)
            ].copy()
            if side_df.empty:
                return empty
            side_df["notional"] = (side_df["price"] * side_df["qty"]).astype("float64")
            return side_df.sort_values("price", ascending=ascending).reset_index(drop=True)

        bids_df = _parse_side(raw.get("bids"), ascending=False)
        asks_df = _parse_side(raw.get("asks"), ascending=True)

        last_update_id = raw.get("lastUpdateId")
        try:
            parsed_update_id = int(last_update_id) if last_update_id is not None else 0
        except (TypeError, ValueError):
            parsed_update_id = 0

        return {
            "symbol": clean_symbol,
            "last_update_id": parsed_update_id,
            "timestamp": datetime.now(timezone.utc),
            "bids": bids_df,
            "asks": asks_df,
        }
