# Early Breakout Hunter (Binance SPOT)

> **PAPER TRADING ONLY, not financial advice.**  
> Read-only Binance SPOT public REST scanner (no API keys, never places orders). Prioritizes **fewer, higher-quality** signals; when uncertain, outputs **NO TRADE** (or **AVOID** when bearish). Empty scan results are a valid outcome.

---

## Architecture (7-Layer Pipeline)

1. **Layer 1 — BTC Market Gate (`features.py`, `trap_filters.py`)**: Checks closed `BTCUSDT` 15m candles for sharp drops (`-1.2%` 15m / `-2.5%` 1h) or downside ATR volatility shocks. If triggered, all altcoin longs are blocked (`RISK-OFF`).
2. **Layer 2 — Universe Construction (`universe.py`)**: Uses **one** `/api/v3/ticker/24hr` call and **one** `/api/v3/ticker/bookTicker` call. Excludes non-USDT pairs, stablecoins/fiat bases, leveraged tokens (`UP`/`DOWN`/`BULL`/`BEAR` while preserving legitimate tokens like `JUP`/`SYRUP`), young listings (`< 14d` / incomplete 24h window), 24h quote volume `< $3M`, trade count `< 1000`, and bid-ask spread `> 0.15%`. No price cap.
3. **Layer 3 — Cheap Screen (`universe.py`)**: Ranks eligible pairs across consecutive snapshots by recent `quoteVolume` delta rate vs 24h average rate, early positive price change, and trade activity; retains the top 50 candidates.
4. **Layer 4 — Multi-Timeframe Kline Features (`features.py`)**: Fetches **closed** `1m`, `5m`, and `15m` candles concurrently (`ThreadPoolExecutor`, 6 workers) and computes median/MAD volume z-score, expanded candle count, move/ATR(14), N-candle breakout with top-30% close position, 100-bar Bollinger bandwidth percentile & expansion, taker buy ratio & slope, 1h relative strength vs BTC, VWAP distance in ATR, RSI, causal fractal swing resistance (`lookback=3`), 15m trend state, wash-trade proxies, and weighted `early_score` (0–100).
5. **Layer 5 — Hard Trap Filters (`trap_filters.py`)**: Hard-rejects `single_candle_spike` (`>70%`), `long_upper_wick` (`>50%`), `churn`, `low_taker_buy`, `wash_trading`, `overextended`, `late_pump` (`>20%` 24h), `rolling_over`, `resistance_overhead` (`<1.5 ATR`), `btc_dump_gate`, and `insufficient_history`, while returning non-fatal `SoftPenalty` risks separately.
6. **Layer 6 — Confirmation State Machine (`watchlist.py`)**: Tracks `DETECTED -> CONFIRMING -> CONFIRMED` across `confirm_scans` consecutive clean scans, requiring held breakout closes/retest, healthy volume, and healthy taker-buy aggression. Transitions to `INVALIDATED`, `EXPIRED`, or `LATE` on failure, and serializes to/from `dict` (`st.session_state` or SQLite).
7. **Layer 7 — Trade Plan & Journal (`trade_plan.py`, `tracker.py`)**: Generates a limit-zone entry near the breakout/retest level (never market-chasing), structural base + ATR stop, TP1 (50% partial) / TP2 + trailing & time-stop rules, R:R measured to nearest overhead swing resistance, equity risk position sizing (`size = equity * risk% / stop_distance`), and secondary 5–10s bid-wall persistence check. Logs all `CONFIRMED` and `BUY` events to SQLite (`breakout_journal.db`).

---

## Quick Start

### 1. Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Unit Tests
```bash
pytest -v
```
To run individual test suites:
```bash
pytest -v tests/test_universe.py
pytest -v tests/test_features_and_traps.py
pytest -v tests/test_watchlist_and_trade_plan.py
pytest -v tests/test_tracker_and_backtest.py
```

### 3. Launch the Streamlit Scanner
```bash
streamlit run app.py
```
- Use **Run Scan Now** in the sidebar for an immediate pass, or enable **Timed Auto-Refresh** (first scan builds the snapshot baseline; subsequent scans compute live `quoteVolume` deltas and advance the `DETECTED -> CONFIRMING -> CONFIRMED` state machine).

---

## Tuning Guide

All thresholds live exclusively in `config.py` (and are exposed in the Streamlit sidebar):

1. **Always validate changes out-of-sample first**: Use `run_walk_forward_backtest()` in `backtest.py` (first 60% in-sample tuning, strictly reporting only the final 40% out-of-sample split) before adopting looser thresholds in live scanning.
2. **Getting too few signals?**
   - Lower `confirm.confirm_scans` from `3` to `2` (or `confirm.min_confirm_score` from `65.0` to `60.0`) rather than disabling trap filters.
   - Increase `universe.cheap_screen_top_n` from `50` to `75` if mid-cap breakouts are being missed before Layer 4 (watch `X-MBX-USED-WEIGHT-1M` in the status bar).
3. **Getting too many false breakouts / fast stop-outs?**
   - Raise `traps.min_taker_buy_ratio` (`0.52 -> 0.55`) and `confirm.min_confirm_rvol` (`1.3 -> 1.5`).
   - Tighten `traps.max_upper_wick_ratio` (`0.50 -> 0.40`) and `trade.min_reward_risk_ratio` (`1.8 -> 2.1`).
   - Require `15m` trend alignment by increasing `traps.soft_penalty_15m_downtrend` / `soft_penalty_15m_range`.
4. **Rate-limit hygiene**: Keep `max_workers <= 6` and `scan_interval_sec >= 30` so `X-MBX-USED-WEIGHT-1M` stays well below `weight_pause_threshold` (`4800 / 6000`).
