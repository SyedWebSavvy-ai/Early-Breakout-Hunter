"""Configuration dataclasses for Early Breakout Hunter.

All quantitative thresholds, filters, state-machine bounds, trade-planning
parameters, and API client limits live here. No magic numbers elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class UniverseConfig:
    """Layer 2 & Layer 3 universe filtering and cheap-screen thresholds."""

    # Only scan SPOT pairs quoted in this asset.
    quote_asset: str = "USDT"
    # Stablecoins and fiat-pegged base assets excluded from breakout scanning.
    excluded_bases: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {
                "USDT",
                "USDC",
                "BUSD",
                "TUSD",
                "FDUSD",
                "USDP",
                "DAI",
                "USDE",
                "PYUSD",
                "USDD",
                "USD1",
                "BFUSD",
                "XUSD",
                "UST",
                "USTC",
                "SUSD",
                "GUSD",
                "PAX",
                "LUSD",
                "FRAX",
                "EUR",
                "EURI",
                "AEUR",
                "GBP",
                "AUD",
                "TRY",
                "BRL",
                "PLN",
                "RON",
                "UAH",
                "ZAR",
                "JPY",
                "ARS",
                "MXN",
                "CZK",
                "RUB",
                "BIDR",
                "IDRT",
                "NGN",
                "VAI",
                "PAXG",
            }
        )
    )
    # Leveraged token suffixes excluded from SPOT universe.
    leveraged_suffixes: tuple[str, ...] = ("UP", "DOWN", "BULL", "BEAR")
    # Legitimate non-leveraged base symbols whose names end in a leveraged suffix.
    known_non_leveraged_bases: frozenset[str] = field(
        default_factory=lambda: frozenset({"JUP", "SYRUP", "SOUP", "COUP"})
    )
    # Non-crypto synthetic stock/ETF tickers or anomalous symbols excluded from crypto SPOT universe.
    excluded_bases_extra: frozenset[str] = field(
        default_factory=lambda: frozenset({"U", "GOOGLB", "SNDKB", "SOXSB"})
    )
    # Lower price bound ($) for detecting unlisted/unlabeled USD-pegged stablecoin-like pairs.
    stable_like_price_min: float = 0.97
    # Upper price bound ($) for detecting unlisted/unlabeled USD-pegged stablecoin-like pairs.
    stable_like_price_max: float = 1.03
    # Maximum 24h (high - low) / low (%) range below which a ~$1 pair is treated as stablecoin-like.
    stable_like_max_range_pct: float = 0.5
    # Minimum listing age in days to avoid unstable new-listing price discovery.
    min_listing_age_days: int = 14
    # Minimum 24h rolling window duration (hours) expected in /ticker/24hr for mature pairs.
    min_ticker_window_hours: float = 23.0
    # Minimum 24-hour quote volume in USDT ($3,000,000).
    min_quote_volume_24h: float = 3_000_000.0
    # Maximum bid-ask spread in percent: (ask - bid) / mid * 100 <= 0.15%.
    max_spread_pct: float = 0.15
    # Minimum 24h trade count to filter dead or anomalous low-print pairs.
    min_trade_count_24h: int = 1000
    # Number of top-ranked symbols kept after Layer 3 cheap screen.
    cheap_screen_top_n: int = 50
    # Minimum elapsed seconds between snapshots to trust quoteVolume deltas.
    cheap_screen_min_dt_seconds: float = 5.0
    # Maximum elapsed seconds between snapshots before treating previous snapshot as stale.
    cheap_screen_max_dt_seconds: float = 3600.0
    # Minimum 24h price change (%) allowed into cheap screen (filters heavy dumpers).
    cheap_screen_min_price_change_pct: float = -5.0
    # Ideal early-breakout 24h price change (%) peak anchor for cheap-screen scoring.
    cheap_screen_ideal_price_change_pct: float = 8.0
    # 24h price change (%) above which moves are treated as late/extended in cheap screen.
    cheap_screen_max_price_change_pct: float = 35.0
    # Cap on recent-vs-24h volume acceleration multiple to curb single-tick spikes.
    vol_accel_cap: float = 20.0
    # Weight of recent quoteVolume acceleration in Layer 3 composite score.
    rank_weight_vol_accel: float = 0.55
    # Weight of early positive price change in Layer 3 composite score.
    rank_weight_price_change: float = 0.25
    # Weight of trade count activity in Layer 3 composite score.
    rank_weight_trade_count: float = 0.20
    # Directional damping on volume acceleration when both 24h change and snapshot delta are negative.
    cheap_screen_neg_price_vol_damping: float = 0.25
    # Directional damping on volume acceleration when recent snapshot delta price is negative.
    cheap_screen_neg_delta_vol_damping: float = 0.40
    # Blend weight of recent snapshot price delta in cheap-screen price scoring when valid deltas exist.
    cheap_screen_delta_price_weight: float = 0.35


@dataclass(frozen=True)
class FeatureConfig:
    """Layer 1 BTC gate and Layer 4 multi-timeframe kline feature parameters."""

    # Anchor symbol for Layer 1 market-wide BTC regime gate.
    btc_symbol: str = "BTCUSDT"
    # Timeframe used for BTC market regime check.
    btc_interval: str = "15m"
    # Number of closed BTC candles requested for regime features.
    btc_kline_limit: int = 120
    # Timeframes fetched and evaluated per candidate in Layer 4.
    timeframes: tuple[str, ...] = ("1m", "5m", "15m")
    # Closed candle fetch counts per timeframe.
    kline_limit_1m: int = 200
    kline_limit_5m: int = 200
    kline_limit_15m: int = 200
    # Minimum closed candles required per timeframe to avoid unstable indicators.
    min_bars_1m: int = 40
    min_bars_5m: int = 60
    min_bars_15m: int = 55
    # Whether 1m candle history is mandatory (True in live scanner, False in 5m/15m-only backtests).
    require_1m_history: bool = True
    # Fast, medium, and slow EMA periods.
    ema_fast: int = 9
    ema_mid: int = 21
    ema_slow: int = 50
    # EMA21-EMA50 relative separation (%) below which 15m trend is treated as RANGE.
    trend_flat_band_pct: float = 0.15
    # Relative Strength Index (RSI) lookback period.
    rsi_period: int = 14
    # Average True Range (ATR) lookback period.
    atr_period: int = 14
    # Bollinger Bands rolling window length.
    bb_period: int = 20
    # Bollinger Bands standard deviation multiplier.
    bb_std: float = 2.0
    # Rolling lookback (bars) for Bollinger bandwidth percentile rank.
    bb_percentile_window: int = 100
    # Baseline bars for checking recent Bollinger bandwidth expansion.
    bb_expansion_lookback: int = 5
    # Volume moving average lookback for RVOL calculation.
    vol_ma_period: int = 20
    # Baseline prior bars for median/MAD robust volume z-score.
    vol_z_lookback: int = 50
    # Robust volume z-score threshold to count a candle as volume-expanded.
    vol_expanded_z_threshold: float = 2.0
    # Trailing candle window for counting volume-expanded candles.
    vol_expanded_window: int = 3
    # Short and medium impulse windows (bars) for move/ATR(14).
    move_atr_short_window: int = 3
    move_atr_long_window: int = 6
    # Rolling high/low lookback (bars) for breakout resistance level.
    breakout_lookback: int = 20
    # Minimum close location within candle range (top 30% = 0.70) for valid breakout close.
    breakout_min_close_pos: float = 0.70
    # Recent window (bars) for volatility compression / squeeze ratio.
    compression_lookback: int = 12
    # Rolling baseline window for taker buy aggression ratio.
    taker_buy_ma_period: int = 10
    # Trailing window for mean taker buy ratio.
    taker_buy_mean_window: int = 3
    # Trailing window for linear regression slope of taker buy ratio.
    taker_buy_slope_window: int = 5
    # Number of 5m bars representing 1 hour for BTC relative strength.
    rel_strength_1h_bars_5m: int = 12
    # Number of 15m bars representing 1 hour for BTC regime check.
    btc_1h_bars_15m: int = 4
    # Minimum UTC-session 5m bars before preferring session VWAP over rolling VWAP.
    vwap_min_session_bars: int = 6
    # Fallback rolling 5m window (bars) for VWAP when UTC session just started.
    vwap_rolling_window: int = 48
    # Fractal swing lookback/forward bars on each side for overhead resistance detection.
    swing_fractal_lookback: int = 3
    # Baseline bars for median trade size and volume/trade wash-trade proxies.
    wash_baseline_window: int = 50
    # MAD-to-sigma Gaussian consistency factor (1 / Phi^-1(0.75)).
    mad_scale_factor: float = 1.4826
    # Early-breakout composite score (0-100) component weights (must sum to 1.0).
    score_weight_volume_impulse: float = 0.22
    score_weight_breakout_quality: float = 0.22
    score_weight_bb_squeeze: float = 0.15
    score_weight_order_flow: float = 0.18
    score_weight_rel_strength: float = 0.13
    score_weight_trend_vwap: float = 0.10
    # Normalization anchors for early_score subcomponents.
    score_vol_z_target: float = 4.0
    score_move_atr_ideal: float = 2.0
    score_move_atr_max: float = 4.5
    score_bb_low_pct_anchor: float = 40.0
    score_taker_buy_anchor: float = 0.62
    score_rel_strength_target_pct: float = 3.0
    score_vwap_atr_ideal: float = 1.5
    score_vwap_atr_max: float = 3.5


@dataclass(frozen=True)
class TrapConfig:
    """Layer 1 & Layer 5 hard-reject trap and market-gate thresholds."""

    # BTC 15m return (%) below which all altcoin longs are blocked.
    btc_max_drop_15m_pct: float = -1.2
    # BTC 1h return (%) below which all altcoin longs are blocked.
    btc_max_drop_1h_pct: float = -2.5
    # BTC current candle range / ATR ratio above which BTC volatility shock blocks longs.
    btc_max_atr_spike_ratio: float = 2.5
    # Maximum share of recent 3-6 bar net move allowed from a single candle (>70% rejects).
    max_single_candle_move_share: float = 0.70
    # Minimum recent move (in ATRs) before checking single-candle spike dominance.
    min_move_atr_for_spike_check: float = 0.75
    # Maximum upper wick proportion of total candle range (>50% rejects exhaustion).
    max_upper_wick_ratio: float = 0.50
    # Minimum volume z-score to flag churn when price fails to make progress.
    churn_min_vol_zscore: float = 1.8
    # Maximum body-to-range ratio allowed on a high-volume churn bar.
    churn_max_body_ratio: float = 0.28
    # Maximum net 3-bar move (in ATRs) allowed on a high-volume churn bar.
    churn_max_move_atr: float = 0.45
    # Minimum ATR range multiple for flagging a high-volume wide-range small-body distribution bar as churn.
    churn_wide_bar_min_atr: float = 1.0
    # Maximum 1m RSI allowed before rejecting blow-off overbought conditions.
    max_rsi_1m: float = 82.0
    # Maximum 5m RSI allowed before rejecting overbought chase.
    max_rsi_5m: float = 78.0
    # Maximum 15m RSI allowed before rejecting extended higher-timeframe exhaustion.
    max_rsi_15m: float = 75.0
    # Hard RSI overbought ceiling when no recent pullback/cooldown occurred.
    max_rsi_overextended: float = 80.0
    # RSI level within recent bars indicating a valid pullback/cooldown occurred.
    rsi_pullback_threshold: float = 72.0
    # Lookback bars for checking recent RSI pullback.
    rsi_pullback_lookback: int = 5
    # Minimum RSI point dip from recent peak required to qualify as a genuine pullback.
    rsi_pullback_min_drop: float = 1.5
    # Maximum distance (in 5m ATR multiples) above VWAP before rejecting overextension.
    max_vwap_distance_atr: float = 3.5
    # Maximum distance (in 5m ATR multiples) above 5m EMA21 before rejecting chasing.
    max_extension_above_ema21_atr: float = 3.0
    # Maximum single-candle range in ATR multiples before rejecting climactic spike.
    max_single_candle_atr_multiple: float = 3.5
    # Single-candle SHARE rule only applies when the dominant bar is itself climactic
    # (range >= this many ATRs). A 0.8-2 ATR breakout candle is the early signal, not a trap.
    spike_min_candle_atr: float = 2.0
    # Maximum 24h % price gain allowed before rejecting as late pump (>20%).
    max_24h_pump_pct: float = 20.0
    # Minimum 5m relative volume (RVOL) required to confirm genuine participation.
    min_rvol_5m: float = 1.5
    # Minimum 3-bar mean taker buy ratio to verify buyer aggression.
    min_taker_buy_ratio: float = 0.52
    # Minimum latest-candle taker buy ratio to avoid selling-into-breakout bars.
    min_taker_buy_last_5m: float = 0.48
    # Wash-trade proxy: max avg trade size multiple vs symbol's own median on elevated volume.
    wash_max_avg_trade_size_ratio: float = 4.0
    # Wash-trade proxy: max ratio of (volume / median_vol) to (num_trades / median_trades).
    wash_max_vol_to_trades_ratio: float = 3.5
    # Wash-trade proxy: minimum trade prints required on a high-volume breakout candle.
    wash_min_trades_on_spike: int = 25
    # Rolling-over detection: minimum prior impulse (ATR) before lower highs trigger rejection.
    rolling_over_min_peak_atr: float = 1.5
    # Rolling-over detection: consecutive lower highs after peak required to reject.
    rolling_over_min_lower_highs: int = 2
    # Minimum distance (in 5m ATRs) to nearest confirmed overhead swing resistance.
    min_resistance_clearance_atr: float = 1.5
    # Maximum live bid-ask spread (%) allowed at execution/trap-check layer.
    max_spread_pct: float = 0.15
    # Order book depth levels inspected per candidate.
    depth_limit: int = 20
    # Minimum total bid + ask USDT notional in top depth levels to reject thin books.
    min_top_depth_usdt: float = 15_000.0
    # Minimum order book imbalance (bid - ask) / (bid + ask) to reject heavy sell walls.
    min_orderbook_imbalance: float = -0.35
    # Maximum consecutive green 5m candles allowed without consolidation/pullback.
    max_consecutive_green_candles: int = 7
    # Minimum close location within candle range (close - low) / (high - low) on 5m.
    min_close_position_in_bar: float = 0.45
    # Soft-penalty thresholds and point deductions (non-fatal risks AGAINST).
    soft_rsi_warm_5m: float = 72.0
    soft_penalty_rsi_warm: float = 6.0
    soft_penalty_15m_downtrend: float = 12.0
    soft_penalty_15m_range: float = 4.0
    soft_near_resistance_atr: float = 2.2
    soft_penalty_near_resistance: float = 6.0
    soft_late_24h_pct: float = 12.0
    soft_penalty_late_24h: float = 5.0
    soft_penalty_neg_taker_slope: float = 5.0
    soft_spread_warn_pct: float = 0.10
    soft_penalty_spread_warn: float = 4.0


@dataclass(frozen=True)
class ConfirmConfig:
    """Layer 6 confirmation state machine parameters."""

    # Consecutive clean scans required to reach CONFIRMED (1=DETECTED, 2..N-1=CONFIRMING, N=CONFIRMED).
    confirm_scans: int = 3
    # Minimum early_score (0-100) required to register an initial DETECTED setup.
    min_detect_score: float = 50.0
    # Maximum 5m bars from DETECTED to CONFIRMED before marking setup EXPIRED.
    confirm_window_candles: int = 3
    # Maximum % price extension above trigger level before marking setup LATE.
    max_chase_pct_from_trigger: float = 1.8
    # Relative % tolerance below breakout level before immediate close-below invalidation (0.0 = strict).
    invalidation_below_level_pct: float = 0.0
    # ATR buffer below breakout trigger for structural invalidation checks.
    invalidation_buffer_atr: float = 0.5
    # Retest proximity band (%) around breakout level to count a successful hold/retest.
    retest_band_pct: float = 0.35
    # Minimum closed confirmation candles holding above trigger to reach CONFIRMED.
    min_hold_closes: int = 2
    # Minimum relative volume during confirmation hold bars.
    min_confirm_rvol: float = 1.3
    # Minimum robust 5m volume z-score during confirmation (prevents volume collapse).
    min_confirm_vol_z: float = 0.5
    # RVOL floor below which an active setup invalidates due to volume death.
    invalidation_min_rvol: float = 0.70
    # Minimum composite signal score (0-100) required to emit BUY.
    min_confirm_score: float = 65.0
    # Wall-clock TTL in seconds before stale unconfirmed setups expire.
    state_ttl_seconds: int = 900


@dataclass(frozen=True)
class TradeConfig:
    """Layer 7 spot trade-plan, risk-management, and sizing parameters."""

    # Reference portfolio equity in USDT for position sizing.
    account_equity_usdt: float = 10_000.0
    # Maximum account equity risked per trade (%).
    risk_per_trade_pct: float = 0.75
    # Maximum spot allocation per trade (% of equity).
    max_position_pct: float = 15.0
    # Recent 5m bars inspected to identify breakout base structure low for stop placement.
    stop_structure_lookback: int = 8
    # Stop loss distance below breakout base/entry in 5m ATR multiples.
    stop_atr_multiple: float = 1.5
    # ATR buffer placed beneath structural base low.
    stop_base_atr_buffer: float = 0.35
    # Minimum stop distance (%) to avoid noise stop-outs.
    min_stop_pct: float = 0.8
    # Maximum stop distance (%) allowed for valid early-breakout risk geometry.
    max_stop_pct: float = 4.5
    # Entry zone maximum discount (%) below breakout level for pullback limit bids.
    entry_retest_discount_pct: float = 0.25
    # Entry zone ATR depth below breakout level.
    entry_zone_atr_below: float = 0.35
    # Entry zone maximum % above breakout level (prevents market-chasing).
    entry_max_above_breakout_pct: float = 0.65
    # Maximum % current price may sit above breakout level before trade plan rejects chasing.
    max_entry_chase_pct: float = 1.8
    # Entry zone upper slippage buffer (%) above current reference price.
    entry_slippage_buffer_pct: float = 0.10
    # Maximum acceptable estimated entry slippage (%) before rejecting thin/wide execution.
    max_estimated_slippage_pct: float = 0.35
    # Take-profit 1 Risk:Reward multiple (closes tp1_close_pct of position).
    tp1_rr: float = 1.5
    # Percentage of position closed at TP1 (half = 50%).
    tp1_close_pct: float = 50.0
    # Take-profit 2 Risk:Reward multiple (target for remaining half / trail).
    tp2_rr: float = 2.5
    # Take-profit 3 stretch Risk:Reward multiple.
    tp3_rr: float = 4.0
    # Minimum Risk:Reward ratio (measured to nearest real resistance) required to issue BUY.
    min_reward_risk_ratio: float = 1.8
    # Minimum blended TP1/TP2 Risk:Reward ratio net of entry/exit fees & slippage.
    min_net_reward_risk_ratio: float = 1.15
    # Assumed Binance spot trading fee per side (%).
    fee_pct_per_side: float = 0.10
    # Conservative exit slippage (%) assumed on stop-loss, trailing, VWAP, and time-stop exits.
    exit_slippage_pct: float = 0.05
    # Include round-trip trading fees and entry/exit slippage in stop-loss position sizing.
    include_costs_in_sizing: bool = True
    # Post-TP1 trailing stop ATR multiple and 5m EMA period.
    trailing_atr_multiple: float = 1.5
    trailing_ema_period: int = 21
    # Minimum favorable R-progress required within time_stop_candles_5m before time-stop exit.
    time_stop_min_progress_r: float = 0.5
    # Time stop in closed 5m candles if trade stalls without hitting progress threshold.
    time_stop_candles_5m: int = 12
    # Plan validity window in seconds before entry order setup expires.
    plan_expiry_seconds: int = 900
    # Trade grade thresholds (net score & net R:R).
    grade_a_min_score: float = 78.0
    grade_a_min_rr: float = 2.2
    grade_b_min_score: float = 65.0
    # Secondary depth persistence check parameters (5-10s re-sample, never primary).
    depth_persistence_wait_sec: float = 7.0
    depth_persistence_min_wait_sec: float = 5.0
    depth_persistence_max_wait_sec: float = 10.0
    wall_min_notional_usdt: float = 5_000.0
    wall_median_multiple: float = 3.0
    wall_price_match_pct: float = 0.05
    wall_vanish_remaining_ratio: float = 0.35
    depth_spoof_penalty_points: float = 8.0


@dataclass(frozen=True)
class TrackerConfig:
    """SQLite signal journal and post-signal outcome evaluation parameters."""

    # Default SQLite database path for persisted CONFIRMED and BUY signals.
    journal_db_path: str = "breakout_journal.db"
    # Post-signal evaluation horizons in minutes (+15m, +30m, +60m, +4h).
    eval_horizons_minutes: tuple[int, ...] = (15, 30, 60, 240)
    # Tolerance in seconds for matching Binance close_time (e.g. :59.999) to exact horizon cutoff.
    horizon_close_tolerance_sec: int = 5
    # Default entry/exit slippage assumption (%) when live depth slippage is unavailable.
    default_eval_slippage_pct: float = 0.05
    # Early score buckets for outcome breakdown analytics: (label, low_inclusive, high_exclusive).
    score_buckets: tuple[tuple[str, float, float], ...] = (
        ("0-50", 0.0, 50.0),
        ("50-65", 50.0, 65.0),
        ("65-75", 65.0, 75.0),
        ("75-85", 75.0, 85.0),
        ("85-100", 85.0, 100.01),
    )


@dataclass(frozen=True)
class BacktestConfig:
    """Walk-forward historical replay parameters."""

    # Fraction of chronological timeline reserved for in-sample parameter tuning (first 60%).
    in_sample_ratio: float = 0.60
    # Candidate min_confirm_score grid evaluated ONLY on the first 60% in-sample split.
    tune_min_confirm_scores: tuple[float, ...] = (60.0, 65.0, 72.0)
    # Candidate min_reward_risk_ratio grid evaluated ONLY on the first 60% in-sample split.
    tune_min_rr_ratios: tuple[float, ...] = (1.8, 2.0, 2.2)
    # Minimum trades required during in-sample tuning to prefer a candidate over default config.
    tune_min_trades: int = 3
    # Drawdown penalty coefficient used in internal in-sample objective (expectancy - w * max_dd_r).
    tune_drawdown_penalty_weight: float = 0.25
    # Minimum closed 5m warmup bars required before replay timestamp starts emitting signals.
    min_warmup_bars_5m: int = 60
    # Cooldown bars after a simulated trade closes before re-entering the same symbol.
    reentry_cooldown_bars_5m: int = 6
    # Number of 5m bars in a 24-hour window for causal rolling 24h return in historical replay.
    bars_24h_5m: int = 288
    # Require explicit limit-zone touch (low <= limit_price) before plan expiry instead of unconditional fill.
    require_limit_fill: bool = True
    # Limit fill price anchor within TradePlan zone: "entry_mid" (conservative) or "entry_high".
    limit_fill_anchor: str = "entry_mid"
    # Local cache directory for paginated historical Binance SPOT klines.
    history_cache_dir: str = ".kline_cache"


@dataclass(frozen=True)
class CandlePatternConfig:
    """Optional closed-candle context analysis, candle stop, and walk-forward research parameters."""

    # Master switch for features.py bonus/penalty integration (default OFF until validated OOS).
    enabled: bool = False
    # Bullish engulfing: minimum current candle body-to-range ratio.
    engulf_min_body_ratio: float = 0.45
    # Bullish engulfing: minimum current body / prior body expansion multiple.
    engulf_min_body_expansion: float = 1.05
    # Pin bar rejection: minimum lower wick share of total bar range.
    pin_min_lower_wick_ratio: float = 0.55
    # Pin bar rejection: minimum close location in bar range (top 30% = 0.70).
    pin_min_close_pos: float = 0.70
    # Pin bar rejection: maximum upper wick share of total bar range.
    pin_max_upper_wick_ratio: float = 0.20
    # Inside bar breakout: minimum close location in bar range for breakout confirmation.
    inside_min_close_pos: float = 0.65
    # Strong close breakout: N-bar prior high lookback for breakout trigger.
    strong_breakout_lookback: int = 20
    # Strong close breakout: minimum body-to-range ratio.
    strong_min_body_ratio: float = 0.50
    # Strong close breakout: minimum close location in bar range (top 30% = 0.70).
    strong_min_close_pos: float = 0.70
    # Failed breakout wick (trap): N-bar prior high lookback probed by upper wick.
    failed_breakout_lookback: int = 20
    # Failed breakout wick (trap): minimum upper wick share of total bar range.
    failed_min_upper_wick_ratio: float = 0.45
    # Failed breakout wick (trap): max close location in bar range when rejecting back from breakout.
    failed_max_close_pos: float = 0.55
    # Candle context gating: ATR period for tolerance bands and candle_stop().
    context_atr_period: int = 14
    # Candle context gating: causal swing-low lookback/forward bars on each side.
    context_swing_lookback: int = 3
    # Candle context gating: breakout-retest lookback (bars) for prior resistance/retest zone.
    context_breakout_lookback: int = 20
    # Candle context gating: max bars after a breakout that the broken level remains active as a retest zone.
    context_retest_max_age_bars: int = 24
    # Candle context gating: max ATR distance from breakout-retest zone or swing support.
    context_zone_atr_tolerance: float = 0.60
    # Candle context gating: fallback % proximity tolerance when ATR is unavailable.
    context_zone_pct_tolerance: float = 0.45
    # Candle context gating: rolling volume MA period for relative volume check.
    context_vol_ma_period: int = 20
    # Candle context gating: minimum relative volume required for a pattern to count.
    context_min_rvol: float = 1.30
    # Candle context gating: minimum taker buy ratio (taker_buy_base / volume) for bullish patterns.
    context_min_taker_buy_ratio: float = 0.52
    # Whether failed_breakout_wick trap context also gates on taker_buy_ratio >= threshold.
    context_require_taker_buy_for_trap: bool = False
    # Bonus early_score points per contextual bullish pattern (capped by max_total_bonus_points).
    bonus_bullish_engulfing: float = 4.0
    bonus_pin_bar_rejection: float = 4.0
    bonus_inside_bar_breakout: float = 5.0
    bonus_strong_close_breakout: float = 5.0
    # Maximum total bonus points added to early_score from contextual candle patterns.
    max_total_bonus_points: float = 8.0
    # Trap penalty points deducted from early_score when failed_breakout_wick fires in context.
    trap_penalty_failed_breakout_wick: float = 12.0
    # candle_stop() helper: number of closed bars (including signal bar) inspected for base low.
    stop_base_lookback: int = 3
    # candle_stop() helper: ATR buffer subtracted beneath signal-candle/base low.
    stop_atr_buffer: float = 0.35
    # candle_stop() helper: minimum stop distance in ATRs (below this is noise zone -> reject).
    min_stop_atr: float = 0.60
    # candle_stop() helper: maximum stop distance in ATRs (above this destroys R:R -> reject).
    max_stop_atr: float = 3.00
    # pattern_research.py: TP1 / TP2 R-multiples and TP1 partial close share (%).
    research_tp1_rr: float = 1.5
    research_tp2_rr: float = 3.0
    research_tp1_close_pct: float = 50.0
    # pattern_research.py: forward horizon bars (5m x 48 = 4h) and walk-forward IS ratio.
    research_horizon_bars: int = 48
    research_in_sample_ratio: float = 0.60
    # pattern_research.py: in-sample tuning grid for (min_rvol, min_taker_buy_ratio).
    research_tune_rvol_grid: tuple[float, ...] = (1.1, 1.3, 1.6)
    research_tune_taker_buy_grid: tuple[float, ...] = (0.50, 0.52, 0.56)
    research_tune_min_trades: int = 3
    research_tune_dd_penalty: float = 0.25
    # pattern_research.py: minimum OOS thresholds to avoid "NO EDGE - disabled" flag.
    research_min_oos_trades: int = 3
    research_min_oos_expectancy: float = 0.05
    research_min_oos_profit_factor: float = 1.15


@dataclass(frozen=True)
class ScanConfig:
    """Top-level scanner configuration and Binance REST transport settings."""

    # Primary Binance public REST endpoint.
    base_url: str = "https://api.binance.com"
    # Official fallback Binance public REST mirrors for transient connection/5xx failover.
    fallback_base_urls: tuple[str, ...] = (
        "https://api1.binance.com",
        "https://api2.binance.com",
        "https://api3.binance.com",
        "https://data-api.binance.vision",
    )
    # Per-request HTTP timeout in seconds.
    request_timeout_sec: float = 10.0
    # Maximum retry attempts on 429/418/5xx/network failures.
    max_retries: int = 4
    # Initial exponential backoff delay in seconds.
    backoff_base_sec: float = 1.0
    # Maximum exponential backoff delay in seconds.
    backoff_max_sec: float = 60.0
    # Binance spot IP weight cap per minute.
    weight_limit_per_min: int = 6000
    # Soft pause threshold on X-MBX-USED-WEIGHT-1M (80% of 6000).
    weight_pause_threshold: int = 4800
    # Pause duration in seconds when weight_pause_threshold is exceeded.
    weight_pause_sec: float = 5.0
    # Maximum worker threads for concurrent symbol kline/depth fetches.
    max_workers: int = 6
    # Default scanner polling interval in seconds.
    scan_interval_sec: int = 30
    # Whether to run the secondary 5-10s bid depth persistence check on CONFIRMED candidates.
    enable_depth_persistence_check: bool = True
    # Sub-configurations for each pipeline layer.
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    traps: TrapConfig = field(default_factory=TrapConfig)
    confirm: ConfirmConfig = field(default_factory=ConfirmConfig)
    trade: TradeConfig = field(default_factory=TradeConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    candle_patterns: CandlePatternConfig = field(default_factory=CandlePatternConfig)
