"""Streamlit dashboard for Early Breakout Hunter (read-only Binance SPOT scanner).

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
import time
from typing import Any

import pandas as pd
import streamlit as st

from binance_client import BinanceClient
from config import (
    BacktestConfig,
    ConfirmConfig,
    FeatureConfig,
    ScanConfig,
    TrackerConfig,
    TradeConfig,
    TrapConfig,
    UniverseConfig,
)
from pipeline import ScanResult, run_scan
from tracker import SignalJournal, evaluate_outcomes
from watchlist import SetupState, WatchlistStateMachine

st.set_page_config(
    page_title="Early Breakout Hunter (Spot)",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_session_state() -> None:
    if "scan_config" not in st.session_state:
        st.session_state["scan_config"] = ScanConfig()
    if "cfg_reset_nonce" not in st.session_state:
        st.session_state["cfg_reset_nonce"] = 0
    if "prev_snapshot" not in st.session_state:
        st.session_state["prev_snapshot"] = None
    if "watchlist_dict" not in st.session_state:
        st.session_state["watchlist_dict"] = WatchlistStateMachine(st.session_state["scan_config"]).to_dict()
    if "last_scan_result" not in st.session_state:
        st.session_state["last_scan_result"] = None
    if "last_scan_mono" not in st.session_state:
        st.session_state["last_scan_mono"] = None
    if "last_scan_error" not in st.session_state:
        st.session_state["last_scan_error"] = None
    if "auto_refresh_enabled" not in st.session_state:
        st.session_state["auto_refresh_enabled"] = True
    if "journal_db_path" not in st.session_state:
        st.session_state["journal_db_path"] = st.session_state["scan_config"].tracker.journal_db_path


def _get_journal(cfg: ScanConfig) -> SignalJournal:
    db_path = st.session_state.get("journal_db_path", cfg.tracker.journal_db_path)
    journal: SignalJournal | None = st.session_state.get("_journal_conn")
    if journal is not None:
        try:
            with journal._lock:
                journal._conn.execute("SELECT 1")
        except Exception:
            journal = None
    if journal is None or journal.db_path != db_path:
        if journal is not None:
            try:
                journal.close()
            except Exception:
                pass
        journal = SignalJournal(db_path=db_path, cfg=cfg)
        st.session_state["_journal_conn"] = journal
    return journal


def _render_sidebar_settings(defaults: ScanConfig) -> ScanConfig:
    """Render sidebar widgets for every configurable threshold and return updated ScanConfig."""
    st.sidebar.header("Scanner Controls")
    scan_now = st.sidebar.button("Run Scan Now", type="primary", use_container_width=True)
    st.session_state["auto_refresh_enabled"] = st.sidebar.toggle(
        "Timed Auto-Refresh",
        value=bool(st.session_state.get("auto_refresh_enabled", False)),
        help="Automatically re-runs the scanner on the configured cadence without blocking.",
    )
    if st.sidebar.button("Reset All Defaults", use_container_width=True):
        st.session_state["scan_config"] = ScanConfig()
        st.session_state["cfg_reset_nonce"] = int(st.session_state.get("cfg_reset_nonce", 0)) + 1
        st.rerun()

    cur: ScanConfig = st.session_state["scan_config"]
    wk = f"w{int(st.session_state.get('cfg_reset_nonce', 0))}_"

    with st.sidebar.expander("Transport & Execution", expanded=False):
        scan_interval_sec = int(
            st.number_input("scan_interval_sec", min_value=5, max_value=600, value=int(cur.scan_interval_sec), step=5, key=f"{wk}scan_interval")
        )
        max_workers = int(
            st.slider("max_workers", min_value=1, max_value=12, value=int(cur.max_workers), key=f"{wk}max_workers")
        )
        request_timeout_sec = float(
            st.number_input("request_timeout_sec", min_value=2.0, max_value=30.0, value=float(cur.request_timeout_sec), step=1.0, key=f"{wk}req_timeout")
        )
        max_retries = int(
            st.number_input("max_retries", min_value=0, max_value=10, value=int(cur.max_retries), key=f"{wk}max_retries")
        )
        weight_pause_threshold = int(
            st.number_input("weight_pause_threshold", min_value=1000, max_value=5900, value=int(cur.weight_pause_threshold), step=200, key=f"{wk}weight_thresh")
        )
        enable_depth_persistence = st.checkbox(
            "enable_depth_persistence_check",
            value=bool(cur.enable_depth_persistence_check),
            key=f"{wk}enable_dp",
        )

    u = cur.universe
    with st.sidebar.expander("Layer 2 & 3: Universe & Cheap Screen", expanded=False):
        quote_asset = st.text_input("quote_asset", value=u.quote_asset, key=f"{wk}quote_asset").strip().upper() or "USDT"
        min_listing_age_days = int(st.number_input("min_listing_age_days", min_value=1, max_value=180, value=int(u.min_listing_age_days), key=f"{wk}min_age"))
        min_quote_volume_24h = float(
            st.number_input("min_quote_volume_24h ($)", min_value=100_000.0, max_value=100_000_000.0, value=float(u.min_quote_volume_24h), step=500_000.0, key=f"{wk}min_qv")
        )
        u_max_spread_pct = float(
            st.number_input("universe.max_spread_pct (%)", min_value=0.01, max_value=2.0, value=float(u.max_spread_pct), step=0.01, format="%.2f", key=f"{wk}u_spread")
        )
        min_trade_count_24h = int(
            st.number_input("min_trade_count_24h", min_value=50, max_value=100_000, value=int(u.min_trade_count_24h), step=100, key=f"{wk}min_trades")
        )
        cheap_screen_top_n = int(
            st.slider("cheap_screen_top_n", min_value=5, max_value=150, value=int(u.cheap_screen_top_n), step=5, key=f"{wk}top_n")
        )
        cheap_screen_min_dt = float(
            st.number_input("cheap_screen_min_dt_seconds", min_value=1.0, max_value=300.0, value=float(u.cheap_screen_min_dt_seconds), key=f"{wk}min_dt")
        )
        cheap_screen_max_dt = float(
            st.number_input("cheap_screen_max_dt_seconds", min_value=60.0, max_value=7200.0, value=float(u.cheap_screen_max_dt_seconds), step=60.0, key=f"{wk}max_dt")
        )
        cheap_screen_min_pct = float(
            st.number_input("cheap_screen_min_price_change_pct", min_value=-50.0, max_value=10.0, value=float(u.cheap_screen_min_price_change_pct), step=0.5, key=f"{wk}cs_min_pct")
        )
        cheap_screen_ideal_pct = float(
            st.number_input("cheap_screen_ideal_price_change_pct", min_value=1.0, max_value=30.0, value=float(u.cheap_screen_ideal_price_change_pct), step=0.5, key=f"{wk}cs_ideal_pct")
        )
        cheap_screen_max_pct = float(
            st.number_input("cheap_screen_max_price_change_pct", min_value=5.0, max_value=100.0, value=float(u.cheap_screen_max_price_change_pct), step=1.0, key=f"{wk}cs_max_pct")
        )
        vol_accel_cap = float(
            st.number_input("vol_accel_cap", min_value=2.0, max_value=100.0, value=float(u.vol_accel_cap), step=1.0, key=f"{wk}vol_cap")
        )
        rank_w_vol = float(st.slider("rank_weight_vol_accel", 0.0, 1.0, float(u.rank_weight_vol_accel), 0.05, key=f"{wk}rw_vol"))
        rank_w_px = float(st.slider("rank_weight_price_change", 0.0, 1.0, float(u.rank_weight_price_change), 0.05, key=f"{wk}rw_px"))
        rank_w_tr = float(st.slider("rank_weight_trade_count", 0.0, 1.0, float(u.rank_weight_trade_count), 0.05, key=f"{wk}rw_tr"))

    f = cur.features
    with st.sidebar.expander("Layer 4: Features & Early Score", expanded=False):
        kline_limit_1m = int(st.number_input("kline_limit_1m", 60, 500, int(f.kline_limit_1m), 20, key=f"{wk}kl_1m"))
        kline_limit_5m = int(st.number_input("kline_limit_5m", 80, 500, int(f.kline_limit_5m), 20, key=f"{wk}kl_5m"))
        kline_limit_15m = int(st.number_input("kline_limit_15m", 60, 500, int(f.kline_limit_15m), 20, key=f"{wk}kl_15m"))
        ema_fast = int(st.number_input("ema_fast", 3, 30, int(f.ema_fast), key=f"{wk}ema_fast"))
        ema_mid = int(st.number_input("ema_mid", 10, 60, int(f.ema_mid), key=f"{wk}ema_mid"))
        ema_slow = int(st.number_input("ema_slow", 20, 150, int(f.ema_slow), key=f"{wk}ema_slow"))
        rsi_period = int(st.number_input("rsi_period", 5, 30, int(f.rsi_period), key=f"{wk}rsi_p"))
        atr_period = int(st.number_input("atr_period", 5, 30, int(f.atr_period), key=f"{wk}atr_p"))
        bb_period = int(st.number_input("bb_period", 10, 50, int(f.bb_period), key=f"{wk}bb_p"))
        bb_std = float(st.number_input("bb_std", 1.0, 3.5, float(f.bb_std), 0.1, key=f"{wk}bb_std"))
        bb_percentile_window = int(st.number_input("bb_percentile_window", 30, 200, int(f.bb_percentile_window), 10, key=f"{wk}bb_pctw"))
        breakout_lookback = int(st.number_input("breakout_lookback", 5, 60, int(f.breakout_lookback), key=f"{wk}brk_lb"))
        breakout_min_close_pos = float(st.slider("breakout_min_close_pos", 0.50, 0.95, float(f.breakout_min_close_pos), 0.05, key=f"{wk}brk_cp"))
        vol_z_lookback = int(st.number_input("vol_z_lookback", 20, 120, int(f.vol_z_lookback), 5, key=f"{wk}vz_lb"))
        vol_expanded_z_threshold = float(st.number_input("vol_expanded_z_threshold", 0.5, 5.0, float(f.vol_expanded_z_threshold), 0.2, key=f"{wk}vexp_z"))
        swing_fractal_lookback = int(st.number_input("swing_fractal_lookback", 2, 6, int(f.swing_fractal_lookback), key=f"{wk}sw_lb"))
        w_vol_imp = float(st.slider("score_weight_volume_impulse", 0.0, 0.6, float(f.score_weight_volume_impulse), 0.02, key=f"{wk}w_vol"))
        w_brk_q = float(st.slider("score_weight_breakout_quality", 0.0, 0.6, float(f.score_weight_breakout_quality), 0.02, key=f"{wk}w_brk"))
        w_bb_sq = float(st.slider("score_weight_bb_squeeze", 0.0, 0.6, float(f.score_weight_bb_squeeze), 0.02, key=f"{wk}w_bb"))
        w_flow = float(st.slider("score_weight_order_flow", 0.0, 0.6, float(f.score_weight_order_flow), 0.02, key=f"{wk}w_flow"))
        w_rs = float(st.slider("score_weight_rel_strength", 0.0, 0.6, float(f.score_weight_rel_strength), 0.02, key=f"{wk}w_rs"))
        w_tv = float(st.slider("score_weight_trend_vwap", 0.0, 0.6, float(f.score_weight_trend_vwap), 0.02, key=f"{wk}w_tv"))

    tr = cur.traps
    with st.sidebar.expander("Layer 1 & 5: Trap Filters", expanded=False):
        btc_max_drop_15m_pct = float(st.number_input("btc_max_drop_15m_pct (%)", -10.0, -0.1, float(tr.btc_max_drop_15m_pct), 0.1, key=f"{wk}btc_15m"))
        btc_max_drop_1h_pct = float(st.number_input("btc_max_drop_1h_pct (%)", -15.0, -0.2, float(tr.btc_max_drop_1h_pct), 0.1, key=f"{wk}btc_1h"))
        btc_max_atr_spike_ratio = float(st.number_input("btc_max_atr_spike_ratio", 1.2, 6.0, float(tr.btc_max_atr_spike_ratio), 0.1, key=f"{wk}btc_atr"))
        max_single_candle_share = float(st.slider("max_single_candle_move_share", 0.40, 0.95, float(tr.max_single_candle_move_share), 0.05, key=f"{wk}sc_share"))
        max_single_candle_atr = float(st.number_input("max_single_candle_atr_multiple", 1.5, 8.0, float(tr.max_single_candle_atr_multiple), 0.25, key=f"{wk}sc_atr"))
        max_upper_wick_ratio = float(st.slider("max_upper_wick_ratio", 0.20, 0.85, float(tr.max_upper_wick_ratio), 0.05, key=f"{wk}wick_r"))
        churn_min_vol_z = float(st.number_input("churn_min_vol_zscore", 0.5, 5.0, float(tr.churn_min_vol_zscore), 0.1, key=f"{wk}ch_vz"))
        churn_max_body = float(st.slider("churn_max_body_ratio", 0.05, 0.60, float(tr.churn_max_body_ratio), 0.02, key=f"{wk}ch_body"))
        churn_max_move_atr = float(st.number_input("churn_max_move_atr", 0.1, 1.5, float(tr.churn_max_move_atr), 0.05, key=f"{wk}ch_mv"))
        max_rsi_1m = float(st.slider("max_rsi_1m", 65.0, 95.0, float(tr.max_rsi_1m), 1.0, key=f"{wk}rsi1"))
        max_rsi_5m = float(st.slider("max_rsi_5m", 65.0, 95.0, float(tr.max_rsi_5m), 1.0, key=f"{wk}rsi5"))
        max_rsi_15m = float(st.slider("max_rsi_15m", 60.0, 90.0, float(tr.max_rsi_15m), 1.0, key=f"{wk}rsi15"))
        max_rsi_overextended = float(st.slider("max_rsi_overextended", 65.0, 95.0, float(tr.max_rsi_overextended), 1.0, key=f"{wk}rsio"))
        max_vwap_distance_atr = float(st.number_input("max_vwap_distance_atr", 1.5, 8.0, float(tr.max_vwap_distance_atr), 0.25, key=f"{wk}vwap_d"))
        max_ema21_ext_atr = float(st.number_input("max_extension_above_ema21_atr", 1.5, 8.0, float(tr.max_extension_above_ema21_atr), 0.25, key=f"{wk}ema_d"))
        max_24h_pump_pct = float(st.number_input("max_24h_pump_pct (%)", 5.0, 100.0, float(tr.max_24h_pump_pct), 1.0, key=f"{wk}pump24"))
        min_rvol_5m = float(st.number_input("min_rvol_5m", 0.5, 5.0, float(tr.min_rvol_5m), 0.1, key=f"{wk}min_rvol"))
        min_taker_buy_ratio = float(st.slider("min_taker_buy_ratio", 0.45, 0.70, float(tr.min_taker_buy_ratio), 0.01, key=f"{wk}min_tb"))
        min_taker_buy_last_5m = float(st.slider("min_taker_buy_last_5m", 0.40, 0.70, float(tr.min_taker_buy_last_5m), 0.01, key=f"{wk}min_tbl"))
        wash_max_avg_size = float(st.number_input("wash_max_avg_trade_size_ratio", 1.5, 15.0, float(tr.wash_max_avg_trade_size_ratio), 0.5, key=f"{wk}w_sz"))
        wash_max_vol_trades = float(st.number_input("wash_max_vol_to_trades_ratio", 1.5, 15.0, float(tr.wash_max_vol_to_trades_ratio), 0.5, key=f"{wk}w_vt"))
        wash_min_trades = int(st.number_input("wash_min_trades_on_spike", 5, 200, int(tr.wash_min_trades_on_spike), 5, key=f"{wk}w_mt"))
        min_res_clearance_atr = float(st.number_input("min_resistance_clearance_atr", 0.5, 5.0, float(tr.min_resistance_clearance_atr), 0.25, key=f"{wk}res_clr"))
        min_top_depth_usdt = float(st.number_input("min_top_depth_usdt ($)", 1_000.0, 250_000.0, float(tr.min_top_depth_usdt), 2_500.0, key=f"{wk}min_dep"))
        min_ob_imbalance = float(st.slider("min_orderbook_imbalance", -0.90, 0.50, float(tr.min_orderbook_imbalance), 0.05, key=f"{wk}ob_imb"))

    cf = cur.confirm
    with st.sidebar.expander("Layer 6: Confirmation State Machine", expanded=False):
        confirm_scans = int(st.number_input("confirm_scans", 1, 10, int(cf.confirm_scans), key=f"{wk}cf_scans"))
        min_detect_score = float(st.slider("min_detect_score", 20.0, 90.0, float(cf.min_detect_score), 1.0, key=f"{wk}cf_det"))
        confirm_window_candles = int(st.number_input("confirm_window_candles", 1, 12, int(cf.confirm_window_candles), key=f"{wk}cf_win"))
        max_chase_pct_trigger = float(st.number_input("max_chase_pct_from_trigger (%)", 0.3, 6.0, float(cf.max_chase_pct_from_trigger), 0.1, key=f"{wk}cf_chase"))
        min_hold_closes = int(st.number_input("min_hold_closes", 1, 8, int(cf.min_hold_closes), key=f"{wk}cf_hold"))
        min_confirm_rvol = float(st.number_input("min_confirm_rvol", 0.5, 5.0, float(cf.min_confirm_rvol), 0.1, key=f"{wk}cf_rvol"))
        invalidation_min_rvol = float(st.number_input("invalidation_min_rvol", 0.1, 1.5, float(cf.invalidation_min_rvol), 0.05, key=f"{wk}cf_irvol"))
        min_confirm_score = float(st.slider("min_confirm_score", 30.0, 95.0, float(cf.min_confirm_score), 1.0, key=f"{wk}cf_score"))
        state_ttl_seconds = int(st.number_input("state_ttl_seconds", 120, 3600, int(cf.state_ttl_seconds), 60, key=f"{wk}cf_ttl"))

    td = cur.trade
    with st.sidebar.expander("Layer 7: Trade Plan & Risk", expanded=False):
        account_equity = float(st.number_input("account_equity_usdt ($)", 100.0, 10_000_000.0, float(td.account_equity_usdt), 500.0, key=f"{wk}td_eq"))
        risk_per_trade_pct = float(st.number_input("risk_per_trade_pct (%)", 0.1, 5.0, float(td.risk_per_trade_pct), 0.05, key=f"{wk}td_risk"))
        max_position_pct = float(st.number_input("max_position_pct (%)", 1.0, 100.0, float(td.max_position_pct), 1.0, key=f"{wk}td_maxp"))
        stop_atr_multiple = float(st.number_input("stop_atr_multiple", 0.5, 4.0, float(td.stop_atr_multiple), 0.1, key=f"{wk}td_satr"))
        min_stop_pct = float(st.number_input("min_stop_pct (%)", 0.2, 3.0, float(td.min_stop_pct), 0.1, key=f"{wk}td_mins"))
        max_stop_pct = float(st.number_input("max_stop_pct (%)", 1.0, 10.0, float(td.max_stop_pct), 0.25, key=f"{wk}td_maxs"))
        tp1_rr = float(st.number_input("tp1_rr", 0.8, 4.0, float(td.tp1_rr), 0.1, key=f"{wk}td_tp1"))
        tp2_rr = float(st.number_input("tp2_rr", 1.2, 8.0, float(td.tp2_rr), 0.1, key=f"{wk}td_tp2"))
        min_rr = float(st.number_input("min_reward_risk_ratio", 1.0, 5.0, float(td.min_reward_risk_ratio), 0.1, key=f"{wk}td_rr"))
        min_net_rr = float(st.number_input("min_net_reward_risk_ratio", 0.5, 4.0, float(td.min_net_reward_risk_ratio), 0.05, key=f"{wk}td_net_rr"))
        max_est_slippage = float(st.number_input("max_estimated_slippage_pct (%)", 0.05, 1.5, float(td.max_estimated_slippage_pct), 0.05, key=f"{wk}td_slip"))
        exit_slippage_pct = float(st.number_input("exit_slippage_pct (%)", 0.0, 1.0, float(td.exit_slippage_pct), 0.01, key=f"{wk}td_eslip"))
        fee_pct_per_side = float(st.number_input("fee_pct_per_side (%)", 0.0, 0.5, float(td.fee_pct_per_side), 0.01, key=f"{wk}td_fee"))
        include_costs_in_sizing = st.checkbox("include_costs_in_sizing", value=bool(td.include_costs_in_sizing), key=f"{wk}td_costsz")
        trailing_atr_multiple = float(st.number_input("trailing_atr_multiple", 0.5, 4.0, float(td.trailing_atr_multiple), 0.1, key=f"{wk}td_tatr"))
        trailing_ema_period = int(st.number_input("trailing_ema_period", 5, 60, int(td.trailing_ema_period), 1, key=f"{wk}td_tema"))
        time_stop_min_progress_r = float(st.number_input("time_stop_min_progress_r", 0.0, 2.0, float(td.time_stop_min_progress_r), 0.1, key=f"{wk}td_tsr"))
        time_stop_candles = int(st.number_input("time_stop_candles_5m", 3, 48, int(td.time_stop_candles_5m), key=f"{wk}td_ts"))
        depth_wait_sec = float(st.slider("depth_persistence_wait_sec", 5.0, 10.0, float(td.depth_persistence_wait_sec), 0.5, key=f"{wk}td_dpw"))

    updated_cfg = ScanConfig(
        base_url=cur.base_url,
        fallback_base_urls=cur.fallback_base_urls,
        request_timeout_sec=request_timeout_sec,
        max_retries=max_retries,
        backoff_base_sec=cur.backoff_base_sec,
        backoff_max_sec=cur.backoff_max_sec,
        weight_limit_per_min=cur.weight_limit_per_min,
        weight_pause_threshold=weight_pause_threshold,
        weight_pause_sec=cur.weight_pause_sec,
        max_workers=max_workers,
        scan_interval_sec=scan_interval_sec,
        enable_depth_persistence_check=enable_depth_persistence,
        universe=UniverseConfig(
            quote_asset=quote_asset,
            excluded_bases=u.excluded_bases,
            leveraged_suffixes=u.leveraged_suffixes,
            known_non_leveraged_bases=u.known_non_leveraged_bases,
            min_listing_age_days=min_listing_age_days,
            min_ticker_window_hours=u.min_ticker_window_hours,
            min_quote_volume_24h=min_quote_volume_24h,
            max_spread_pct=u_max_spread_pct,
            min_trade_count_24h=min_trade_count_24h,
            cheap_screen_top_n=cheap_screen_top_n,
            cheap_screen_min_dt_seconds=cheap_screen_min_dt,
            cheap_screen_max_dt_seconds=cheap_screen_max_dt,
            cheap_screen_min_price_change_pct=cheap_screen_min_pct,
            cheap_screen_ideal_price_change_pct=cheap_screen_ideal_pct,
            cheap_screen_max_price_change_pct=cheap_screen_max_pct,
            vol_accel_cap=vol_accel_cap,
            rank_weight_vol_accel=rank_w_vol,
            rank_weight_price_change=rank_w_px,
            rank_weight_trade_count=rank_w_tr,
            cheap_screen_neg_price_vol_damping=u.cheap_screen_neg_price_vol_damping,
            cheap_screen_neg_delta_vol_damping=u.cheap_screen_neg_delta_vol_damping,
            cheap_screen_delta_price_weight=u.cheap_screen_delta_price_weight,
        ),
        features=FeatureConfig(
            btc_symbol=f.btc_symbol,
            btc_interval=f.btc_interval,
            btc_kline_limit=f.btc_kline_limit,
            timeframes=f.timeframes,
            kline_limit_1m=kline_limit_1m,
            kline_limit_5m=kline_limit_5m,
            kline_limit_15m=kline_limit_15m,
            min_bars_1m=f.min_bars_1m,
            min_bars_5m=f.min_bars_5m,
            min_bars_15m=f.min_bars_15m,
            require_1m_history=f.require_1m_history,
            ema_fast=ema_fast,
            ema_mid=ema_mid,
            ema_slow=ema_slow,
            trend_flat_band_pct=f.trend_flat_band_pct,
            rsi_period=rsi_period,
            atr_period=atr_period,
            bb_period=bb_period,
            bb_std=bb_std,
            bb_percentile_window=bb_percentile_window,
            bb_expansion_lookback=f.bb_expansion_lookback,
            vol_ma_period=f.vol_ma_period,
            vol_z_lookback=vol_z_lookback,
            vol_expanded_z_threshold=vol_expanded_z_threshold,
            vol_expanded_window=f.vol_expanded_window,
            move_atr_short_window=f.move_atr_short_window,
            move_atr_long_window=f.move_atr_long_window,
            breakout_lookback=breakout_lookback,
            breakout_min_close_pos=breakout_min_close_pos,
            compression_lookback=f.compression_lookback,
            taker_buy_ma_period=f.taker_buy_ma_period,
            taker_buy_mean_window=f.taker_buy_mean_window,
            taker_buy_slope_window=f.taker_buy_slope_window,
            rel_strength_1h_bars_5m=f.rel_strength_1h_bars_5m,
            btc_1h_bars_15m=f.btc_1h_bars_15m,
            vwap_min_session_bars=f.vwap_min_session_bars,
            vwap_rolling_window=f.vwap_rolling_window,
            swing_fractal_lookback=swing_fractal_lookback,
            wash_baseline_window=f.wash_baseline_window,
            mad_scale_factor=f.mad_scale_factor,
            score_weight_volume_impulse=w_vol_imp,
            score_weight_breakout_quality=w_brk_q,
            score_weight_bb_squeeze=w_bb_sq,
            score_weight_order_flow=w_flow,
            score_weight_rel_strength=w_rs,
            score_weight_trend_vwap=w_tv,
            score_vol_z_target=f.score_vol_z_target,
            score_move_atr_ideal=f.score_move_atr_ideal,
            score_move_atr_max=f.score_move_atr_max,
            score_bb_low_pct_anchor=f.score_bb_low_pct_anchor,
            score_taker_buy_anchor=f.score_taker_buy_anchor,
            score_rel_strength_target_pct=f.score_rel_strength_target_pct,
            score_vwap_atr_ideal=f.score_vwap_atr_ideal,
            score_vwap_atr_max=f.score_vwap_atr_max,
        ),
        traps=TrapConfig(
            btc_max_drop_15m_pct=btc_max_drop_15m_pct,
            btc_max_drop_1h_pct=btc_max_drop_1h_pct,
            btc_max_atr_spike_ratio=btc_max_atr_spike_ratio,
            max_single_candle_move_share=max_single_candle_share,
            min_move_atr_for_spike_check=tr.min_move_atr_for_spike_check,
            max_upper_wick_ratio=max_upper_wick_ratio,
            churn_min_vol_zscore=churn_min_vol_z,
            churn_max_body_ratio=churn_max_body,
            churn_max_move_atr=churn_max_move_atr,
            churn_wide_bar_min_atr=tr.churn_wide_bar_min_atr,
            max_rsi_1m=max_rsi_1m,
            max_rsi_5m=max_rsi_5m,
            max_rsi_15m=max_rsi_15m,
            max_rsi_overextended=max_rsi_overextended,
            rsi_pullback_threshold=tr.rsi_pullback_threshold,
            rsi_pullback_lookback=tr.rsi_pullback_lookback,
            rsi_pullback_min_drop=tr.rsi_pullback_min_drop,
            max_vwap_distance_atr=max_vwap_distance_atr,
            max_extension_above_ema21_atr=max_ema21_ext_atr,
            max_single_candle_atr_multiple=max_single_candle_atr,
            max_24h_pump_pct=max_24h_pump_pct,
            min_rvol_5m=min_rvol_5m,
            min_taker_buy_ratio=min_taker_buy_ratio,
            min_taker_buy_last_5m=min_taker_buy_last_5m,
            wash_max_avg_trade_size_ratio=wash_max_avg_size,
            wash_max_vol_to_trades_ratio=wash_max_vol_trades,
            wash_min_trades_on_spike=wash_min_trades,
            rolling_over_min_peak_atr=tr.rolling_over_min_peak_atr,
            rolling_over_min_lower_highs=tr.rolling_over_min_lower_highs,
            min_resistance_clearance_atr=min_res_clearance_atr,
            max_spread_pct=u_max_spread_pct,
            depth_limit=tr.depth_limit,
            min_top_depth_usdt=min_top_depth_usdt,
            min_orderbook_imbalance=min_ob_imbalance,
            max_consecutive_green_candles=tr.max_consecutive_green_candles,
            min_close_position_in_bar=tr.min_close_position_in_bar,
            soft_rsi_warm_5m=tr.soft_rsi_warm_5m,
            soft_penalty_rsi_warm=tr.soft_penalty_rsi_warm,
            soft_penalty_15m_downtrend=tr.soft_penalty_15m_downtrend,
            soft_penalty_15m_range=tr.soft_penalty_15m_range,
            soft_near_resistance_atr=tr.soft_near_resistance_atr,
            soft_penalty_near_resistance=tr.soft_penalty_near_resistance,
            soft_late_24h_pct=tr.soft_late_24h_pct,
            soft_penalty_late_24h=tr.soft_penalty_late_24h,
            soft_penalty_neg_taker_slope=tr.soft_penalty_neg_taker_slope,
            soft_spread_warn_pct=tr.soft_spread_warn_pct,
            soft_penalty_spread_warn=tr.soft_penalty_spread_warn,
        ),
        confirm=ConfirmConfig(
            confirm_scans=confirm_scans,
            min_detect_score=min_detect_score,
            confirm_window_candles=confirm_window_candles,
            max_chase_pct_from_trigger=max_chase_pct_trigger,
            invalidation_below_level_pct=cf.invalidation_below_level_pct,
            invalidation_buffer_atr=cf.invalidation_buffer_atr,
            retest_band_pct=cf.retest_band_pct,
            min_hold_closes=min_hold_closes,
            min_confirm_rvol=min_confirm_rvol,
            min_confirm_vol_z=cf.min_confirm_vol_z,
            invalidation_min_rvol=invalidation_min_rvol,
            min_confirm_score=min_confirm_score,
            state_ttl_seconds=state_ttl_seconds,
        ),
        trade=TradeConfig(
            account_equity_usdt=account_equity,
            risk_per_trade_pct=risk_per_trade_pct,
            max_position_pct=max_position_pct,
            stop_structure_lookback=td.stop_structure_lookback,
            stop_atr_multiple=stop_atr_multiple,
            stop_base_atr_buffer=td.stop_base_atr_buffer,
            min_stop_pct=min_stop_pct,
            max_stop_pct=max(max_stop_pct, min_stop_pct + 0.25),
            entry_retest_discount_pct=td.entry_retest_discount_pct,
            entry_zone_atr_below=td.entry_zone_atr_below,
            entry_max_above_breakout_pct=td.entry_max_above_breakout_pct,
            max_entry_chase_pct=td.max_entry_chase_pct,
            entry_slippage_buffer_pct=td.entry_slippage_buffer_pct,
            max_estimated_slippage_pct=max_est_slippage,
            tp1_rr=tp1_rr,
            tp1_close_pct=td.tp1_close_pct,
            tp2_rr=max(tp2_rr, tp1_rr + 0.2),
            tp3_rr=td.tp3_rr,
            min_reward_risk_ratio=min_rr,
            min_net_reward_risk_ratio=min_net_rr,
            fee_pct_per_side=fee_pct_per_side,
            exit_slippage_pct=exit_slippage_pct,
            include_costs_in_sizing=include_costs_in_sizing,
            trailing_atr_multiple=trailing_atr_multiple,
            trailing_ema_period=trailing_ema_period,
            time_stop_min_progress_r=time_stop_min_progress_r,
            time_stop_candles_5m=time_stop_candles,
            plan_expiry_seconds=td.plan_expiry_seconds,
            grade_a_min_score=td.grade_a_min_score,
            grade_a_min_rr=td.grade_a_min_rr,
            grade_b_min_score=td.grade_b_min_score,
            depth_persistence_wait_sec=depth_wait_sec,
            depth_persistence_min_wait_sec=td.depth_persistence_min_wait_sec,
            depth_persistence_max_wait_sec=td.depth_persistence_max_wait_sec,
            wall_min_notional_usdt=td.wall_min_notional_usdt,
            wall_median_multiple=td.wall_median_multiple,
            wall_price_match_pct=td.wall_price_match_pct,
            wall_vanish_remaining_ratio=td.wall_vanish_remaining_ratio,
            depth_spoof_penalty_points=td.depth_spoof_penalty_points,
        ),
        tracker=cur.tracker,
        backtest=cur.backtest,
        candle_patterns=cur.candle_patterns,
    )
    st.session_state["scan_config"] = updated_cfg

    if scan_now:
        _execute_scan()

    return updated_cfg


def _execute_scan() -> None:
    cfg: ScanConfig = st.session_state["scan_config"]
    prev_snap = st.session_state.get("prev_snapshot")
    wl = WatchlistStateMachine.from_dict(st.session_state.get("watchlist_dict"), cfg)
    journal = _get_journal(cfg)

    try:
        with st.spinner("Running 7-layer Binance SPOT scan..."):
            result = run_scan(
                cfg,
                prev_snapshot=prev_snap,
                watchlist=wl,
                journal=journal,
            )
        st.session_state["prev_snapshot"] = result.new_snapshot
        st.session_state["watchlist_dict"] = result.watchlist.to_dict()
        st.session_state["last_scan_result"] = result
        st.session_state["last_scan_mono"] = time.monotonic()
        st.session_state["last_scan_error"] = None
    except Exception as exc:
        st.session_state["last_scan_error"] = str(exc)


def _render_status_bar(result: ScanResult | None, cfg: ScanConfig) -> None:
    c1, c2, c3, c4 = st.columns(4)
    if result is None:
        c1.metric("Data Health", "IDLE")
        c2.metric("API Weight (1m)", f"0 / {cfg.weight_limit_per_min}")
        c3.metric("Last Scan (UTC)", "Not run yet")
        c4.metric("Scan Duration", "0.00 s")
        return

    weight_info = result.weight_status or {}
    used_w = int(weight_info.get("used_weight_1m", 0) or 0)
    lim_w = int(weight_info.get("weight_limit_per_min", cfg.weight_limit_per_min) or cfg.weight_limit_per_min)
    c1.metric("Data Health", result.data_health)
    c2.metric("API Weight (1m)", f"{used_w} / {lim_w}")
    c3.metric("Last Scan (UTC)", result.scan_time_utc.strftime("%Y-%m-%d %H:%M:%S UTC"))
    c4.metric("Scan Duration", f"{result.duration_sec:.2f} s")


def _format_expiry_countdown(expiry_utc: datetime) -> str:
    now = datetime.now(timezone.utc)
    rem_sec = int((expiry_utc - now).total_seconds())
    if rem_sec <= 0:
        return "EXPIRED"
    mins, secs = divmod(rem_sec, 60)
    return f"{mins:02d}:{secs:02d}"


def _render_live_signals_tab(result: ScanResult | None) -> None:
    if result is None:
        st.info("Click **Run Scan Now** in the sidebar to scan Binance SPOT markets.")
        return

    if not result.buy_signals:
        st.info(
            "No BUY signals passed all 7 pipeline layers on this scan. "
            "Empty results are expected when setups fail trap, confirmation, or R:R gates."
        )
        return

    for plan in result.buy_signals:
        feats = result.evaluated_features.get(plan.symbol, {})
        early_score = float(feats.get("early_score", 0.0) or 0.0)
        countdown = _format_expiry_countdown(plan.expiry_utc)

        with st.container(border=True):
            h1, h2, h3, h4 = st.columns([2, 1, 1, 1])
            h1.subheader(f"{plan.symbol} — {plan.action}")
            h2.metric("Grade", plan.grade)
            h3.metric("Early Score", f"{early_score:.1f} / 100")
            h4.metric("Expiry", countdown)

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Entry Zone", f"{plan.entry_low:.6g} – {plan.entry_high:.6g}")
            m2.metric("Stop Loss", f"{plan.stop_price:.6g}", f"-{plan.stop_pct:.2f}%", delta_color="inverse")
            m3.metric(f"TP1 ({plan.tp1_close_pct:.0f}%)", f"{plan.tp1_price:.6g}")
            m4.metric("TP2 Target", f"{plan.tp2_price:.6g}")
            m5.metric("R:R (Net / Res)", f"{plan.net_rr:.2f}R / {plan.rr_to_resistance:.2f}R")

            p1, p2, p3 = st.columns(3)
            p1.write(f"**Position Size:** `{plan.position_qty:.4f}` units (`${plan.position_notional_usdt:,.2f}`)")
            p2.write(f"**Risk Budget:** `${plan.risk_amount_usdt:,.2f}` | **Est. Slippage:** `{plan.estimated_slippage_pct:.3f}%`")
            p3.write(f"**Time Stop:** `{plan.time_stop_minutes} min`")

            st.caption(f"**Invalidation:** {plan.invalidation_text}")
            st.caption(f"**Trailing Rule:** {plan.trailing_rule}")

            col_for, col_against = st.columns(2)
            with col_for:
                st.markdown("**Why (Reasons FOR)**")
                for item in plan.reasons_for:
                    st.markdown(f"- {item}")
            with col_against:
                st.markdown("**What Could Go Wrong (Risks AGAINST)**")
                for item in plan.risks_against:
                    st.markdown(f"- {item}")


def _render_watchlist_tab(cfg: ScanConfig) -> None:
    wl = WatchlistStateMachine.from_dict(st.session_state.get("watchlist_dict"), cfg)
    col_a, col_b = st.columns([3, 1])
    with col_a:
        selected_states = st.multiselect(
            "Filter by State",
            options=[s.value for s in SetupState],
            default=[SetupState.DETECTED.value, SetupState.CONFIRMING.value, SetupState.CONFIRMED.value],
        )
    with col_b:
        if st.button("Prune Terminal States"):
            wl.prune_terminal()
            st.session_state["watchlist_dict"] = wl.to_dict()
            st.rerun()

    rows: list[dict[str, Any]] = []
    for entry in wl.entries.values():
        if selected_states and entry.state.value not in selected_states:
            continue
        rows.append(
            {
                "Symbol": entry.symbol,
                "State": entry.state.value,
                "Clean Scans": entry.consecutive_clean_scans,
                "Hold Closes": entry.hold_closes,
                "Retest Held": entry.retest_held,
                "Score": round(entry.latest_score, 1),
                "Breakout Level": entry.breakout_level,
                "Last Price": entry.last_price,
                "Last Seen (UTC)": entry.last_seen_at.strftime("%H:%M:%S"),
                "Reason": entry.transition_reason,
            }
        )

    if not rows:
        st.info("No symbols currently match the selected Watchlist states.")
        return

    df_wl = pd.DataFrame(rows).sort_values(["State", "Score"], ascending=[True, False])
    st.dataframe(df_wl, use_container_width=True, hide_index=True)


def _render_rejected_tab(result: ScanResult | None) -> None:
    if result is None:
        st.info("Run a scan to inspect Layer 1, Layer 5, Layer 6, and Layer 7 rejections.")
        return

    if result.symbol_errors:
        with st.expander(f"Symbol Fetch Errors ({len(result.symbol_errors)})", expanded=False):
            err_df = pd.DataFrame(
                [{"Symbol": sym, "Error": msg} for sym, msg in result.symbol_errors.items()]
            )
            st.dataframe(err_df, use_container_width=True, hide_index=True)

    if not result.rejected:
        st.info("No rejected candidates recorded on this scan.")
        return

    rows = [
        {
            "Symbol": item["symbol"],
            "Stage": item["stage"],
            "Early Score": round(float(item.get("early_score", 0.0)), 1),
            "Price": item.get("price", 0.0),
            "24h %": round(float(item.get("price_change_24h_pct", 0.0)), 2),
            "Reasons": " | ".join(item.get("reasons", [])),
        }
        for item in result.rejected
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_market_context_tab(result: ScanResult | None) -> None:
    if result is None:
        st.info("Run a scan to view live BTC regime and top screened universe candidates.")
        return

    btc = result.btc_context
    blocked = bool(btc.get("btc_dump_blocked", True))
    btc_trend = str(btc.get("btc_trend", "UNKNOWN"))
    if blocked:
        st.error(f"REGIME: RISK-OFF — {btc.get('btc_gate_reason', 'BTC market gate active')}")
    elif btc_trend == "DOWNTREND":
        st.warning(
            "REGIME: NEUTRAL — BTC gate is open (no sharp dump), "
            "but BTC 15m trend is DOWNTREND; alt breakouts fail more often."
        )
    else:
        st.success(f"REGIME: RISK-ON — BTC 15m trend is {btc_trend}")

    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("BTC Close", f"${btc.get('btc_close', 0.0):,.2f}" if pd.notna(btc.get("btc_close")) else "N/A")
    b2.metric("BTC 15m Return", f"{btc.get('btc_ret_15m_pct', 0.0):.2f}%" if pd.notna(btc.get("btc_ret_15m_pct")) else "N/A")
    b3.metric("BTC 1h Return", f"{btc.get('btc_ret_1h_pct', 0.0):.2f}%" if pd.notna(btc.get("btc_ret_1h_pct")) else "N/A")
    b4.metric("BTC ATR Spike", f"{btc.get('btc_atr_spike_ratio', 0.0):.2f}x" if pd.notna(btc.get("btc_atr_spike_ratio")) else "N/A")
    b5.metric("Eligible Universe", f"{result.universe_count} pairs (Top {len(result.screened_symbols)})")

    if not result.new_snapshot.empty:
        st.subheader("Cheap Screen Top Ranked Candidates")
        cols = [
            c
            for c in (
                "screen_rank",
                "symbol",
                "last_price",
                "price_change_pct",
                "spread_pct",
                "quote_volume",
                "vol_accel",
                "count",
                "screen_score",
            )
            if c in result.new_snapshot.columns
        ]
        st.dataframe(result.new_snapshot.loc[:, cols].head(50), use_container_width=True, hide_index=True)


def _render_performance_tab(cfg: ScanConfig) -> None:
    journal = _get_journal(cfg)

    if st.button("Evaluate Open BUY Outcomes from Binance 5m History"):
        buy_signals_df = journal.get_signals(signal_type="BUY")
        if buy_signals_df.empty:
            st.info("No logged BUY signals in journal yet.")
        else:
            now_dt = datetime.now(timezone.utc)
            max_h_min = max(cfg.tracker.eval_horizons_minutes)
            existing_out = journal.get_outcomes(signal_type="BUY")
            done_ids: set[int] = set()
            if not existing_out.empty:
                done_mask = existing_out["status"].astype(str).isin(
                    (
                        "SL_FIRST",
                        "TP2_AFTER_TP1",
                        "TRAILING_STOP_AFTER_TP1",
                        "TIME_STOP",
                        "INVALIDATED_BREAKOUT",
                        "INVALIDATED_VWAP",
                        "UNFILLED_EXPIRED",
                    )
                )
                done_ids = set(int(x) for x in existing_out.loc[done_mask, "signal_id"].tolist())

            pending_df = buy_signals_df.loc[~buy_signals_df["id"].isin(done_ids)]
            target_df = pending_df if not pending_df.empty else buy_signals_df
            klines_map: dict[str, pd.DataFrame] = {}

            with BinanceClient(cfg) as client:
                for sym, grp in target_df.groupby("symbol"):
                    sym_str = str(sym).upper()
                    sig_times = pd.to_datetime(grp["timestamp"], utc=True, errors="coerce").dropna()
                    if sig_times.empty:
                        continue
                    earliest = sig_times.min().to_pydatetime() - timedelta(hours=6)
                    latest = min(now_dt, sig_times.max().to_pydatetime() + timedelta(minutes=max_h_min + 15))
                    try:
                        klines_map[sym_str] = client.get_historical_klines(
                            sym_str,
                            "5m",
                            start_time=earliest,
                            end_time=latest,
                            cache_dir=cfg.backtest.history_cache_dir,
                            use_cache=True,
                        )
                    except Exception:
                        try:
                            klines_map[sym_str] = client.get_klines(sym_str, "5m", cfg.features.kline_limit_5m)
                        except Exception:
                            pass

            evaluate_outcomes(journal, klines_map, cfg, signal_type="BUY")
            st.success(f"Evaluated BUY outcomes across {len(klines_map)} symbol(s).")

    stats = journal.get_stats(cfg.tracker, signal_type="BUY")
    k1, k2, k3, k4, k5, k6, k7 = st.columns(7)
    k1.metric("Executed BUY", int(stats["signal_count"]))
    k2.metric("Fill Rate", f"{stats['fill_rate'] * 100.0:.1f}%", f"{int(stats['unfilled_count'])} unfilled", delta_color="off")
    k3.metric("Win Rate", f"{stats['win_rate'] * 100.0:.1f}%")
    k4.metric("Avg R", f"{stats['avg_r']:.2f}R")
    k5.metric("Expectancy", f"{stats['expectancy']:.2f}R")
    pf_val = stats["profit_factor"]
    k6.metric("Profit Factor", "∞" if pf_val == float("inf") else f"{pf_val:.2f}")
    k7.metric("Max Drawdown", f"{stats['max_drawdown_r']:.2f}R")

    st.subheader("BUY Outcomes by Early Score Bucket")
    bucket_df = pd.DataFrame(stats["score_bucket_breakdown"])
    st.dataframe(bucket_df, use_container_width=True, hide_index=True)

    st.subheader("Logged Signal Journal")
    sig_df = journal.get_signals()
    if sig_df.empty:
        st.info("No CONFIRMED or BUY signals logged yet.")
    else:
        display_cols = [c for c in ("id", "timestamp", "symbol", "signal_type", "price", "early_score", "net_score", "grade") if c in sig_df.columns]
        st.dataframe(sig_df.loc[:, display_cols].iloc[::-1], use_container_width=True, hide_index=True)

    out_df = journal.get_outcomes(signal_type="BUY")
    if not out_df.empty:
        st.subheader("Evaluated BUY Outcomes")
        out_cols = [
            c
            for c in (
                "symbol",
                "signal_type",
                "timestamp",
                "filled",
                "status",
                "first_hit",
                "r_multiple",
                "same_bar_conflict",
                "mfe_15m_r",
                "mae_15m_r",
                "mfe_60m_r",
                "mae_60m_r",
                "mfe_4h_r",
                "mae_4h_r",
            )
            if c in out_df.columns
        ]
        st.dataframe(out_df.loc[:, out_cols].iloc[::-1], use_container_width=True, hide_index=True)


def _render_settings_tab(cfg: ScanConfig) -> None:
    st.markdown("All thresholds are live-configured in the **sidebar** and stored in `st.session_state`.")
    payload = {
        "universe": {**asdict(cfg.universe), "excluded_bases": sorted(cfg.universe.excluded_bases), "known_non_leveraged_bases": sorted(cfg.universe.known_non_leveraged_bases)},
        "features": asdict(cfg.features),
        "traps": asdict(cfg.traps),
        "confirm": asdict(cfg.confirm),
        "trade": asdict(cfg.trade),
        "tracker": asdict(cfg.tracker),
        "backtest": asdict(cfg.backtest),
    }
    st.json(payload)
    st.download_button(
        "Download Active Config JSON",
        data=json.dumps(payload, indent=2, default=str),
        file_name="early_breakout_hunter_config.json",
        mime="application/json",
    )


def main() -> None:
    _init_session_state()

    st.warning("PAPER TRADING ONLY, not financial advice. Read-only Binance SPOT public market scanner — never places orders.")
    st.title("Early Breakout Hunter — Binance SPOT Scanner")

    cfg = _render_sidebar_settings(ScanConfig())
    result: ScanResult | None = st.session_state.get("last_scan_result")

    _render_status_bar(result, cfg)
    if st.session_state.get("last_scan_error"):
        st.error(f"Scan error: {st.session_state['last_scan_error']}")

    # Timed non-blocking auto-refresh using Streamlit's native fragment scheduler (no while True loops).
    if st.session_state.get("auto_refresh_enabled"):
        if hasattr(st, "fragment"):
            @st.fragment(run_every=int(cfg.scan_interval_sec))
            def _auto_refresh_fragment() -> None:
                last_mono = st.session_state.get("last_scan_mono")
                if last_mono is None or (time.monotonic() - float(last_mono)) >= max(1, int(cfg.scan_interval_sec) - 1):
                    _execute_scan()
                    st.rerun(scope="app")

            _auto_refresh_fragment()
        else:
            st.sidebar.info("Timed auto-refresh requires Streamlit >= 1.37 (`st.fragment`). Use 'Run Scan Now'.")

    tabs = st.tabs(
        [
            "Live Signals",
            "Watchlist",
            "Rejected & Why",
            "Market Context",
            "Performance",
            "Settings",
        ]
    )

    with tabs[0]:
        _render_live_signals_tab(result)
    with tabs[1]:
        _render_watchlist_tab(cfg)
    with tabs[2]:
        _render_rejected_tab(result)
    with tabs[3]:
        _render_market_context_tab(result)
    with tabs[4]:
        _render_performance_tab(cfg)
    with tabs[5]:
        _render_settings_tab(cfg)


if __name__ == "__main__":
    main()
