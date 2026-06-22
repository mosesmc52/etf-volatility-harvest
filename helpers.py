# === single_iteration_trader.py ===
from __future__ import annotations

import io
import json
import math
import os
from datetime import datetime, timedelta
from typing import Dict, Optional, TextIO

import boto3
import numpy as np
import pandas as pd
from alpaca.common.exceptions import APIError
from alpaca.data.timeframe import TimeFrame

# ---------- Config (match your backtest) ----------


PERIODS_PER_YEAR = 252
BUY, SELL = "buy", "sell"


def str2bool(value):
    valid = {
        "true": True,
        "t": True,
        "1": True,
        "on": True,
        "false": False,
        "f": False,
        "0": False,
    }

    if isinstance(value, bool):
        return value

    lower_value = value.lower()
    if lower_value in valid:
        return valid[lower_value]
    else:
        raise ValueError('invalid literal for boolean: "%s"' % value)


def getenv_float(name: str, default: float) -> float:
    """
    Read an environment variable as a float.

    - Returns `default` if the variable is missing
    - Returns `default` if conversion fails
    """
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def getenv_int(name: str, default: float) -> float:
    """
    Read an environment variable as a float.

    - Returns `default` if the variable is missing
    - Returns `default` if conversion fails
    """
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _get_current_positions(api) -> Dict[str, int]:
    """
    Returns {symbol: signed_qty} for all open positions.
    Alpaca qty is typically positive for long positions.
    """
    out = {}
    try:
        positions = api.list_positions()
        for p in positions:
            sym = getattr(p, "symbol", None)
            qty = int(float(getattr(p, "qty", 0)))
            if sym and qty != 0:
                out[sym] = qty
    except Exception as e:
        print(f"[WARN] Unable to list positions: {e}")
    return out


def process_position(api, security, qty, is_live_trade=False):
    try:
        position = api.get_position(security)
        current_qty = int(float(getattr(position, "qty", 0)))
    except APIError:
        current_qty = 0

    diff = qty - current_qty

    if is_live_trade:
        if diff > 0:
            api.submit_order(
                symbol=security,
                time_in_force="day",
                side=BUY,
                type="market",
                qty=abs(diff),
            )
        elif diff < 0:
            api.submit_order(
                symbol=security,
                time_in_force="day",
                side=SELL,
                type="market",
                qty=abs(diff),
            )

    action = "NOOP" if diff == 0 else (BUY if diff > 0 else SELL)
    return action, current_qty, qty, diff


def price_history(
    api,
    ticker: str,
    start_date,
    end_date,
    feed: str = "iex",
):
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")

    try:
        return api.get_bars(
            ticker,
            TimeFrame.Day,
            start_str,
            end_str,
            adjustment="all",
            feed=feed,
        )
    except APIError as e:
        msg = str(e).lower()
        # Preserve your SIP subscription fallback
        if "sip" in msg and "subscription" in msg:
            return api.get_bars(
                ticker,
                TimeFrame.Day,
                start_str,
                end_str,
                adjustment="all",
                feed="iex",
            )
        raise


def _bars_to_series_close(bars, symbol: str | None = None) -> pd.Series:
    """
    Convert Alpaca bars to a daily close Series.

    alpaca-py BarSet.df is typically MultiIndex: (symbol, timestamp).
    """
    if bars is None:
        return pd.Series(dtype=float)

    if hasattr(bars, "df"):
        df = bars.df.copy()
    else:
        try:
            df = pd.DataFrame(bars)
        except Exception:
            return pd.Series(dtype=float)

    if df.empty:
        return pd.Series(dtype=float)

    # If MultiIndex (symbol, timestamp), slice to one symbol
    if isinstance(df.index, pd.MultiIndex):
        if symbol is None:
            # if caller didn't pass symbol, try to infer the first
            try:
                symbol = df.index.get_level_values(0)[0]
            except Exception:
                return pd.Series(dtype=float)
        try:
            df = df.xs(symbol, level=0)
        except Exception:
            return pd.Series(dtype=float)

    if "close" not in df.columns:
        return pd.Series(dtype=float)

    # Ensure datetime index
    if not isinstance(df.index, pd.DatetimeIndex):
        if "timestamp" in df.columns:
            df.index = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        elif "t" in df.columns:
            df.index = pd.to_datetime(df["t"], utc=True, errors="coerce")
        else:
            return pd.Series(dtype=float)

    dates = df.index.tz_convert(None).normalize()
    ser = pd.Series(df["close"].astype(float).values, index=dates)
    return ser.groupby(level=0).last().dropna().sort_index()


def percentile_rank(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1]
        if np.isfinite(x).all()
        else np.nan,
        raw=False,
    )


def covariance_risk_parity_weights(cov: pd.DataFrame) -> pd.Series:
    diag = np.diag(cov.values)
    inv_var = 1.0 / np.where(diag > 0, diag, np.nan)
    inv_var = np.nan_to_num(inv_var, nan=0.0, posinf=0.0, neginf=0.0)
    if inv_var.sum() == 0:
        return pd.Series(
            np.repeat(1.0 / len(cov.columns), len(cov.columns)), index=cov.columns
        )
    w = inv_var / inv_var.sum()
    return pd.Series(w, index=cov.columns)


def _compute_target_weights_and_leverage(
    px: pd.DataFrame,
    *,
    tickers: tuple[str, str, str],
    vol_lookback: int = 40,
    cov_lookback: int = 60,
    momentum_lookback: int = 63,
    target_vol: float = 0.10,
    leverage_cap: float = 2.0,
    high_vol_anchor: str = "SPY",
    regime_window: int = 126,
    enter_score: float = 0.65,
    exit_score: float = 0.45,
    baseline_when_inactive: tuple[float, float, float] = (0.0, 1.0, 0.0),
    momentum_tilt_strength: float = 0.30,
    max_asset_weight: float = 0.65,
) -> dict:
    """
    Computes latest target weights + leverage using the enhanced notebook logic.
    """
    vol_lookback = int(vol_lookback)
    cov_lookback = int(cov_lookback)
    momentum_lookback = int(momentum_lookback)
    regime_window = int(regime_window)
    target_vol = float(target_vol)
    leverage_cap = float(leverage_cap)
    enter_score = float(enter_score)
    exit_score = float(exit_score)
    momentum_tilt_strength = float(momentum_tilt_strength)
    max_asset_weight = float(max_asset_weight)

    cols = list(tickers)
    px = px[cols].dropna()

    min_history = max(regime_window, cov_lookback, momentum_lookback, vol_lookback) + 20
    if len(px) < min_history:
        raise ValueError("Not enough history for requested windows.")

    r = px.pct_change().dropna()
    idx = r.index

    anchor_rv = r[high_vol_anchor].rolling(vol_lookback).std(ddof=1) * np.sqrt(
        PERIODS_PER_YEAR
    )
    anchor_rv_pct = percentile_rank(anchor_rv, regime_window)

    avg_corr = pd.Series(index=idx, dtype=float)
    dispersion = pd.Series(index=idx, dtype=float)
    rp_weights = pd.DataFrame(index=idx, columns=cols, dtype=float)
    tilt_weights = pd.DataFrame(index=idx, columns=cols, dtype=float)

    base = np.array(baseline_when_inactive, dtype=float)
    if np.any(base < 0):
        raise ValueError("baseline_when_inactive cannot contain negative weights.")
    base = base / base.sum() if base.sum() > 0 else np.zeros(len(cols))
    w_base = pd.DataFrame(
        np.tile(base, (len(idx), 1)),
        index=idx,
        columns=cols,
    )

    for dt in idx:
        hist = r.loc[:dt, cols].tail(cov_lookback)
        if len(hist) >= cov_lookback:
            cov = hist.cov()
            corr = hist.corr()
            avg_corr.loc[dt] = corr.where(~np.eye(len(cols), dtype=bool)).stack().mean()
            rp_w = covariance_risk_parity_weights(cov)
            rp_weights.loc[dt] = rp_w.values
            dispersion.loc[dt] = float(hist.mean().std() * np.sqrt(PERIODS_PER_YEAR))

        mom_hist = px.loc[:dt, cols]
        if len(mom_hist) > momentum_lookback:
            mom = mom_hist.iloc[-1] / mom_hist.iloc[-momentum_lookback - 1] - 1.0
            mom = mom.clip(lower=0.0)
            if mom.sum() == 0:
                mom = pd.Series(
                    np.repeat(1.0 / len(cols), len(cols)),
                    index=cols,
                )
            else:
                mom = mom / mom.sum()
            tilt_weights.loc[dt] = mom.values

    equal_weight = pd.Series(np.repeat(1.0 / len(cols), len(cols)), index=cols)
    rp_weights = rp_weights.ffill().fillna(equal_weight)
    tilt_weights = tilt_weights.ffill().fillna(equal_weight)

    avg_corr_pct = percentile_rank(avg_corr, regime_window)
    dispersion_pct = percentile_rank(dispersion, regime_window)
    regime_score = (
        0.45 * anchor_rv_pct + 0.35 * (1.0 - avg_corr_pct) + 0.20 * dispersion_pct
    ).clip(0.0, 1.0)
    regime_score = regime_score.shift(1).reindex(idx)

    active = pd.Series(0.0, index=idx)
    is_on = False
    for dt in idx:
        score = regime_score.loc[dt]
        if np.isnan(score):
            active.loc[dt] = 1.0 if is_on else 0.0
            continue
        if not is_on and score >= enter_score:
            is_on = True
        elif is_on and score <= exit_score:
            is_on = False
        active.loc[dt] = 1.0 if is_on else 0.0

    active_strength = active * regime_score.fillna(0.0)

    w_active = (
        (1.0 - momentum_tilt_strength) * rp_weights
        + momentum_tilt_strength * tilt_weights
    )
    w_active = w_active.clip(lower=0.0, upper=max_asset_weight)
    w_active = w_active.div(w_active.sum(axis=1), axis=0).fillna(rp_weights)

    w_target = w_base.mul(1.0 - active_strength, axis=0) + w_active.mul(
        active_strength, axis=0
    )
    w_target = w_target.div(w_target.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(
        w_base
    )

    port_ret = (r[cols] * w_target[cols]).sum(axis=1)
    realized = port_ret.rolling(vol_lookback).std(ddof=1) * np.sqrt(PERIODS_PER_YEAR)
    leverage = (target_vol / realized).clip(0.0, leverage_cap).shift(1).fillna(1.0)

    dt = idx[-1]
    prev_dt = idx[-2] if len(idx) >= 2 else None

    return {
        "asof": dt,
        "prev_asof": prev_dt,
        "active": float(active.loc[dt]),
        "active_strength": float(active_strength.loc[dt]),
        "prev_active_strength": (
            float(active_strength.loc[prev_dt]) if prev_dt is not None else np.nan
        ),
        "regime_score": float(regime_score.loc[dt]),
        "anchor_realized_vol": float(anchor_rv.loc[dt]),
        "avg_corr": float(avg_corr.loc[dt]),
        "dispersion": float(dispersion.loc[dt]),
        "weights": w_target.loc[dt],
        "risk_parity_weights": rp_weights.loc[dt],
        "tilt_weights": tilt_weights.loc[dt],
        "active_weights": w_active.loc[dt],
        "baseline_weights": w_base.loc[dt],
        "leverage": float(leverage.loc[dt]),
        "portfolio_realized_vol": float(realized.loc[dt]),
        "last_close": px.loc[dt],
    }


def _should_trade_today(
    px_index: pd.DatetimeIndex, asof: pd.Timestamp, rule: str
) -> bool:
    """
    Decide if `asof` is a rebalance date according to `rule`,
    using the *actual* trading dates available in px_index.

    rule examples: "W-FRI", "W-MON", "M"
    """
    s = pd.Series(1.0, index=px_index).sort_index()
    rb_dates = s.resample(rule).last().index
    # only consider rebalance dates that are actual trading dates
    rb_dates = rb_dates.intersection(px_index)
    return asof in set(rb_dates)


def _current_portfolio_exposure_state(
    api, tickers: tuple[str, str, str], last_close: pd.Series, account_equity: float
) -> tuple[pd.Series, float]:
    pos_map: dict[str, float] = {}
    for p in api.list_positions():
        pos_map[str(p.symbol).upper()] = float(p.qty)

    exposures: dict[str, float] = {}
    gross_exposure = 0.0
    for t in tickers:
        qty = float(pos_map.get(t.upper(), 0.0))
        px = float(last_close.get(t, np.nan))
        exposure = (
            0.0 if (qty == 0.0 or (not np.isfinite(px)) or px <= 0.0) else qty * px
        )
        exposures[t] = exposure / account_equity if account_equity > 0.0 else 0.0
        gross_exposure += exposure

    cash_weight = 1.0 - (gross_exposure / account_equity) if account_equity > 0.0 else 0.0
    return pd.Series(exposures, dtype=float), float(cash_weight)


def run_single_iteration(
    api,
    *,
    tickers: tuple[str, str, str] = ("SPY", "TLT", "GLD"),
    equity_fraction: float = 1.0,
    is_live_trade: bool = False,
    feed: str = "iex",
    # Trade gating
    is_rebalance_date: str = "W-FRI",  # calendar rule, e.g. "W-FRI" or "M"
    forced_rebalance: bool = False,  # NEW: force rebalance today (ignores calendar+drift)
    # Strategy params
    vol_lookback: int = 40,
    cov_lookback: int = 60,
    momentum_lookback: int = 63,
    target_vol: float = 0.10,
    leverage_cap: float = 2.0,
    high_vol_anchor: str = "SPY",
    high_vol_window: int = 63,  # legacy alias for the prior algorithm
    high_vol_threshold: float = 0.20,  # legacy alias for the prior algorithm
    regime_window: int = 126,
    enter_score: float = 0.65,
    exit_score: float = 0.45,
    baseline_when_inactive: tuple[float, float, float] = (0.0, 1.0, 0.0),
    momentum_tilt_strength: float = 0.30,
    max_asset_weight: float = 0.65,
    # NEW: drift-based trigger
    drift_threshold: float | None = 0.08,  # L1 drift in weights; None disables
    drift_only_when_active: bool = True,  # recommended: only drift-trade when active_strength > 0
    active_strength_change_threshold: float = 0.15,
    # History
    min_days: int = 420,
) -> dict:
    """
    Single-iteration execution for Alpaca.

    - Computes target weights + leverage each run (using only past data, no lookahead).
    - Trades only when calendar, drift, active-strength change, or forced rebalance triggers.
    - When not trading, returns diagnostics.

    Notes:
    - This function sizes target quantities based on account equity * equity_fraction * leverage.
    - It uses last close prices for sizing (not intraday).
    """
    # --------------------------------------------
    # Download history
    # --------------------------------------------
    end_date = datetime.utcnow().date() + timedelta(days=1)
    start_date = end_date - timedelta(days=min_days)

    closes: dict[str, pd.Series] = {}
    for t in tickers:
        bars = price_history(api, t, start_date, end_date, feed=feed)
        ser = _bars_to_series_close(bars)
        if not ser.empty:
            closes[t] = ser

    if not closes:
        raise RuntimeError("No price history available for tickers.")

    px = pd.concat(closes, axis=1).dropna(how="all")
    px.columns = [c.upper() for c in px.columns]
    px.index = pd.to_datetime(px.index).tz_localize(None)
    px = px.sort_index()

    # ensure all tickers present
    missing = [t for t in tickers if t.upper() not in px.columns]
    if missing:
        raise RuntimeError(f"Missing price history for: {missing}")

    px = px[[t.upper() for t in tickers]].dropna()
    min_history = max(regime_window, cov_lookback, momentum_lookback, vol_lookback) + 20
    if len(px) < min_history:
        raise RuntimeError("Not enough history to compute signals.")

    # --------------------------------------------
    # Signals (as-of latest bar)
    # --------------------------------------------
    sig = _compute_target_weights_and_leverage(
        px,
        tickers=tuple([t.upper() for t in tickers]),
        vol_lookback=vol_lookback,
        cov_lookback=cov_lookback,
        momentum_lookback=momentum_lookback,
        target_vol=target_vol,
        leverage_cap=leverage_cap,
        high_vol_anchor=high_vol_anchor.upper(),
        regime_window=regime_window,
        enter_score=enter_score,
        exit_score=exit_score,
        baseline_when_inactive=baseline_when_inactive,
        momentum_tilt_strength=momentum_tilt_strength,
        max_asset_weight=max_asset_weight,
    )

    asof: pd.Timestamp = sig["asof"]
    w_target: pd.Series = (
        sig["weights"].reindex([t.upper() for t in tickers]).astype(float)
    )
    last_close: pd.Series = (
        sig["last_close"].reindex([t.upper() for t in tickers]).astype(float)
    )
    active: float = float(sig["active"])
    active_strength: float = float(sig["active_strength"])
    prev_active_strength: float = float(sig.get("prev_active_strength", np.nan))
    lev: float = float(sig["leverage"])

    # --------------------------------------------
    # Trade gating: calendar OR drift OR signal change OR forced
    # --------------------------------------------
    should_trade_calendar = _should_trade_today(px.index, asof, is_rebalance_date)

    account_equity: float | None = None
    drift: Optional[float] = None
    should_trade_drift = False
    if drift_threshold is not None:
        account_equity = float(api.get_account().equity)
        w_now, cash_now = _current_portfolio_exposure_state(
            api,
            tuple([t.upper() for t in tickers]),
            last_close,
            account_equity,
        )
        w_target_exposure = w_target * lev
        cash_target = 1.0 - float(w_target_exposure.sum())
        drift = float((w_now - w_target_exposure).abs().sum() + abs(cash_now - cash_target))
        if drift_only_when_active:
            should_trade_drift = (active_strength > 0.0) and (
                drift >= float(drift_threshold)
            )
        else:
            should_trade_drift = drift >= float(drift_threshold)

    active_strength_change = (
        abs(active_strength - prev_active_strength)
        if math.isfinite(prev_active_strength)
        else np.nan
    )
    should_trade_signal_change = bool(
        math.isfinite(active_strength_change)
        and active_strength_change >= float(active_strength_change_threshold)
    )

    should_trade = bool(
        forced_rebalance
        or should_trade_calendar
        or should_trade_drift
        or should_trade_signal_change
    )

    # --------------------------------------------
    # Diagnostics payload (always)
    # --------------------------------------------
    base_out = {
        "asof": asof,
        "forced_rebalance": forced_rebalance,
        "should_trade": should_trade,
        "should_trade_calendar": bool(should_trade_calendar),
        "should_trade_drift": bool(should_trade_drift),
        "should_trade_signal_change": bool(should_trade_signal_change),
        "rebalance_rule": is_rebalance_date,
        "drift": drift,
        "drift_threshold": drift_threshold,
        "drift_only_when_active": drift_only_when_active,
        "active": active,
        "active_strength": active_strength,
        "prev_active_strength": prev_active_strength,
        "active_strength_change": active_strength_change,
        "active_strength_change_threshold": active_strength_change_threshold,
        "regime_score": float(sig.get("regime_score", np.nan)),
        "anchor_realized_vol": float(sig.get("anchor_realized_vol", np.nan)),
        "avg_corr": float(sig.get("avg_corr", np.nan)),
        "dispersion": float(sig.get("dispersion", np.nan)),
        "portfolio_realized_vol": float(sig.get("portfolio_realized_vol", np.nan)),
        "weights": w_target.to_dict(),
        "risk_parity_weights": sig["risk_parity_weights"].to_dict(),
        "tilt_weights": sig["tilt_weights"].to_dict(),
        "active_weights": sig["active_weights"].to_dict(),
        "target_exposure_weights": (w_target * lev).to_dict(),
        "leverage": lev,
        "last_close": last_close.to_dict(),
        "equity_fraction": float(equity_fraction),
        "Params": {
            "tickers": tuple([t.upper() for t in tickers]),
            "vol_lookback": vol_lookback,
            "cov_lookback": cov_lookback,
            "momentum_lookback": momentum_lookback,
            "target_vol": target_vol,
            "leverage_cap": leverage_cap,
            "high_vol_anchor": high_vol_anchor.upper(),
            "regime_window": regime_window,
            "enter_score": enter_score,
            "exit_score": exit_score,
            "high_vol_window": high_vol_window,
            "high_vol_threshold": high_vol_threshold,
            "momentum_tilt_strength": momentum_tilt_strength,
            "max_asset_weight": max_asset_weight,
            "baseline_when_inactive": baseline_when_inactive,
            "periods_per_year": PERIODS_PER_YEAR,
            "feed": feed,
            "min_days": min_days,
            "is_rebalance_date": is_rebalance_date,
            "drift_threshold": drift_threshold,
            "drift_only_when_active": drift_only_when_active,
            "active_strength_change_threshold": active_strength_change_threshold,
            "forced_rebalance": forced_rebalance,
        },
    }

    if not should_trade:
        base_out.update(
            {
                "account_equity": None,
                "alloc_equity": None,
                "target_qty": {t.upper(): None for t in tickers},
                "execution": {
                    t.upper(): {
                        "action": "NOOP",
                        "target_qty": None,
                        "diff": 0,
                        "submitted": [],
                    }
                    for t in tickers
                },
                "note": (
                    f"Skipped trading: forced={forced_rebalance}, "
                    f"calendar={should_trade_calendar} (rule={is_rebalance_date}), "
                    f"drift={drift} (thr={drift_threshold}, only_when_active={drift_only_when_active}), "
                    f"active_strength_change={active_strength_change} "
                    f"(thr={active_strength_change_threshold}), active={active}, "
                    f"active_strength={active_strength}."
                ),
            }
        )
        return base_out

    # --------------------------------------------
    # Position sizing (only when trading)
    # --------------------------------------------
    if account_equity is None:
        account_equity = float(api.get_account().equity)
    alloc_equity = account_equity * float(equity_fraction)

    target_qty: dict[str, int] = {}
    for sym in [t.upper() for t in tickers]:
        w = float(w_target.get(sym, 0.0))
        dollars = alloc_equity * lev * w
        price = float(last_close.get(sym, np.nan))
        target_qty[sym] = (
            int(dollars // price) if (np.isfinite(price) and price > 0) else 0
        )

    # --------------------------------------------
    # Execute
    # --------------------------------------------
    executions: dict[str, dict] = {}
    for sym, qty in target_qty.items():
        # process_position returns dict in your shared format
        action, current_qty, qty, diff = process_position(
            api, sym, qty, is_live_trade=is_live_trade
        )

        executions[sym] = {
            "action": action,
            "current_qty": current_qty,
            "target_qty": qty,
            "diff": diff,
            "submitted": is_live_trade,
        }

    base_out.update(
        {
            "account_equity": account_equity,
            "alloc_equity": alloc_equity,
            "target_qty": target_qty,
            "execution": executions,
            "note": (
                f"Traded: forced={forced_rebalance}, calendar={should_trade_calendar}, "
                f"drift_trigger={should_trade_drift}, signal_change_trigger={should_trade_signal_change}, "
                f"drift={drift}."
            ),
        }
    )
    return base_out


def print_orders_table(result: dict, stream: Optional[TextIO] = None) -> str:
    """
    Pretty-print execution orders from run_single_iteration() output.

    Returns the formatted string.
    If stream is provided, also writes to that stream.

    Safe for both trade and NOOP days.
    """

    buf = io.StringIO()

    def w(line=""):
        buf.write(line + "\n")

    asof = result.get("asof")
    should_trade = result.get("should_trade", False)
    rebalance_rule = result.get("rebalance_rule", "N/A")
    active = result.get("active")
    leverage = result.get("leverage")
    execution = result.get("execution", {})

    w("=" * 72)
    w(f"Orders as of: {asof.date() if asof is not None else 'N/A'}")
    w(f"Rebalance rule: {rebalance_rule}")
    w(f"High-vol regime active: {bool(active)}")
    w(
        f"Leverage: {leverage:.2f}"
        if isinstance(leverage, (int, float))
        else "Leverage: N/A"
    )
    w(f"Should trade today: {should_trade}")
    w("-" * 72)

    if not should_trade or not execution:
        w("NO ORDERS (not a rebalance date)")
        w("=" * 72)
    else:
        header = f"{'Symbol':<8} {'Action':<6} {'TargetQty':>10} {'Diff':>8}"
        w(header)
        w("-" * len(header))

        for sym, info in execution.items():
            action = info.get("action", "NOOP")
            tgt = info.get("target_qty")
            diff = info.get("diff", 0)

            tgt_str = f"{int(tgt):d}" if isinstance(tgt, (int, float)) else "—"
            diff_str = f"{int(diff):+d}" if isinstance(diff, (int, float)) else "—"

            w(f"{sym:<8} {action:<6} {tgt_str:>10} {diff_str:>8}")

        w("=" * 72)

    out = buf.getvalue()

    if stream:
        print(out, file=stream)

    return out


def _infer_holding_period_days(rule: str | None) -> int | None:
    if not rule:
        return None

    rule = str(rule).upper()
    if rule.startswith("W-"):
        return 7
    if rule in {"D", "B"}:
        return 1
    if rule.startswith("M"):
        return 31
    if rule.startswith("Q"):
        return 92
    return None


def _to_float(value, default: float = 0.0) -> float:
    try:
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def export_strategy_json(
    result: dict,
    output_path: str = "strategy_export.json",
    *,
    strategy_name: str = "etf-volatility-harvest",
    equity_fraction: float = 1.0,
    app_state: str = "PAPER",
) -> dict:
    """
    Export a run_single_iteration() result as a compact strategy JSON payload.

    Mapping:
    - `positions[].target_weight` is leverage-adjusted exposure per symbol.
    - `capital_requested` is the unlevered account allocation fraction.
    - `gross_exposure` / `net_exposure` are derived from exported positions.
    """

    app_state = str(app_state or "PAPER").upper()
    weights = result.get("weights") or {}
    leverage = _to_float(result.get("leverage"), default=0.0)

    capital_requested = _to_float(equity_fraction, default=0.0)

    trade_today = bool(result.get("should_trade")) and app_state != "OBSERVE"
    liquidate_when_inactive = trade_today and capital_requested <= 0.0

    positions = []
    if weights:
        for symbol, weight in weights.items():
            target_weight = _to_float(weight) * leverage
            if abs(target_weight) <= 1e-12:
                continue
            positions.append(
                {
                    "symbol": str(symbol).upper(),
                    "target_weight": round(target_weight, 10),
                }
            )

        positions.sort(key=lambda item: item["symbol"])

    gross_exposure = round(sum(abs(p["target_weight"]) for p in positions), 10)
    net_exposure = round(sum(p["target_weight"] for p in positions), 10)

    payload = {
        "strategy": strategy_name,
        "app_state": app_state,
        "trade_today": trade_today,
        "liquidate_when_inactive": liquidate_when_inactive,
        "capital_requested": round(capital_requested, 10),
        "positions": positions,
        "gross_exposure": gross_exposure,
        "net_exposure": net_exposure,
        "holding_period_days": _infer_holding_period_days(result.get("rebalance_rule")),
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)
        f.write("\n")

    return payload


def print_allocation_report(result: dict, stream: Optional[TextIO] = None) -> str:
    """
    Pretty-print allocation diagnostics from run_single_iteration() output.

    Intended for OBSERVE mode and other read-only reporting flows.
    """

    buf = io.StringIO()

    def w(line=""):
        buf.write(line + "\n")

    asof = result.get("asof")
    active = result.get("active")
    active_strength = result.get("active_strength")
    regime_score = result.get("regime_score")
    leverage = result.get("leverage")
    weights = result.get("weights", {}) or {}
    target_exposure_weights = result.get("target_exposure_weights", {}) or {}

    w("=" * 72)
    w(f"Allocation report as of: {asof.date() if asof is not None else 'N/A'}")
    w(f"High-vol regime active: {bool(active)}")
    w(
        f"Active strength: {active_strength:.4f}"
        if isinstance(active_strength, (int, float))
        else "Active strength: N/A"
    )
    w(
        f"Regime score: {regime_score:.4f}"
        if isinstance(regime_score, (int, float))
        else "Regime score: N/A"
    )
    w(
        f"Leverage: {leverage:.2f}"
        if isinstance(leverage, (int, float))
        else "Leverage: N/A"
    )
    w("-" * 72)

    header = f"{'Symbol':<8} {'Weight%':>10} {'Exposure%':>12}"
    w(header)
    w("-" * len(header))

    for sym in sorted(weights):
        weight = _to_float(weights.get(sym)) * 100.0
        exposure = _to_float(target_exposure_weights.get(sym)) * 100.0
        w(f"{sym:<8} {weight:>9.2f}% {exposure:>11.2f}%")

    cash_exposure = max(
        0.0,
        (1.0 - sum(_to_float(v) for v in target_exposure_weights.values())) * 100.0,
    )
    w("-" * len(header))
    w(f"{'CASH':<8} {'0.00%':>10} {cash_exposure:>11.2f}%")
    w("=" * 72)

    out = buf.getvalue()

    if stream:
        print(out, file=stream)

    return out


def upload_file_to_digitalocean_spaces(
    file_path: str,
    *,
    bucket_name: str,
    region: str,
    object_key: str | None = None,
    access_key: str | None = None,
    secret_key: str | None = None,
    content_type: str = "application/json",
    acl: str | None = None,
) -> dict:
    """Upload a local file to DigitalOcean Spaces via the S3-compatible API."""

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File does not exist: {file_path}")
    if not os.path.isfile(file_path):
        raise IsADirectoryError(
            f"Expected a file path, got a directory or non-file path: {file_path}"
        )
    if not bucket_name:
        raise ValueError("bucket_name is required")
    if not region:
        raise ValueError("region is required")

    spaces_key = access_key or os.getenv("DO_SPACES_KEY")
    spaces_secret = secret_key or os.getenv("DO_SPACES_SECRET")
    if not spaces_key or not spaces_secret:
        raise ValueError(
            "DigitalOcean Spaces credentials are required via arguments or "
            "DO_SPACES_KEY / DO_SPACES_SECRET environment variables."
        )

    key = object_key or os.path.basename(file_path)
    endpoint_url = f"https://{region}.digitaloceanspaces.com"

    client = boto3.client(
        "s3",
        region_name=region,
        endpoint_url=endpoint_url,
        aws_access_key_id=spaces_key,
        aws_secret_access_key=spaces_secret,
    )

    extra_args = {"ContentType": content_type}
    if acl:
        extra_args["ACL"] = acl

    client.upload_file(file_path, bucket_name, key, ExtraArgs=extra_args)

    return {
        "bucket": bucket_name,
        "region": region,
        "object_key": key,
        "endpoint_url": endpoint_url,
        "object_url": f"https://{bucket_name}.{region}.digitaloceanspaces.com/{key}",
    }
