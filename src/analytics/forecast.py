"""
forecast.py — 12-week Holt-Winters delay & disruption forecasting with 80% confidence bands.

Uses real weekly curated route history (2015–2024) grouped by trade_route_type sector
to produce SupplyGuard-style forward projections grounded in ResilientAI's datasets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def holt_winters_forecast(
    series: np.ndarray,
    horizon: int = 12,
    season_len: int = 13,
    alpha: float = 0.25,
    beta: float = 0.08,
    gamma: float = 0.20,
    phi: float = 0.90,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Damped-trend additive Holt-Winters smoothing with 80% prediction intervals.

    Returns (point_forecast, lower_80, upper_80, slope).
    """
    y = np.asarray(series, dtype=float)
    n = len(y)
    if n < 4:
        mean_val = float(np.mean(y)) if n else 0.0
        pts = np.full(horizon, mean_val)
        band = np.full(horizon, max(0.5, mean_val * 0.15))
        return pts, np.maximum(0.0, pts - band), pts + band, 0.0

    use_seasonal = n >= season_len * 2
    if use_seasonal:
        level = float(np.mean(y[:season_len]))
        trend = float((np.mean(y[season_len : 2 * season_len]) - level) / season_len)
        seasonals = list(y[:season_len] - level)
    else:
        level = float(y[0])
        trend = float((y[-1] - y[0]) / max(1, n - 1)) * 0.2
        seasonals = [0.0] * season_len

    residuals = []
    for t in range(n):
        s_idx = t % season_len
        s_val = seasonals[s_idx] if use_seasonal else 0.0
        fitted = level + phi * trend + s_val
        residuals.append(y[t] - fitted)

        prev_level = level
        level = alpha * (y[t] - s_val) + (1.0 - alpha) * (prev_level + phi * trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * phi * trend
        if use_seasonal:
            seasonals[s_idx] = gamma * (y[t] - level) + (1.0 - gamma) * s_val

    sigma = float(np.std(residuals[-min(len(residuals), 52):]))
    sigma = max(sigma, 0.25)
    z_80 = 1.2816  # 80% two-sided normal quantile

    point = np.zeros(horizon, dtype=float)
    lower = np.zeros(horizon, dtype=float)
    upper = np.zeros(horizon, dtype=float)
    phi_cum = 0.0

    for h in range(1, horizon + 1):
        phi_cum += phi ** h
        s_val = seasonals[(n + h - 1) % season_len] if use_seasonal else 0.0
        pred = max(0.0, level + phi_cum * trend + s_val)
        half_width = z_80 * sigma * np.sqrt(1.0 + 0.12 * (h - 1))
        point[h - 1] = round(pred, 2)
        lower[h - 1] = round(max(0.0, pred - half_width), 2)
        upper[h - 1] = round(pred + half_width, 2)

    return point, lower, upper, float(trend)


def build_sector_forecast(
    df: pd.DataFrame,
    sector: str = "All",
    horizon: int = 12,
    metric_col: str = "shipping_delay_days",
) -> dict:
    """Compute a 12-week forward forecast and summary KPIs for a sector."""
    if df.empty or "date" not in df.columns or metric_col not in df.columns:
        return {"empty": True}

    work = df.copy()
    if sector != "All" and "trade_route_type" in work.columns:
        work = work[work["trade_route_type"] == sector]
    if work.empty:
        return {"empty": True}

    work["date"] = pd.to_datetime(work["date"])
    weekly = (
        work.groupby("date", as_index=False)
        .agg(
            avg_delay=(metric_col, "mean"),
            disruption_rate=("will_be_disrupted", "mean") if "will_be_disrupted" in work.columns else (metric_col, "count"),
            avg_volume=("trade_volume_tonnes", "mean") if "trade_volume_tonnes" in work.columns else (metric_col, "count"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )

    series = weekly["avg_delay"].to_numpy()
    pts, lo, hi, slope = holt_winters_forecast(series, horizon=horizon)
    last_date = weekly["date"].iloc[-1]
    future_dates = [last_date + pd.Timedelta(weeks=i) for i in range(1, horizon + 1)]
    week_labels = [f"W{i}" for i in range(1, horizon + 1)]

    forecast_df = pd.DataFrame({
        "week": week_labels,
        "date": future_dates,
        "forecast": pts,
        "lower_80": lo,
        "upper_80": hi,
    })

    peak_idx = int(np.argmax(pts))
    peak_week = week_labels[peak_idx]
    peak_val = float(pts[peak_idx])
    avg_val = round(float(np.mean(pts)), 2)
    act_idx = max(0, peak_idx - 2)
    action_by_week = week_labels[act_idx]

    if slope > 0.02:
        trend_label = "increasing"
    elif slope < -0.02:
        trend_label = "decreasing"
    else:
        trend_label = "stable"

    return {
        "empty": False,
        "sector": sector,
        "horizon": horizon,
        "history_df": weekly.tail(26),
        "forecast_df": forecast_df,
        "peak_week": peak_week,
        "peak_value": peak_val,
        "avg_weekly": avg_val,
        "action_by_week": action_by_week,
        "trend": trend_label,
    }
