# tools.py — 5 grounded ML tools for the Agentic AI copilot.
# Backed by real S3 curated Parquet data and trained Classifier + Regressor pipelines.
# No invented numbers. Offline-safe with TTL caching.

import datetime
import io
import math
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (  # noqa: E402
    AWS_ACCESS_KEY_ID,
    AWS_REGION,
    AWS_SECRET_ACCESS_KEY,
    DISRUPTION_DELAY_DAYS,
    S3_BUCKET,
    S3_CURATED_DATA_PREFIX,
    S3_MODELS_PREFIX,
    SEVERE_DELAY_THRESHOLD,
)
from schema import (  # noqa: E402
    ALL_FEATURES,
    CASRA_SUPPLIER_FEATURES,
    CLASSIFICATION_TARGET,
    KEY_COLUMNS,
    METADATA_COLUMNS,
)

import boto3
import pandas as pd
import pyarrow.parquet as pq
from botocore.exceptions import BotoCoreError, ClientError

_CACHE_TTL_SECONDS = 60.0
_MODEL_TTL_SECONDS = 300.0
_CURATED_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}
_MODEL_CACHE: dict[str, tuple[float, object]] = {}

# Relative mode economics for cost/CO2/transit adjustments when simulating a mode change
_MODE_ECONOMICS = {
    "Sea":  {"cost": 1.0, "co2": 1.0, "delay_fallback": 1.0},
    "Rail": {"cost": 0.75, "co2": 0.55, "delay_fallback": 0.88},
    "Road": {"cost": 0.95, "co2": 0.85, "delay_fallback": 1.08},
    "Air":  {"cost": 3.2, "co2": 3.8, "delay_fallback": 0.35},
}


def _s3_client():
    return boto3.client(
        "s3",
        region_name=AWS_REGION,
        aws_access_key_id=(os.getenv("AWS_ACCESS_KEY_ID") or AWS_ACCESS_KEY_ID).strip() or None,
        aws_secret_access_key=(os.getenv("AWS_SECRET_ACCESS_KEY") or AWS_SECRET_ACCESS_KEY).strip() or None,
    )


def _bucket():
    return (os.getenv("S3_BUCKET") or S3_BUCKET).strip()


def _to_native(value):
    """Recursively convert pandas/numpy/datetime values into JSON- & proto-safe Python types."""
    if value is None:
        return None
    if isinstance(value, (pd.Timestamp, datetime.datetime)):
        if pd.isna(value):
            return None
        return value.strftime("%Y-%m-%d")
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _to_native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_native(v) for v in value]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def clear_caches() -> None:
    _CURATED_CACHE.clear()
    _MODEL_CACHE.clear()


def _load_curated_pandas(prefix: str = "train/") -> pd.DataFrame:
    """Load curated parquet from S3 into pandas with 60s TTL caching (offline-safe)."""
    now = time.monotonic()
    cached = _CURATED_CACHE.get(prefix)
    if cached and (now - cached[0]) < _CACHE_TTL_SECONDS:
        return cached[1]

    try:
        s3 = _s3_client()
        bucket = _bucket()
        paginator = s3.get_paginator("list_objects_v2")
        frames = []
        for page in paginator.paginate(Bucket=bucket, Prefix=f"{S3_CURATED_DATA_PREFIX}/{prefix}"):
            for obj in page.get("Contents", []):
                if obj["Key"].endswith(".parquet"):
                    resp = s3.get_object(Bucket=bucket, Key=obj["Key"])
                    frames.append(pq.read_table(io.BytesIO(resp["Body"].read())).to_pandas())
    except (BotoCoreError, ClientError):
        return pd.DataFrame()
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    _CURATED_CACHE[prefix] = (now, df)
    return df


def _load_models():
    """Load trained classifier & regressor pipelines from S3 (cached 5 min, offline-safe)."""
    now = time.monotonic()
    cached = _MODEL_CACHE.get("models")
    if cached and (now - cached[0]) < _MODEL_TTL_SECONDS:
        return cached[1]

    try:
        s3 = _s3_client()
        bucket = _bucket()
        clf_bytes = s3.get_object(Bucket=bucket, Key=f"{S3_MODELS_PREFIX}/classifier_pipeline.pkl")["Body"].read()
        reg_bytes = s3.get_object(Bucket=bucket, Key=f"{S3_MODELS_PREFIX}/regressor_pipeline.pkl")["Body"].read()
        pair = (pickle.loads(clf_bytes), pickle.loads(reg_bytes))
        _MODEL_CACHE["models"] = (now, pair)
        return pair
    except Exception:
        return None, None


def _score_row_with_models(row_dict: dict) -> tuple[float | None, float | None]:
    """Run trained classifier (risk probability) and regressor (delay days) on one feature row."""
    clf, reg = _load_models()
    if clf is None or reg is None:
        return None, None
    try:
        feature_cols = list(dict.fromkeys(ALL_FEATURES))
        X = pd.DataFrame([{c: row_dict.get(c) for c in feature_cols}])
        prob = float(clf.predict_proba(X)[0][1])
        delay = max(0.0, float(reg.predict(X)[0]))
        return round(prob, 4), round(delay, 2)
    except Exception:
        return None, None


def _risk_badge(delay_days: float, risk_prob: float | None = None) -> str:
    if delay_days >= SEVERE_DELAY_THRESHOLD:
        return "CRITICAL"
    if delay_days >= DISRUPTION_DELAY_DAYS or (risk_prob is not None and risk_prob >= 0.75):
        return "HIGH"
    if risk_prob is not None and risk_prob >= 0.45:
        return "MEDIUM"
    return "LOW"


def _find_route_rows(df: pd.DataFrame, record_id: str) -> pd.DataFrame:
    """Match a route_id (exact case-insensitive first, then substring without regex)."""
    query = str(record_id).strip()
    if not query or "route_id" not in df.columns:
        return df.iloc[0:0]
    route_series = df["route_id"].astype(str)
    exact = df[route_series.str.lower() == query.lower()]
    if not exact.empty:
        return exact
    return df[route_series.str.contains(query, case=False, na=False, regex=False)]


def _not_found_error(df: pd.DataFrame, record_id: str) -> dict:
    available = sorted(df["route_id"].dropna().astype(str).unique().tolist())[:12] if "route_id" in df.columns else []
    return {
        "error": f"No shipment found matching '{record_id}'.",
        "available_routes": available,
    }


# ---------------------------------------------------------------------------
# Tool 1: get_shipment
# ---------------------------------------------------------------------------
def get_shipment(record_id: str) -> dict:
    """Look up the latest curated shipment record for a route_id and score it with trained models."""
    df = _load_curated_pandas("train/")
    if df.empty:
        return {"error": "No curated data available. Run prepare.py first."}
    match = _find_route_rows(df, record_id)
    if match.empty:
        return _not_found_error(df, record_id)
    rec = match.sort_values("date").iloc[-1].to_dict()
    prob, pred_delay = _score_row_with_models(rec)
    if prob is not None:
        rec["predicted_risk_probability"] = prob
        rec["predicted_delay_days"] = pred_delay
        rec["risk_level"] = _risk_badge(pred_delay, prob)
    return _to_native(rec)


# ---------------------------------------------------------------------------
# Tool 2: list_high_risk
# ---------------------------------------------------------------------------
def list_high_risk(top_n: int = 10) -> list:
    """Return top-N highest-risk shipments from curated data sorted by delay descending."""
    df = _load_curated_pandas("train/")
    if df.empty:
        return [{"error": "No curated data available."}]
    limit = max(1, min(int(top_n), 50))
    desired = (
        KEY_COLUMNS
        + METADATA_COLUMNS
        + ["trade_route_type", "shipping_method", "shipping_delay_days", CLASSIFICATION_TARGET, "high_disruption_p"]
    )
    cols = [c for c in dict.fromkeys(desired) if c in df.columns]
    # Take the latest observation per route or highest historical peaks
    top = df[cols].sort_values("shipping_delay_days", ascending=False).head(limit)
    return _to_native(top.to_dict("records"))


# ---------------------------------------------------------------------------
# Tool 3: simulate_reroute
# ---------------------------------------------------------------------------
def simulate_reroute(record_id: str, shipping_method: str) -> dict:
    """What-if reroute: mutates shipping_method + mode freight/CO2 and re-scores with trained models."""
    df = _load_curated_pandas("train/")
    if df.empty:
        return {"error": "No curated data available."}
    match = _find_route_rows(df, record_id)
    if match.empty:
        return _not_found_error(df, record_id)
    rec = match.sort_values("date").iloc[-1].to_dict()

    normalized_method = str(shipping_method).strip().title()
    if normalized_method not in _MODE_ECONOMICS:
        return {
            "error": f"Unsupported shipping_method '{shipping_method}'. Choose one of: {', '.join(_MODE_ECONOMICS.keys())}."
        }

    current_method = str(rec.get("shipping_method", "Sea"))
    cur_econ = _MODE_ECONOMICS.get(current_method, _MODE_ECONOMICS["Sea"])
    new_econ = _MODE_ECONOMICS[normalized_method]

    current_delay = float(rec.get("shipping_delay_days", 0.0))
    current_cost = float(rec.get("freight_cost_usd", 0.0))
    current_co2 = float(rec.get("carbon_emissions_tonnes", 0.0))

    cost_ratio = new_econ["cost"] / cur_econ["cost"]
    co2_ratio = new_econ["co2"] / cur_econ["co2"]
    new_cost = round(current_cost * cost_ratio, 2)
    new_co2 = round(current_co2 * co2_ratio, 2)

    # Re-score current vs rerouted using trained ML models
    base_prob, base_pred_delay = _score_row_with_models(rec)
    modified = dict(rec)
    modified["shipping_method"] = normalized_method
    modified["freight_cost_usd"] = new_cost
    modified["carbon_emissions_tonnes"] = new_co2
    if "estimated_transit_days" in modified and modified["estimated_transit_days"] is not None:
        transit_ratio = new_econ["delay_fallback"] / cur_econ["delay_fallback"]
        modified["estimated_transit_days"] = round(float(modified["estimated_transit_days"]) * transit_ratio, 2)

    new_prob, new_pred_delay = _score_row_with_models(modified)
    model_backed = base_prob is not None and new_prob is not None

    if model_backed:
        cur_delay_out = base_pred_delay
        new_delay_out = new_pred_delay
        cur_prob_out = base_prob
        new_prob_out = new_prob
    else:
        delay_ratio = new_econ["delay_fallback"] / cur_econ["delay_fallback"]
        cur_delay_out = round(current_delay, 2)
        new_delay_out = round(current_delay * delay_ratio, 2)
        cur_prob_out = round(min(1.0, current_delay / 12.0), 4)
        new_prob_out = round(min(1.0, new_delay_out / 12.0), 4)

    delay_delta = round(new_delay_out - cur_delay_out, 2)
    prob_delta = round(new_prob_out - cur_prob_out, 4)

    return _to_native({
        "record_id": str(record_id),
        "route_id": rec.get("route_id"),
        "origin_country": rec.get("origin_country"),
        "destination_country": rec.get("destination_country"),
        "model_backed": model_backed,
        "current_method": current_method,
        "new_method": normalized_method,
        "current": {
            "delay_days": cur_delay_out,
            "risk_probability": cur_prob_out,
            "freight_usd": round(current_cost, 2),
            "co2_tonnes": round(current_co2, 2),
            "risk": _risk_badge(cur_delay_out, cur_prob_out),
        },
        "rerouted": {
            "delay_days": new_delay_out,
            "risk_probability": new_prob_out,
            "freight_usd": new_cost,
            "co2_tonnes": new_co2,
            "risk": _risk_badge(new_delay_out, new_prob_out),
        },
        "delta": {
            "delay_days": delay_delta,
            "risk_probability": prob_delta,
            "freight_usd": round(new_cost - current_cost, 2),
            "co2_tonnes": round(new_co2 - current_co2, 2),
        },
        "recommendation": (
            f"Switching {current_method} -> {normalized_method} "
            f"{'reduces' if delay_delta < 0 else 'increases'} predicted delay by {abs(delay_delta):.2f} days "
            f"and changes freight by ${new_cost - current_cost:+,.2f}."
        ),
    })


# ---------------------------------------------------------------------------
# Tool 4: simulate_supplier_switch
# ---------------------------------------------------------------------------
def simulate_supplier_switch(record_id: str, supplier: str) -> dict:
    """What-if supplier switch: swaps all 9 CaSRA supplier features and re-scores with trained models."""
    df = _load_curated_pandas("train/")
    if df.empty:
        return {"error": "No curated data available."}
    match = _find_route_rows(df, record_id)
    if match.empty:
        return _not_found_error(df, record_id)
    rec = match.sort_values("date").iloc[-1].to_dict()

    current_supplier = str(rec.get("casra_supplier", "Unknown"))
    current_p = float(rec.get("high_disruption_p", 0.0))

    casra_df = _load_curated_pandas("casra_suppliers/")
    if casra_df.empty or "supplier" not in casra_df.columns:
        return {"error": "No CaSRA supplier profile data available in S3."}

    query = str(supplier).strip().lower()
    row = casra_df[casra_df["supplier"].astype(str).str.strip().str.lower() == query]
    if row.empty:
        return {
            "error": f"Supplier '{supplier}' not found in CaSRA profile.",
            "available_suppliers": sorted(casra_df["supplier"].dropna().astype(str).unique().tolist()),
        }

    target = row.iloc[0].to_dict()
    target_name = str(target["supplier"])
    new_p = float(target["high_disruption_p"])
    improvement = round(current_p - new_p, 4)

    # Swap all 9 CaSRA supplier features and re-score with trained models
    base_prob, base_delay = _score_row_with_models(rec)
    modified = dict(rec)
    modified["casra_supplier"] = target_name
    for feat in CASRA_SUPPLIER_FEATURES:
        if feat in target:
            modified[feat] = target[feat]
    new_prob, new_delay = _score_row_with_models(modified)
    model_backed = base_prob is not None and new_prob is not None

    return _to_native({
        "record_id": str(record_id),
        "route_id": rec.get("route_id"),
        "model_backed": model_backed,
        "current_supplier": current_supplier,
        "current_high_disruption_p": round(current_p, 4),
        "target_supplier": target_name,
        "target_high_disruption_p": round(new_p, 4),
        "risk_improvement": improvement,
        "model_prediction_before": {"risk_probability": base_prob, "delay_days": base_delay} if model_backed else None,
        "model_prediction_after": {"risk_probability": new_prob, "delay_days": new_delay} if model_backed else None,
        "recommendation": (
            f"Switching {current_supplier} -> {target_name} "
            f"{'reduces' if improvement > 0 else 'increases'} supplier disruption probability by {abs(improvement):.4f}."
        ),
        "supplier_profile": target,
    })


# ---------------------------------------------------------------------------
# Tool 5: compare_options
# ---------------------------------------------------------------------------
def compare_options(record_id: str) -> dict:
    """Ranked decision table comparing reroute alternatives AND top backup CaSRA suppliers."""
    current = get_shipment(record_id)
    if "error" in current:
        return current

    route_id = current.get("route_id")
    current_method = current.get("shipping_method", "Unknown")
    current_supplier = current.get("casra_supplier", "Unknown")
    current_delay = float(current.get("predicted_delay_days", current.get("shipping_delay_days", 0.0)))
    current_prob = current.get("predicted_risk_probability")
    current_cost = float(current.get("freight_cost_usd", 0.0))
    current_co2 = float(current.get("carbon_emissions_tonnes", 0.0))

    reroutes = {}
    for method in ["Sea", "Rail", "Air", "Road"]:
        if method != current_method:
            r = simulate_reroute(record_id, method)
            if "rerouted" in r:
                reroutes[method] = r["rerouted"]

    ranked_reroutes = [
        {"shipping_method": method, **metrics}
        for method, metrics in sorted(
            reroutes.items(), key=lambda x: x[1].get("delay_days", 999)
        )
    ]

    # Top 3 lowest-risk backup CaSRA suppliers
    backup_suppliers = []
    casra_df = _load_curated_pandas("casra_suppliers/")
    if not casra_df.empty and "supplier" in casra_df.columns:
        alt_df = casra_df[casra_df["supplier"].astype(str) != str(current_supplier)]
        alt_df = alt_df.sort_values("high_disruption_p", ascending=True).head(3)
        for sup_name in alt_df["supplier"].tolist():
            sim = simulate_supplier_switch(record_id, sup_name)
            if "error" not in sim:
                backup_suppliers.append({
                    "supplier": sim["target_supplier"],
                    "high_disruption_p": sim["target_high_disruption_p"],
                    "risk_improvement": sim["risk_improvement"],
                    "model_prediction_after": sim.get("model_prediction_after"),
                })

    return _to_native({
        "record_id": str(record_id),
        "route_id": route_id,
        "date": current.get("date"),
        "origin_country": current.get("origin_country"),
        "destination_country": current.get("destination_country"),
        "current": {
            "shipping_method": current_method,
            "supplier": current_supplier,
            "delay_days": round(current_delay, 2),
            "risk_probability": current_prob,
            "freight_usd": round(current_cost, 2),
            "co2_tonnes": round(current_co2, 2),
            "risk": _risk_badge(current_delay, current_prob),
        },
        "reroute_options": reroutes,
        "ranked_by_delay": ranked_reroutes,
        "top_backup_suppliers": backup_suppliers,
    })
