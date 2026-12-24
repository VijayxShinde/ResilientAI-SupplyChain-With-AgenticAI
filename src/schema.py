"""
schema.py — Verified data schema, column mappings and data-leakage guardrails.

Defines the canonical column sets used across ETL, training, streaming and the
agentic copilot. Enforces a strict no-leakage rule: route_status and
shipping_delay_days (plus the targets) may never appear as model inputs.

See docs/DATA_SCHEMA.md for the full column reference and join assumptions.
"""
from typing import List, Set

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
CLASSIFICATION_TARGET = "will_be_disrupted"   # shipping_delay_days >= 8.0
REGRESSION_TARGET = "shipping_delay_days"     # continuous delay in days

# ---------------------------------------------------------------------------
# Key & metadata columns (retained in curated data, excluded from ML features)
# ---------------------------------------------------------------------------
KEY_COLUMNS = ["date", "route_id"]
METADATA_COLUMNS = ["casra_supplier", "origin_country", "destination_country"]

# ---------------------------------------------------------------------------
# Data-leakage guardrails (STRICT)
# ---------------------------------------------------------------------------
# route_status is a deterministic bucket of shipping_delay_days, and
# shipping_delay_days is the regression target itself. Neither may be a feature.
FORBIDDEN_LEAKAGE_COLUMNS: Set[str] = {"route_status", "shipping_delay_days"}

# All columns that must never be model inputs (leakage columns + targets).
ALL_FORBIDDEN: Set[str] = FORBIDDEN_LEAKAGE_COLUMNS | {CLASSIFICATION_TARGET, REGRESSION_TARGET}


def assert_no_leakage(columns: List[str]) -> None:
    """Raise ValueError if any of `columns` is a forbidden (leakage/target) column."""
    leaked = set(columns) & ALL_FORBIDDEN
    if leaked:
        raise ValueError(
            f"DATA LEAKAGE DETECTED: forbidden columns present in features: {sorted(leaked)}"
        )


# ---------------------------------------------------------------------------
# Feature groups (all non-leakage, non-target, non-key columns)
# ---------------------------------------------------------------------------

# From weekly_route_operations.csv (fact table)
ROUTE_FEATURES: List[str] = [
    "trade_volume_tonnes",
    "freight_cost_usd",
    "container_availability_index",
    "port_congestion_index",
    "fuel_cost_index",
    "commodity_price_index",
    "weather_disruption_score",
    "geopolitical_risk_score",
    "carbon_emissions_tonnes",
]

# Categorical features (string indexed / one-hot encoded in ML pipelines)
CATEGORICAL_FEATURES: List[str] = [
    "shipping_method",
    "trade_route_type",
    "origin_region",
    "dest_region",
]

# From trade_routes.csv (route-static)
ROUTE_STATIC_FEATURES: List[str] = [
    "distance_km",
    "estimated_transit_days",
]

# From country_metadata.csv (origin side — region is already in CATEGORICAL_FEATURES)
ORIGIN_COUNTRY_FEATURES: List[str] = [
    "origin_port_capacity_index",
    "origin_logistics_performance_index",
    "origin_trade_dependency_score",
    "origin_gdp_per_capita",
]

# From country_metadata.csv (destination side — region is already in CATEGORICAL_FEATURES)
DEST_COUNTRY_FEATURES: List[str] = [
    "dest_port_capacity_index",
    "dest_logistics_performance_index",
    "dest_trade_dependency_score",
    "dest_gdp_per_capita",
]

# From commodity_market.csv (joined by date)
COMMODITY_FEATURES: List[str] = [
    "oil_price",
    "natural_gas_price",
    "steel_price",
    "wheat_price",
    "copper_price",
    "commodity_stress_index",
]

# From geopolitical_events.csv (weekly aggregate per affected region)
GEOPOLITICAL_FEATURES: List[str] = [
    "geo_event_count",
    "geo_max_severity",
    "geo_total_risk_increase",
    "geo_avg_duration_days",
]

# From CaSRA supplier profile (stream-static enrichment)
CASRA_SUPPLIER_FEATURES: List[str] = [
    "kg_score",
    "Em_Score",
    "twitter_alert",
    "weather_risk",
    "economic_risk",
    "geo_risk",
    "tech_risk",
    "downtime_hours",
    "high_disruption_p",
]

# Rolling window features (engineered per route in prepare.py)
ROLLING_FEATURES: List[str] = [
    "delay_roll_mean_5w",
    "delay_roll_std_5w",
]

# ---------------------------------------------------------------------------
# Complete feature list (everything the model may consume)
# ---------------------------------------------------------------------------
ALL_FEATURES: List[str] = (
    ROUTE_FEATURES
    + CATEGORICAL_FEATURES
    + ROUTE_STATIC_FEATURES
    + ORIGIN_COUNTRY_FEATURES
    + DEST_COUNTRY_FEATURES
    + COMMODITY_FEATURES
    + GEOPOLITICAL_FEATURES
    + CASRA_SUPPLIER_FEATURES
    + ROLLING_FEATURES
)
