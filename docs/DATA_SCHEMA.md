# Data Schema & Design Rules — ResilientSupply AI

This document captures the verified column mappings, data-leakage guardrails,
and join assumptions derived from the actual CSVs in this workspace.

## 1. Source tables

### weekly_route_operations.csv  (fact table, 31,300 rows, 2015-01-04 → 2026-12-27)
| Column | Type | Notes |
|--------|------|-------|
| date | date | Weekly grain |
| route_id | string | Join key to trade_routes |
| trade_volume_tonnes | float | Feature |
| shipping_delay_days | float | TARGET (regression) — LEAKAGE if used as input |
| freight_cost_usd | float | Feature |
| container_availability_index | float | Feature |
| port_congestion_index | float | Feature |
| fuel_cost_index | float | Feature |
| commodity_price_index | float | Feature |
| weather_disruption_score | float | Feature |
| geopolitical_risk_score | float | Feature |
| route_status | string | LEAKAGE — deterministic bucket of shipping_delay_days |
| carbon_emissions_tonnes | float | Feature |

### trade_routes.csv (50 rows)
| Column | Type | Notes |
|--------|------|-------|
| route_id | string | Join key |
| origin_country | string | Join key to country_metadata |
| destination_country | string | Join key to country_metadata |
| distance_km | float | Feature |
| shipping_method | string | Rail / Sea / Air / Road |
| trade_route_type | string | 5 sectors |
| estimated_transit_days | float | Feature |

### country_metadata.csv (10 rows)
| Column | Type | Notes |
|--------|------|-------|
| country | string | Join key |
| region | string | Feature |
| port_capacity_index | float | Feature |
| logistics_performance_index | float | Feature |
| trade_dependency_score | float | Feature |
| gdp_per_capita | float | Feature |

### commodity_market.csv (626 rows, weekly)
| Column | Type | Notes |
|--------|------|-------|
| date | date | Join key |
| oil_price | float | Feature |
| natural_gas_price | float | Feature |
| steel_price | float | Feature |
| wheat_price | float | Feature |
| copper_price | float | Feature |
| commodity_stress_index | float | Feature |

### geopolitical_events.csv (10,003 rows)
| Column | Type | Notes |
|--------|------|-------|
| date | date | Aggregate by (week, affected_region) |
| event_type | string | Feature |
| severity | float | Feature |
| affected_region | string | Join key |
| duration_days | float | Feature |
| risk_increase | float | Feature |

### CaSRA supplier log (Suppier_Disruption_LogTable_Coded.csv, 600 daily rows, 2025-01-01 → 2025-03-01)
| Column | Type | Notes |
|--------|------|-------|
| date | date | Daily grain |
| supplier | string | 9 coded suppliers |
| kg_score | float | Feature |
| Em_Score | float | Feature |
| twitter_alert | int | Feature |
| weather_risk | int | Feature |
| economic_risk | int | Feature |
| geo_risk | int | Feature |
| tech_risk | int | Feature |
| downtime_hours | float | Feature |
| high_disruption_p | float | Feature |

## 2. Join assumptions (verified)

- `weekly_route_operations.route_id` → `trade_routes.route_id`
- `trade_routes.origin_country` / `destination_country` → `country_metadata.country`
- `weekly_route_operations.date` → `commodity_market.date`
- `geopolitical_events` aggregated to weekly grain per `affected_region`, then joined by region/date.
- CaSRA has **no native supplier_id shared with routes**. A deterministic mapping (`casra_suppliers.parquet`) associates route sectors → CaSRA supplier profiles for stream-static enrichment.

## 3. Data-leakage guardrails (STRICT — do not violate)

The following columns must be **excluded from all model input features**:
- `route_status` — deterministic bucket of `shipping_delay_days` (Normal <5 / Delayed 5–11.99 / Disrupted ≥12)
- `shipping_delay_days` — regression target itself

Both are dropped in `src/schema.py` (`FORBIDDEN_LEAKAGE_COLUMNS`) and asserted in tests.

## 4. Chronological split (no future leakage)

| Split | Date range | Purpose |
|-------|------------|---------|
| Train + Validation | 2015-01-04 → 2024-12-29 (~83%) | Model training & tuning |
| Held-out live replay | 2025-01-05 → 2026-12-27 (~17%) | Kafka streaming replay & scoring |

Train split aligns chronologically with CaSRA's 2025 window for enrichment.

## 5. Dual targets

| Target | Definition | Metric |
|--------|------------|--------|
| Classification `will_be_disrupted` | `shipping_delay_days >= 8.0` (~30% high-risk) | ROC-AUC, F1, PR-AUC |
| Regression `shipping_delay_days` | Continuous delay in days | RMSE, MAE |

## 6. S3 prefixes

- `s3://<bucket>/raw/` — source CSVs (uploaded by `src/batch/upload_raw.py`)
- `s3://<bucket>/curated/` — joined Parquet + `casra_suppliers.parquet`
- `s3://<bucket>/models/` — saved PySpark `PipelineModel` + `metrics.json`
