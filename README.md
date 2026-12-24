# ResilientAI — Agentic Supply Chain Disruption Prediction & Mitigation

ResilientAI is an end-to-end, agentic AI supply chain resilience platform. It ingests
multi-source supply chain data, engineers features with strict data-leakage guardrails,
trains & compares PySpark MLlib models, scores held-out events in real time via
Spark Structured Streaming + Kafka, and exposes everything through a Streamlit
dashboard backed by a Google Gemini agentic copilot with 5 grounded ML tools.

## Project layout

```
ResilientAI-SupplyChain-With-AgenticAI/
├── .env                          # Environment variables (secrets — gitignored)
├── .env.example                  # Template for new contributors
├── .gitignore
├── docker-compose.yml            # Kafka, Kafka UI, Airflow, Spark streaming, producer, dashboard
├── docker/spark-airflow.Dockerfile # Single image: Python 3.11 + Java 17 + PySpark 3.5.3
├── requirements.txt              # Python dependencies
├── README.md
├── data/                         # Local source CSVs (gitignored)
│   ├── global-supply-chain-disruption/
│   │   ├── weekly_route_operations.csv
│   │   ├── trade_routes.csv
│   │   ├── country_metadata.csv
│   │   ├── commodity_market.csv
│   │   ├── geopolitical_events.csv
│   │   └── weekly_timeline.csv
│   └── CaSRA/
│       └── Suppier_Disruption_LogTable_Coded.csv
├── src/
│   ├── config.py                 # Central configuration (reads .env)
│   ├── schema.py                 # Column schema + data-leakage guardrails
│   ├── agents/
│   │   ├── assistant.py          # Gemini agentic copilot + offline fallback
│   │   └── tools.py              # 5 grounded ML tools (get_shipment, list_high_risk, …)
│   ├── batch/
│   │   ├── upload_raw.py         # Push local CSVs to S3 (s3://bucket/raw/)
│   │   ├── prepare.py            # PySpark ETL: join + feature eng + chronological split → S3 curated/
│   │   └── train.py              # PySpark MLlib: train/compare models → S3 models/
│   ├── dashboard/
│   │   └── app.py                # Streamlit UI: Risk Monitor, Analytics, AI Copilot
│   └── streaming/
│       ├── producer.py           # Chronological replay of held-out events into Kafka
│       └── stream_score.py       # Spark Structured Streaming: score → Kafka shipments_risk
├── airflow/
│   └── dags/
│       └── supply_chain_batch.py # Airflow DAG: upload_raw → prepare → train
├── tests/
│   └── test_pipeline.py          # Unit tests: schema, leakage guardrails, tool shapes
└── docs/
    └── DATA_SCHEMA.md            # Verified column mappings, joins, leakage rules, splits
```

## Data-leakage guardrails (STRICT)

The following columns are **never** allowed as model inputs:

- `route_status` — deterministic bucket of `shipping_delay_days`
- `shipping_delay_days` — the regression target itself
- `will_be_disrupted` / `shipping_delay_days` — targets

These are enforced in `src/schema.py` (`FORBIDDEN_LEAKAGE_COLUMNS`, `ALL_FORBIDDEN`,
`assert_no_leakage`) and asserted in `tests/test_pipeline.py`.

## Configuration

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

Key variables:

| Variable | Purpose | Example |
|---|---|---|
| `AWS_REGION` | AWS region | `ap-south-1` |
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` | S3 credentials | — |
| `S3_BUCKET` | S3 bucket name | `resilientai-vs-s3bucket` |
| `GEMINI_API_KEY` | Google Gemini API key | — |
| `KAFKA_BOOTSTRAP_SERVER` | Kafka bootstrap | `kafka:9092` (inside compose) |
| `STREAMLIT_PORT` | Dashboard port | `8501` |

## Quick start (Docker Compose)

1. Place your source CSVs under `data/global-supply-chain-disruption/` and
   `data/CaSRA/` (see `docs/DATA_SCHEMA.md` for expected file names/columns).
2. Make sure `.env` is populated.
3. Build and start the stack:

```bash
docker compose up --build
```

Services:

| Service | Port | Purpose |
|---|---|---|
| Kafka | 9092 | Event bus (KRaft mode) |
| Kafka UI | 8081 | Browse Kafka topics |
| Airflow | 8080 | Orchestrate the batch pipeline |
| Spark streaming | — | Consume `shipments_raw`, score, publish `shipments_risk` |
| Producer | — | Replay held-out 2025–2026 events into Kafka |
| Dashboard | 8501 | Streamlit UI (Risk Monitor, Analytics, AI Copilot) |

4. Run the batch pipeline from the Airflow UI (`http://localhost:8080`,
   admin / admin) — DAG `supply_chain_batch`:
   - `upload_raw_to_s3` → `prepare_curated` → `train_mllib_models`

   Or run the steps manually inside the container:

```bash
python src/batch/upload_raw.py
python src/batch/prepare.py
python src/batch/train.py
```

5. Start the streaming replay + scoring (via docker compose services already running),
   then open the dashboard at `http://localhost:8501`.

## Running tests

```bash
pip install pytest
pytest tests/
```

Tests cover: leakage-column guardrails, forbidden-set integrity, `assert_no_leakage`
raise/pass behavior, and agent-tool callable shapes (offline-safe when no S3 data).

## Key design decisions

- **Chronological split**: Train on 2015-01-04 → 2024-12-29; held-out live replay on
  2025-01-05 → 2026-12-27 — no future leakage.
- **Dual targets**: Classification `will_be_disrupted` (delay ≥ 8 days) and regression
  `shipping_delay_days`.
- **Streaming**: Spark Structured Streaming consumes `shipments_raw`, does a
  stream-static join with the CaSRA supplier profile, applies the saved winning
  PipelineModel, and publishes risk scores to `shipments_risk`.
- **Agentic copilot**: Google Gemini tool-calling over 5 model-backed ML tools with tool-call traces and a rule-based offline fallback when the API is unavailable.
- **Live world feeds**: Real-time disruption intelligence combining Kafka `shipments_risk` predictions with free GDELT news, GDACS disaster alerts, and Open-Meteo port weather risk.
- **12-week forecasting**: Holt-Winters damped-trend seasonal delay forecasting with 80% confidence intervals (`src/analytics/forecast.py`).
- **EDA notebook**: Full exploratory data analysis and leakage proof in `notebooks/eda.ipynb`.

## Hosting Publicly on AWS EC2

1. Launch an **Ubuntu 22.04 / 24.04 EC2 instance** (`t3.large` or `t3.xlarge` recommended for Airflow + Spark + Kafka + Streamlit, 30 GB EBS).
2. Configure the EC2 **Security Group** inbound rules:
   - `22` (SSH — your IP only)
   - `8501` (Streamlit public dashboard — `0.0.0.0/0`, or proxy via Nginx on `80`/`443`)
   - `8080` (Airflow UI — restrict to your IP)
   - `8081` (Kafka UI — restrict to your IP)
3. Install Docker & Docker Compose on the EC2 instance, clone this repo, copy `.env.example` to `.env`, fill in your AWS S3 and Gemini keys, and start the stack:

```bash
docker compose up -d --build
```

4. Trigger the `supply_chain_batch` DAG in Airflow (`http://<EC2_PUBLIC_IP>:8080`) or run the batch pipeline once inside the Airflow container:

```bash
docker exec resilientai_airflow python /app/src/batch/upload_raw.py
docker exec resilientai_airflow python /app/src/batch/prepare.py --engine spark
docker exec resilientai_airflow python /app/src/batch/train.py --engine spark
```

5. Open your public dashboard at `http://<EC2_PUBLIC_IP>:8501` (or put Nginx + Let's Encrypt HTTPS in front of `127.0.0.1:8501` with WebSocket upgrade headers enabled for Streamlit).

## License

Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE) for details.
