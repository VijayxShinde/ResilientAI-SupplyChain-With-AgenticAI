"""
config.py — Central configuration for ResilientAI Supply Chain.

Reads from environment variables (.env) with sensible defaults so the project
can run locally (docker-compose) or on AWS EC2 without code changes.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env file automatically so os.getenv() picks up values
load_dotenv()


def _get(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


def _get_int(key: str, default: int = 0) -> int:
    try:
        return int(os.getenv(key, default))
    except (TypeError, ValueError):
        return default


def _get_float(key: str, default: float = 0.0) -> float:
    try:
        return float(os.getenv(key, default))
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]          # project root
SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "data"
SOURCE_GLOBAL_DIR = DATA_DIR / "global-supply-chain-disruption"
SOURCE_CASRA_DIR = DATA_DIR / "CaSRA"

# ---------------------------------------------------------------------------
# AWS / S3
# ---------------------------------------------------------------------------
AWS_REGION = _get("AWS_REGION", "ap-south-1")
AWS_ACCESS_KEY_ID = _get("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = _get("AWS_SECRET_ACCESS_KEY")
S3_BUCKET = _get("S3_BUCKET", "resilientai-vs-s3bucket")

S3_RAW_DATA_PREFIX = _get("S3_RAW_DATA_PREFIX", "raw")
S3_CURATED_DATA_PREFIX = _get("S3_CURATED_DATA_PREFIX", "curated")
S3_MODELS_PREFIX = _get("S3_MODELS_PREFIX", "models")

S3_RAW_URI = f"s3a://{S3_BUCKET}/{S3_RAW_DATA_PREFIX}"
S3_CURATED_URI = f"s3a://{S3_BUCKET}/{S3_CURATED_DATA_PREFIX}"
S3_MODELS_URI = f"s3a://{S3_BUCKET}/{S3_MODELS_PREFIX}"

# ---------------------------------------------------------------------------
# LLM (Google Gemini)
# ---------------------------------------------------------------------------
GEMINI_API_KEY = _get("GEMINI_API_KEY")
GEMINI_MODEL = _get("GEMINI_MODEL", "gemini-3.5-flash-lite")

# ---------------------------------------------------------------------------
# Kafka
# ---------------------------------------------------------------------------
KAFKA_BOOTSTRAP_SERVERS = _get("KAFKA_BOOTSTRAP_SERVERS") or _get("KAFKA_BOOTSTRAP_SERVER", "kafka:9092")
KAFKA_TOPIC_RAW = "shipments_raw"
KAFKA_TOPIC_RISK = "shipments_risk"

# ---------------------------------------------------------------------------
# Ports
# ---------------------------------------------------------------------------
AIRFLOW_PORT = _get_int("AIRFLOW_PORT", 8080)
KAFKA_UI_PORT = _get_int("KAFKA_UI_PORT", 8081)
STREAMLIT_PORT = _get_int("STREAMLIT_PORT", 8501)

# ---------------------------------------------------------------------------
# Airflow
# ---------------------------------------------------------------------------
AIRFLOW_UID = _get_int("AIRFLOW_UID", 50000)

# ---------------------------------------------------------------------------
# Local data dir (container mount point)
# ---------------------------------------------------------------------------
LOCAL_DATA_DIR = _get("LOCAL_DATA_DIR", "/data")

# ---------------------------------------------------------------------------
# ML thresholds
# ---------------------------------------------------------------------------
DISRUPTION_DELAY_THRESHOLD = _get_float("DISRUPTION_DELAY_THRESHOLD", 0.8)
SEVERE_DELAY_THRESHOLD = _get_float("SEVERE_DELAY_THRESHOLD", 12.0)
DISRUPTION_DELAY_DAYS = 8.0   # classification threshold: will_be_disrupted if delay >= 8 days

# ---------------------------------------------------------------------------
# Chronological split dates (no future leakage)
# ---------------------------------------------------------------------------
TRAIN_END_DATE = "2024-12-29"
REPLAY_START_DATE = "2025-01-05"
REPLAY_END_DATE = "2026-12-27"
