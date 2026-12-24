"""
producer.py — Chronological replay of held-out 2025-2026 events into Kafka topic shipments_raw.

Run:
    python src/streaming/producer.py
"""
import io
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (  # noqa: E402
    AWS_ACCESS_KEY_ID,
    AWS_REGION,
    AWS_SECRET_ACCESS_KEY,
    KAFKA_BOOTSTRAP_SERVERS,
    KAFKA_TOPIC_RAW,
    REPLAY_END_DATE,
    REPLAY_START_DATE,
    S3_BUCKET,
    S3_CURATED_DATA_PREFIX,
)

import boto3
import pandas as pd
import pyarrow.parquet as pq
from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable

SECONDS_PER_EVENT = float(os.getenv("SECONDS_PER_EVENT", "1.5"))
LOOP_REPLAY = os.getenv("LOOP_REPLAY", "true").strip().lower() in ("1", "true", "yes")


def load_replay_df_from_s3() -> pd.DataFrame:
    """Read curated replay parquet from S3 via boto3 -> pandas."""
    s3 = boto3.client(
        "s3",
        region_name=AWS_REGION,
        aws_access_key_id=AWS_ACCESS_KEY_ID or None,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY or None,
    )
    paginator = s3.get_paginator("list_objects_v2")
    frames = []
    for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=f"{S3_CURATED_DATA_PREFIX}/replay/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith(".parquet"):
                resp = s3.get_object(Bucket=S3_BUCKET, Key=key)
                table = pq.read_table(io.BytesIO(resp["Body"].read()))
                frames.append(table.to_pandas())
    if not frames:
        raise RuntimeError(f"No replay parquet found in s3://{S3_BUCKET}/{S3_CURATED_DATA_PREFIX}/replay/")
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df["date"] >= REPLAY_START_DATE) & (df["date"] <= REPLAY_END_DATE)]
    return df.sort_values(["date", "route_id"]).reset_index(drop=True)


def connect_producer(retries: int = 20, delay: float = 3.0) -> KafkaProducer:
    for attempt in range(1, retries + 1):
        try:
            return KafkaProducer(
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
                key_serializer=lambda k: str(k).encode("utf-8") if k else None,
            )
        except NoBrokersAvailable:
            print(f"[PRODUCER] Waiting for Kafka ({KAFKA_BOOTSTRAP_SERVERS}) attempt {attempt}/{retries}...")
            time.sleep(delay)
    raise RuntimeError(f"Could not connect to Kafka at {KAFKA_BOOTSTRAP_SERVERS}")


def main() -> int:
    df = load_replay_df_from_s3()
    print(f"[PRODUCER] Loaded {len(df)} replay events from s3://{S3_BUCKET}/{S3_CURATED_DATA_PREFIX}/replay/")

    producer = connect_producer()
    sent = 0
    cycle = 0

    try:
        while True:
            cycle += 1
            for _, row in df.iterrows():
                record = row.to_dict()
                record["date"] = pd.Timestamp(record["date"]).strftime("%Y-%m-%d")
                record["ingested_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                key = f"{record.get('route_id', '')}-{record.get('date', '')}"
                producer.send(KAFKA_TOPIC_RAW, key=key, value=record)
                sent += 1
                if sent % 50 == 0:
                    producer.flush()
                    print(f"[PRODUCER] Cycle {cycle} — sent {sent} events to '{KAFKA_TOPIC_RAW}'...")
                time.sleep(SECONDS_PER_EVENT)

            producer.flush()
            if not LOOP_REPLAY:
                break
            print(f"[PRODUCER] Completed replay cycle {cycle}; restarting continuous replay...")
    finally:
        producer.flush()
        producer.close()

    print(f"[PRODUCER] Done. Sent {sent} events to topic '{KAFKA_TOPIC_RAW}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
