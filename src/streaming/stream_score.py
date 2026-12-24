"""
stream_score.py — Real-time Kafka risk scorer (Spark Structured Streaming primary + Python fallback).

Consumes shipment telemetry from Kafka topic `shipments_raw`, enriches with CaSRA supplier
profiles, scores each shipment with BOTH trained models (classification risk probability +
regression predicted delay days), assigns severity (CRITICAL / HIGH / MEDIUM / LOW), and
publishes predictions to Kafka topic `shipments_risk`.

Run:
    python src/streaming/stream_score.py                  # auto (Spark if MLlib models exist, else Python)
    python src/streaming/stream_score.py --engine spark   # force Spark Structured Streaming
    python src/streaming/stream_score.py --engine python  # force lightweight Python Kafka scorer
"""
import argparse
import io
import json
import os
import pickle
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (  # noqa: E402
    AWS_ACCESS_KEY_ID,
    AWS_REGION,
    AWS_SECRET_ACCESS_KEY,
    DISRUPTION_DELAY_DAYS,
    KAFKA_BOOTSTRAP_SERVERS,
    KAFKA_TOPIC_RAW,
    KAFKA_TOPIC_RISK,
    S3_BUCKET,
    S3_CURATED_DATA_PREFIX,
    S3_CURATED_URI,
    S3_MODELS_PREFIX,
    S3_MODELS_URI,
    SEVERE_DELAY_THRESHOLD,
)
from schema import (  # noqa: E402
    ALL_FEATURES,
    CASRA_SUPPLIER_FEATURES,
    CATEGORICAL_FEATURES,
    KEY_COLUMNS,
    METADATA_COLUMNS,
)

import boto3


def classify_risk_level(prob: float | None, pred_delay: float | None = None) -> str:
    if pred_delay is not None and pred_delay >= SEVERE_DELAY_THRESHOLD:
        return "CRITICAL"
    if prob is None:
        return "UNKNOWN"
    if prob >= 0.75 or (pred_delay is not None and pred_delay >= DISRUPTION_DELAY_DAYS):
        return "HIGH"
    if prob >= 0.45:
        return "MEDIUM"
    return "LOW"


def _s3():
    return boto3.client(
        "s3",
        region_name=AWS_REGION,
        aws_access_key_id=AWS_ACCESS_KEY_ID or None,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY or None,
    )


def _spark_mllib_ready() -> bool:
    if os.name == "nt" and not os.getenv("HADOOP_HOME"):
        return False
    try:
        import pyspark  # noqa: F401
        resp = _s3().list_objects_v2(
            Bucket=S3_BUCKET, Prefix=f"{S3_MODELS_PREFIX}/classifier_pipeline/metadata/", MaxKeys=1
        )
        return bool(resp.get("Contents"))
    except Exception:
        return False


def run_spark_streaming() -> int:
    """Spark Structured Streaming: Kafka -> stream-static CaSRA join -> MLlib models -> Kafka."""
    from pyspark.ml import PipelineModel
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType, StringType, StructField, StructType

    spark = (
        SparkSession.builder
        .appName("ResilientSupply-StreamScore")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config("spark.hadoop.fs.s3a.aws.credentials.provider",
                "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider")
        .config("spark.streaming.stopGracefullyOnShutdown", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    hconf = spark._jsc.hadoopConfiguration()
    hconf.set("fs.s3a.access.key", AWS_ACCESS_KEY_ID)
    hconf.set("fs.s3a.secret.key", AWS_SECRET_ACCESS_KEY)
    hconf.set("fs.s3a.endpoint", f"s3.{AWS_REGION}.amazonaws.com")

    casra_profile = spark.read.parquet(f"{S3_CURATED_URI}/casra_suppliers/")
    clf_model = PipelineModel.load(f"{S3_MODELS_URI}/classifier_pipeline")
    reg_model = PipelineModel.load(f"{S3_MODELS_URI}/regressor_pipeline")

    # Build clean, duplicate-free schema for incoming JSON messages
    feature_cols = list(dict.fromkeys(ALL_FEATURES))
    string_cols = set(KEY_COLUMNS + METADATA_COLUMNS + CATEGORICAL_FEATURES + ["ingested_at"])
    casra_set = set(CASRA_SUPPLIER_FEATURES)
    numeric_cols = [c for c in feature_cols if c not in string_cols and c not in casra_set]

    schema_fields = [StructField(c, StringType(), True) for c in sorted(string_cols)]
    schema_fields += [StructField(c, DoubleType(), True) for c in numeric_cols]
    json_schema = StructType(schema_fields)

    raw_stream = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP_SERVERS)
        .option("subscribe", KAFKA_TOPIC_RAW)
        .option("startingOffsets", "latest")
        .option("failOnDataLoss", "false")
        .load()
    )

    events = (
        raw_stream
        .select(F.from_json(F.col("value").cast("string"), json_schema).alias("data"))
        .select("data.*")
    )

    # Stream-static join with CaSRA supplier profile using deterministic CRC32 mapping
    suppliers = [r[0] for r in casra_profile.select("supplier").orderBy("supplier").collect()]
    supplier_arr = F.array(*[F.lit(s) for s in suppliers])
    events = events.withColumn(
        "casra_supplier",
        F.coalesce(
            F.col("casra_supplier"),
            F.element_at(supplier_arr, (F.crc32(F.col("route_id")) % len(suppliers)).cast("int") + 1),
        ),
    )
    events = events.join(
        casra_profile.withColumnRenamed("supplier", "_casra_join_key"),
        events.casra_supplier == F.col("_casra_join_key"),
        how="left",
    ).drop("_casra_join_key")

    # Score with Classifier + Regressor MLlib pipelines
    get_prob = F.udf(lambda v: float(v[1]) if v is not None else 0.0, DoubleType())
    risk_udf = F.udf(classify_risk_level, StringType())

    scored = clf_model.transform(events)
    scored = scored.withColumn("risk_probability", F.round(get_prob(F.col("probability")), 4))
    scored = scored.withColumn("will_be_disrupted_pred", F.col("prediction").cast("int"))
    # Drop classifier intermediate columns before running regressor
    drop_cols = [c for c in ("features", "rawPrediction", "probability", "prediction") if c in scored.columns]
    drop_cols += [c for c in scored.columns if c.endswith("_idx") or c.endswith("_ohe")]
    scored = reg_model.transform(scored.drop(*drop_cols))
    scored = scored.withColumn("predicted_delay_days", F.round(F.col("prediction").cast(DoubleType()), 2))
    scored = scored.withColumn("risk_level", risk_udf(F.col("risk_probability"), F.col("predicted_delay_days")))

    out_struct = F.struct(
        F.col("date").cast("string").alias("date"),
        F.col("route_id"),
        F.col("origin_country"),
        F.col("destination_country"),
        F.col("origin_region"),
        F.col("trade_route_type"),
        F.col("shipping_method"),
        F.col("casra_supplier").alias("supplier"),
        F.col("freight_cost_usd"),
        F.col("carbon_emissions_tonnes"),
        F.col("geopolitical_risk_score"),
        F.col("weather_disruption_score"),
        F.col("risk_probability"),
        F.col("will_be_disrupted_pred"),
        F.col("predicted_delay_days"),
        F.col("risk_level"),
        F.current_timestamp().cast("string").alias("scored_at"),
    )
    output = scored.select(F.col("route_id").alias("key"), F.to_json(out_struct).alias("value"))

    query = (
        output.writeStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP_SERVERS)
        .option("topic", KAFKA_TOPIC_RISK)
        .option("checkpointLocation", "/tmp/checkpoints/stream_score")
        .outputMode("append")
        .start()
    )
    print(f"[SPARK STREAM] Scoring '{KAFKA_TOPIC_RAW}' -> '{KAFKA_TOPIC_RISK}'...")
    query.awaitTermination()
    return 0


def run_python_streaming() -> int:
    """Lightweight Kafka consumer/producer using the trained scikit-learn pipelines from S3."""
    import pandas as pd
    import pyarrow.parquet as pq
    from kafka import KafkaConsumer, KafkaProducer
    from kafka.errors import NoBrokersAvailable

    s3 = _s3()
    clf_model = pickle.loads(s3.get_object(Bucket=S3_BUCKET, Key=f"{S3_MODELS_PREFIX}/classifier_pipeline.pkl")["Body"].read())
    reg_model = pickle.loads(s3.get_object(Bucket=S3_BUCKET, Key=f"{S3_MODELS_PREFIX}/regressor_pipeline.pkl")["Body"].read())

    # Load CaSRA profile for enrichment
    casra_frames = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=S3_BUCKET, Prefix=f"{S3_CURATED_DATA_PREFIX}/casra_suppliers/"):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".parquet"):
                casra_frames.append(pq.read_table(io.BytesIO(s3.get_object(Bucket=S3_BUCKET, Key=obj["Key"])["Body"].read())).to_pandas())
    casra_df = pd.concat(casra_frames, ignore_index=True).sort_values("supplier") if casra_frames else pd.DataFrame()
    suppliers = casra_df["supplier"].tolist() if not casra_df.empty else []
    casra_map = {row["supplier"]: row.to_dict() for _, row in casra_df.iterrows()} if not casra_df.empty else {}

    feature_cols = list(dict.fromkeys(ALL_FEATURES))

    consumer = producer = None
    for attempt in range(1, 21):
        try:
            consumer = KafkaConsumer(
                KAFKA_TOPIC_RAW,
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                auto_offset_reset="latest",
                group_id="resilientai-stream-scorer",
                value_deserializer=lambda b: json.loads(b.decode("utf-8")),
            )
            producer = KafkaProducer(
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
                key_serializer=lambda k: str(k).encode("utf-8") if k else None,
            )
            break
        except NoBrokersAvailable:
            print(f"[STREAM SCORER] Waiting for Kafka ({KAFKA_BOOTSTRAP_SERVERS}) attempt {attempt}/20...")
            time.sleep(3.0)

    if consumer is None or producer is None:
        raise RuntimeError(f"Could not connect to Kafka at {KAFKA_BOOTSTRAP_SERVERS}")

    print(f"[PYTHON STREAM] Scoring '{KAFKA_TOPIC_RAW}' -> '{KAFKA_TOPIC_RISK}'...")
    count = 0
    try:
        for msg in consumer:
            rec = msg.value
            rid = str(rec.get("route_id", "UNKNOWN"))
            supplier = rec.get("casra_supplier")
            if not supplier and suppliers:
                supplier = suppliers[zlib.crc32(rid.encode("utf-8")) % len(suppliers)]
            if supplier in casra_map:
                for k, v in casra_map[supplier].items():
                    if k != "supplier" and k not in rec:
                        rec[k] = v

            row_df = pd.DataFrame([{c: rec.get(c) for c in feature_cols}])
            risk_prob = round(float(clf_model.predict_proba(row_df)[0][1]), 4)
            pred_delay = round(float(reg_model.predict(row_df)[0]), 2)
            risk_lvl = classify_risk_level(risk_prob, pred_delay)

            scored_event = {
                "date": rec.get("date"),
                "route_id": rid,
                "origin_country": rec.get("origin_country"),
                "destination_country": rec.get("destination_country"),
                "origin_region": rec.get("origin_region"),
                "trade_route_type": rec.get("trade_route_type"),
                "shipping_method": rec.get("shipping_method"),
                "supplier": supplier or "Unknown",
                "freight_cost_usd": rec.get("freight_cost_usd"),
                "carbon_emissions_tonnes": rec.get("carbon_emissions_tonnes"),
                "geopolitical_risk_score": rec.get("geopolitical_risk_score"),
                "weather_disruption_score": rec.get("weather_disruption_score"),
                "risk_probability": risk_prob,
                "will_be_disrupted_pred": int(risk_prob >= 0.5),
                "predicted_delay_days": pred_delay,
                "risk_level": risk_lvl,
                "scored_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            producer.send(KAFKA_TOPIC_RISK, key=rid, value=scored_event)
            count += 1
            if count % 25 == 0:
                producer.flush()
                print(f"[PYTHON STREAM] Scored {count} events (latest: {rid} -> {risk_lvl}, delay={pred_delay}d)")
    finally:
        producer.flush()
        producer.close()
        consumer.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="ResilientAI real-time Kafka risk scorer")
    parser.add_argument("--engine", choices=["auto", "spark", "python"], default="auto")
    args = parser.parse_args()

    use_spark = args.engine == "spark" or (args.engine == "auto" and _spark_mllib_ready())
    if use_spark:
        return run_spark_streaming()
    return run_python_streaming()


if __name__ == "__main__":
    raise SystemExit(main())
