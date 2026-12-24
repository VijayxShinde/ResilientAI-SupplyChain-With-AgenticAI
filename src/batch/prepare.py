"""
prepare.py — Dual-engine ETL (PySpark primary in Docker/Airflow, Pandas fallback locally).

Joins 5 Global Supply Chain Disruption tables + CaSRA supplier profile, aligns weekly
geopolitical events across regions, computes leakage-free lagged rolling features,
applies a strict chronological split (<= 2024-12-29 train, 2025-2026 replay),
and writes curated Parquet + feature manifest to Amazon S3.

Run:
    python src/batch/prepare.py                 # auto-selects PySpark if available
    python src/batch/prepare.py --engine spark  # force PySpark
    python src/batch/prepare.py --engine pandas # force Pandas (Windows/local)
"""
import argparse
import io
import json
import os
import sys
import tempfile
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (  # noqa: E402
    AWS_ACCESS_KEY_ID,
    AWS_REGION,
    AWS_SECRET_ACCESS_KEY,
    DISRUPTION_DELAY_DAYS,
    REPLAY_END_DATE,
    REPLAY_START_DATE,
    S3_BUCKET,
    S3_CURATED_DATA_PREFIX,
    S3_CURATED_URI,
    SOURCE_CASRA_DIR,
    SOURCE_GLOBAL_DIR,
    TRAIN_END_DATE,
)
from schema import (  # noqa: E402
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    CLASSIFICATION_TARGET,
    GEOPOLITICAL_FEATURES,
    KEY_COLUMNS,
    METADATA_COLUMNS,
    REGRESSION_TARGET,
    ROLLING_FEATURES,
    assert_no_leakage,
)

import boto3
import pandas as pd

# Map World Bank country_metadata regions -> geopolitical_events affected_region names
REGION_TO_GEO_REGION = {
    "East Asia & Pacific": "Asia",
    "South Asia": "Asia",
    "Europe & Central Asia": "Europe",
    "Latin America & Caribbean": "South America",
    "North America": "North America",
}


def s3_client():
    return boto3.client(
        "s3",
        region_name=AWS_REGION,
        aws_access_key_id=AWS_ACCESS_KEY_ID or None,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY or None,
    )


def deterministic_supplier(route_id: str, suppliers: list[str]) -> str:
    """Stable CRC32 supplier mapping identical across Python runs and Spark."""
    idx = zlib.crc32(str(route_id).encode("utf-8")) % len(suppliers)
    return suppliers[idx]


def _spark_available() -> bool:
    if os.name == "nt" and not os.getenv("HADOOP_HOME"):
        return False
    try:
        import pyspark  # noqa: F401
        return bool(os.getenv("JAVA_HOME") or Path("/usr/lib/jvm").exists())
    except ImportError:
        return False


def _read_local_csv(folder: Path, filename: str) -> pd.DataFrame:
    path = folder / filename
    if not path.exists():
        raise FileNotFoundError(f"Source file not found: {path}")
    return pd.read_csv(path)


def build_curated_pandas() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the full ETL in Pandas (identical schema and logic to the PySpark job)."""
    ops = _read_local_csv(SOURCE_GLOBAL_DIR, "weekly_route_operations.csv")
    routes = _read_local_csv(SOURCE_GLOBAL_DIR, "trade_routes.csv")
    countries = _read_local_csv(SOURCE_GLOBAL_DIR, "country_metadata.csv")
    commodity = _read_local_csv(SOURCE_GLOBAL_DIR, "commodity_market.csv")
    geo = _read_local_csv(SOURCE_GLOBAL_DIR, "geopolitical_events.csv")
    casra = _read_local_csv(SOURCE_CASRA_DIR, "Suppier_Disruption_LogTable_Coded.csv")

    # 1. Parse dates & snap geopolitical events to weekly Sunday grain
    ops["date"] = pd.to_datetime(ops["date"])
    commodity["date"] = pd.to_datetime(commodity["date"])
    geo["date"] = pd.to_datetime(geo["date"], format="mixed")
    geo["week_date"] = geo["date"] - pd.to_timedelta((geo["date"].dt.day_of_week + 1) % 7, unit="D")
    casra["date"] = pd.to_datetime(casra["date"], format="%m/%d/%Y", errors="coerce")

    # 2. Aggregate geopolitical events weekly per affected_region
    geo_weekly = (
        geo.groupby(["week_date", "affected_region"], as_index=False)
        .agg(
            geo_event_count=("event_type", "count"),
            geo_max_severity=("severity", "max"),
            geo_total_risk_increase=("risk_increase", "sum"),
            geo_avg_duration_days=("duration_days", "mean"),
        )
        .rename(columns={"week_date": "date"})
    )

    # 3. Aggregate CaSRA supplier profile (stream-static enrichment table)
    casra_profile = (
        casra.groupby("supplier", as_index=False)
        .agg(
            kg_score=("kg_score", "mean"),
            Em_Score=("Em_Score", "mean"),
            twitter_alert=("twitter_alert", "max"),
            weather_risk=("weather_risk", "max"),
            economic_risk=("economic_risk", "max"),
            geo_risk=("geo_risk", "max"),
            tech_risk=("tech_risk", "max"),
            downtime_hours=("downtime_hours", "mean"),
            high_disruption_p=("high_disruption_p", "max"),
        )
        .sort_values("supplier")
        .reset_index(drop=True)
    )

    # 4. Main joins: ops -> routes -> countries (origin & destination) -> commodity
    df = ops.merge(routes, on="route_id", how="left")

    origin_cols = {
        "region": "origin_region",
        "port_capacity_index": "origin_port_capacity_index",
        "logistics_performance_index": "origin_logistics_performance_index",
        "trade_dependency_score": "origin_trade_dependency_score",
        "gdp_per_capita": "origin_gdp_per_capita",
    }
    dest_cols = {
        "region": "dest_region",
        "port_capacity_index": "dest_port_capacity_index",
        "logistics_performance_index": "dest_logistics_performance_index",
        "trade_dependency_score": "dest_trade_dependency_score",
        "gdp_per_capita": "dest_gdp_per_capita",
    }

    df = df.merge(
        countries[["country", "region", "port_capacity_index",
                   "logistics_performance_index", "trade_dependency_score",
                   "gdp_per_capita"]].rename(columns=origin_cols),
        left_on="origin_country",
        right_on="country",
        how="left",
    ).drop(columns=["country"])

    df = df.merge(
        countries[["country", "region", "port_capacity_index",
                   "logistics_performance_index", "trade_dependency_score",
                   "gdp_per_capita"]].rename(columns=dest_cols),
        left_on="destination_country",
        right_on="country",
        how="left",
    ).drop(columns=["country"])

    df = df.merge(commodity, on="date", how="left")

    # 5. Join weekly geopolitical aggregates using harmonized region names
    df["_geo_region"] = df["origin_region"].map(REGION_TO_GEO_REGION).fillna(df["origin_region"])
    df = df.merge(
        geo_weekly,
        left_on=["date", "_geo_region"],
        right_on=["date", "affected_region"],
        how="left",
    ).drop(columns=["_geo_region", "affected_region"])

    for col in GEOPOLITICAL_FEATURES:
        df[col] = df[col].fillna(0.0)

    # 6. Deterministic CaSRA supplier assignment + profile merge
    suppliers = casra_profile["supplier"].tolist()
    df["casra_supplier"] = [deterministic_supplier(rid, suppliers) for rid in df["route_id"]]
    df = df.merge(
        casra_profile.rename(columns={"supplier": "casra_supplier"}),
        on="casra_supplier",
        how="left",
    )

    # 7. Lagged rolling features per route (shifted by 1 week — ZERO target leakage)
    df = df.sort_values(["route_id", "date"]).reset_index(drop=True)
    df["delay_roll_mean_5w"] = (
        df.groupby("route_id")["shipping_delay_days"]
        .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
        .fillna(0.0)
    )
    df["delay_roll_std_5w"] = (
        df.groupby("route_id")["shipping_delay_days"]
        .transform(lambda s: s.shift(1).rolling(5, min_periods=1).std())
        .fillna(0.0)
    )

    # 8. Dual targets + strict zero-leakage validation
    df[CLASSIFICATION_TARGET] = (df["shipping_delay_days"] >= DISRUPTION_DELAY_DAYS).astype(int)

    feature_cols = list(dict.fromkeys(ALL_FEATURES))
    assert_no_leakage(feature_cols)

    final_cols = KEY_COLUMNS + METADATA_COLUMNS + feature_cols + [CLASSIFICATION_TARGET, REGRESSION_TARGET]
    df_final = df[final_cols].dropna().copy()

    # 9. Chronological split (no future leakage)
    train_df = df_final[df_final["date"] <= pd.Timestamp(TRAIN_END_DATE)].copy()
    replay_df = df_final[
        (df_final["date"] >= pd.Timestamp(REPLAY_START_DATE))
        & (df_final["date"] <= pd.Timestamp(REPLAY_END_DATE))
    ].copy()
    return train_df, replay_df, casra_profile


def run_pyspark_etl() -> int:
    """Run the full ETL in PySpark and write curated Parquet directly to S3."""
    from pyspark.sql import SparkSession, Window
    from pyspark.sql import functions as F

    spark = (
        SparkSession.builder
        .appName("ResilientSupply-PrepareETL")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config("spark.hadoop.fs.s3a.aws.credentials.provider",
                "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    hconf = spark._jsc.hadoopConfiguration()
    hconf.set("fs.s3a.access.key", AWS_ACCESS_KEY_ID)
    hconf.set("fs.s3a.secret.key", AWS_SECRET_ACCESS_KEY)
    hconf.set("fs.s3a.endpoint", f"s3.{AWS_REGION}.amazonaws.com")

    ops = spark.read.csv(str(SOURCE_GLOBAL_DIR / "weekly_route_operations.csv"), header=True, inferSchema=True)
    routes = spark.read.csv(str(SOURCE_GLOBAL_DIR / "trade_routes.csv"), header=True, inferSchema=True)
    countries = spark.read.csv(str(SOURCE_GLOBAL_DIR / "country_metadata.csv"), header=True, inferSchema=True)
    commodity = spark.read.csv(str(SOURCE_GLOBAL_DIR / "commodity_market.csv"), header=True, inferSchema=True)
    geo = spark.read.csv(str(SOURCE_GLOBAL_DIR / "geopolitical_events.csv"), header=True, inferSchema=True)
    casra = spark.read.csv(str(SOURCE_CASRA_DIR / "Suppier_Disruption_LogTable_Coded.csv"), header=True, inferSchema=True)

    ops = ops.withColumn("date", F.to_date("date"))
    commodity = commodity.withColumn("date", F.to_date("date"))
    geo = geo.withColumn("date", F.to_date(F.substring("date", 1, 10)))
    # Spark dayofweek: Sunday=1 .. Saturday=7 -> snap every event to Sunday of that week
    geo = geo.withColumn("week_date", F.date_sub(F.col("date"), F.dayofweek(F.col("date")) - 1))

    geo_weekly = (
        geo.groupBy("week_date", "affected_region")
        .agg(
            F.count("event_type").cast("double").alias("geo_event_count"),
            F.max("severity").cast("double").alias("geo_max_severity"),
            F.sum("risk_increase").cast("double").alias("geo_total_risk_increase"),
            F.avg("duration_days").cast("double").alias("geo_avg_duration_days"),
        )
        .withColumnRenamed("week_date", "date")
    )

    casra_profile = (
        casra.groupBy("supplier")
        .agg(
            F.avg("kg_score").alias("kg_score"),
            F.avg("Em_Score").alias("Em_Score"),
            F.max("twitter_alert").alias("twitter_alert"),
            F.max("weather_risk").alias("weather_risk"),
            F.max("economic_risk").alias("economic_risk"),
            F.max("geo_risk").alias("geo_risk"),
            F.max("tech_risk").alias("tech_risk"),
            F.avg("downtime_hours").alias("downtime_hours"),
            F.max("high_disruption_p").alias("high_disruption_p"),
        )
        .orderBy("supplier")
    )

    origin_c = countries.select(
        F.col("country").alias("_origin_c"),
        F.col("region").alias("origin_region"),
        F.col("port_capacity_index").alias("origin_port_capacity_index"),
        F.col("logistics_performance_index").alias("origin_logistics_performance_index"),
        F.col("trade_dependency_score").alias("origin_trade_dependency_score"),
        F.col("gdp_per_capita").alias("origin_gdp_per_capita"),
    )
    dest_c = countries.select(
        F.col("country").alias("_dest_c"),
        F.col("region").alias("dest_region"),
        F.col("port_capacity_index").alias("dest_port_capacity_index"),
        F.col("logistics_performance_index").alias("dest_logistics_performance_index"),
        F.col("trade_dependency_score").alias("dest_trade_dependency_score"),
        F.col("gdp_per_capita").alias("dest_gdp_per_capita"),
    )

    df = (
        ops.join(routes, on="route_id", how="left")
        .join(origin_c, F.col("origin_country") == F.col("_origin_c"), how="left").drop("_origin_c")
        .join(dest_c, F.col("destination_country") == F.col("_dest_c"), how="left").drop("_dest_c")
        .join(commodity, on="date", how="left")
    )

    geo_region_expr = (
        F.when(F.col("origin_region").isin("East Asia & Pacific", "South Asia"), F.lit("Asia"))
        .when(F.col("origin_region") == "Europe & Central Asia", F.lit("Europe"))
        .when(F.col("origin_region") == "Latin America & Caribbean", F.lit("South America"))
        .otherwise(F.col("origin_region"))
    )
    df = (
        df.withColumn("_geo_region", geo_region_expr)
        .join(
            geo_weekly,
            (df.date == geo_weekly.date) & (F.col("_geo_region") == geo_weekly.affected_region),
            how="left",
        )
        .drop(geo_weekly.date)
        .drop("_geo_region", "affected_region")
        .fillna(0.0, subset=GEOPOLITICAL_FEATURES)
    )

    suppliers = [r[0] for r in casra_profile.select("supplier").collect()]
    supplier_arr = F.array(*[F.lit(s) for s in suppliers])
    df = df.withColumn(
        "casra_supplier",
        F.element_at(supplier_arr, (F.crc32(F.col("route_id").cast("string")) % len(suppliers)).cast("int") + 1),
    )
    df = df.join(
        casra_profile.withColumnRenamed("supplier", "casra_supplier"),
        on="casra_supplier",
        how="left",
    )

    # Lagged 5-week rolling window (rows -5 to -1: strictly past weeks, zero target leakage)
    w = Window.partitionBy("route_id").orderBy("date").rowsBetween(-5, -1)
    df = (
        df.withColumn("delay_roll_mean_5w", F.coalesce(F.avg("shipping_delay_days").over(w), F.lit(0.0)))
        .withColumn("delay_roll_std_5w", F.coalesce(F.stddev_samp("shipping_delay_days").over(w), F.lit(0.0)))
        .withColumn(CLASSIFICATION_TARGET, F.when(F.col("shipping_delay_days") >= DISRUPTION_DELAY_DAYS, 1).otherwise(0))
    )

    feature_cols = list(dict.fromkeys(ALL_FEATURES))
    assert_no_leakage(feature_cols)
    final_cols = KEY_COLUMNS + METADATA_COLUMNS + feature_cols + [CLASSIFICATION_TARGET, REGRESSION_TARGET]
    df_final = df.select(*final_cols).dropna()

    train_df = df_final.filter(F.col("date") <= F.lit(TRAIN_END_DATE))
    replay_df = df_final.filter(
        (F.col("date") >= F.lit(REPLAY_START_DATE)) & (F.col("date") <= F.lit(REPLAY_END_DATE))
    )

    print(f"[PYSPARK ETL] Total curated rows: {df_final.count()}")
    print(f"[PYSPARK ETL] Train rows (<= {TRAIN_END_DATE}): {train_df.count()}")
    print(f"[PYSPARK ETL] Replay rows ({REPLAY_START_DATE}..{REPLAY_END_DATE}): {replay_df.count()}")

    train_df.coalesce(1).write.mode("overwrite").parquet(f"{S3_CURATED_URI}/train/")
    replay_df.coalesce(1).write.mode("overwrite").parquet(f"{S3_CURATED_URI}/replay/")
    casra_profile.coalesce(1).write.mode("overwrite").parquet(f"{S3_CURATED_URI}/casra_suppliers/")

    _upload_manifest(feature_cols, engine="pyspark")
    spark.stop()
    print("[PYSPARK ETL] Saved curated train/replay/casra_suppliers + manifest to S3.")
    return 0


def _clear_s3_prefix(s3, prefix: str) -> None:
    paginator = s3.get_paginator("list_objects_v2")
    to_delete = []
    for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".parquet"):
                to_delete.append({"Key": obj["Key"]})
    if to_delete:
        s3.delete_objects(Bucket=S3_BUCKET, Delete={"Objects": to_delete})


def _upload_manifest(feature_cols: list[str], engine: str) -> None:
    manifest = {
        "engine": engine,
        "feature_cols": feature_cols,
        "categorical_features": CATEGORICAL_FEATURES,
        "key_columns": KEY_COLUMNS,
        "metadata_columns": METADATA_COLUMNS,
        "classification_target": CLASSIFICATION_TARGET,
        "regression_target": REGRESSION_TARGET,
        "train_end_date": TRAIN_END_DATE,
        "replay_start_date": REPLAY_START_DATE,
        "replay_end_date": REPLAY_END_DATE,
    }
    payload = json.dumps(manifest, indent=2).encode("utf-8")
    manifest_path = Path.home() / "feature_manifest.json"
    manifest_path.write_bytes(payload)
    s3 = s3_client()
    s3.upload_fileobj(io.BytesIO(payload), S3_BUCKET, f"{S3_CURATED_DATA_PREFIX}/feature_manifest.json")


def run_pandas_etl() -> int:
    train_df, replay_df, casra_profile = build_curated_pandas()
    feature_cols = list(dict.fromkeys(ALL_FEATURES))

    print(f"[PANDAS ETL] Total curated rows: {len(train_df) + len(replay_df)}")
    print(f"[PANDAS ETL] Unique routes: {train_df['route_id'].nunique()}")
    print(f"[PANDAS ETL] Train rows (<= {TRAIN_END_DATE}): {len(train_df)}")
    print(f"[PANDAS ETL] Replay rows ({REPLAY_START_DATE}..{REPLAY_END_DATE}): {len(replay_df)}")

    s3 = s3_client()
    with tempfile.TemporaryDirectory() as tmpdir:
        train_path = Path(tmpdir) / "train.parquet"
        replay_path = Path(tmpdir) / "replay.parquet"
        casra_path = Path(tmpdir) / "casra.parquet"

        train_df.to_parquet(train_path, index=False)
        replay_df.to_parquet(replay_path, index=False)
        casra_profile.to_parquet(casra_path, index=False)

        _clear_s3_prefix(s3, f"{S3_CURATED_DATA_PREFIX}/train/")
        _clear_s3_prefix(s3, f"{S3_CURATED_DATA_PREFIX}/replay/")
        _clear_s3_prefix(s3, f"{S3_CURATED_DATA_PREFIX}/casra_suppliers/")

        s3.upload_file(str(train_path), S3_BUCKET, f"{S3_CURATED_DATA_PREFIX}/train/part-0.parquet")
        s3.upload_file(str(replay_path), S3_BUCKET, f"{S3_CURATED_DATA_PREFIX}/replay/part-0.parquet")
        s3.upload_file(str(casra_path), S3_BUCKET, f"{S3_CURATED_DATA_PREFIX}/casra_suppliers/part-0.parquet")

    _upload_manifest(feature_cols, engine="pandas")
    print("[PANDAS ETL] Saved curated train/replay/casra_suppliers + manifest to S3.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="ResilientAI batch ETL")
    parser.add_argument("--engine", choices=["auto", "spark", "pandas"], default="auto")
    args = parser.parse_args()

    use_spark = args.engine == "spark" or (args.engine == "auto" and _spark_available())
    if use_spark:
        return run_pyspark_etl()
    return run_pandas_etl()


if __name__ == "__main__":
    raise SystemExit(main())
