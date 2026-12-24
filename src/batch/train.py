"""
train.py — Dual-engine ML Training (PySpark MLlib primary in Docker/Airflow + scikit-learn).

Trains and compares:
  - Classification (will_be_disrupted): Logistic Regression, Random Forest, Gradient Boosted Trees
  - Regression (shipping_delay_days):   Linear Regression, Random Forest, Gradient Boosted Trees

Exports winning models + feature importances + metrics.json to Amazon S3:
  - PySpark MLlib PipelineModels (when Spark is active): s3://<bucket>/models/classifier_pipeline & regressor_pipeline
  - Lightweight scikit-learn Pipelines (for instant dashboard/copilot inference): models/classifier_pipeline.pkl & regressor_pipeline.pkl
  - Rich metrics & feature importances: models/metrics.json

Run:
    python src/batch/train.py                  # auto (PySpark MLlib + sklearn export if Spark available)
    python src/batch/train.py --engine spark   # force PySpark MLlib + sklearn inference export
    python src/batch/train.py --engine sklearn # scikit-learn only (fast local Windows run)
"""
import argparse
import json
import os
import pickle
import sys
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (  # noqa: E402
    AWS_ACCESS_KEY_ID,
    AWS_REGION,
    AWS_SECRET_ACCESS_KEY,
    S3_BUCKET,
    S3_CURATED_DATA_PREFIX,
    S3_CURATED_URI,
    S3_MODELS_PREFIX,
    S3_MODELS_URI,
)
from schema import (  # noqa: E402
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    CLASSIFICATION_TARGET,
    KEY_COLUMNS,
    METADATA_COLUMNS,
    REGRESSION_TARGET,
    assert_no_leakage,
)

import boto3
import numpy as np
import pandas as pd


def _s3():
    return boto3.client(
        "s3",
        region_name=AWS_REGION,
        aws_access_key_id=AWS_ACCESS_KEY_ID or None,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY or None,
    )


def _spark_available() -> bool:
    if os.name == "nt" and not os.getenv("HADOOP_HOME"):
        return False
    try:
        import pyspark  # noqa: F401
        return bool(os.getenv("JAVA_HOME") or Path("/usr/lib/jvm").exists())
    except ImportError:
        return False


def read_parquet_from_s3(bucket: str, prefix: str) -> pd.DataFrame:
    s3 = _s3()
    paginator = s3.get_paginator("list_objects_v2")
    frames = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".parquet"):
                resp = s3.get_object(Bucket=bucket, Key=obj["Key"])
                frames.append(pd.read_parquet(BytesIO(resp["Body"].read())))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def upload_bytes(data: bytes, bucket: str, key: str) -> None:
    _s3().upload_fileobj(BytesIO(data), bucket, key)


def _extract_feature_importances(pipeline, numeric_cols: list[str], categorical_cols: list[str]) -> list[dict]:
    """Extract top feature importances from a fitted sklearn Pipeline."""
    estimator = pipeline.steps[-1][1]
    pre = pipeline.named_steps["preprocessor"]
    try:
        cat_names = list(pre.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(categorical_cols))
    except Exception:
        cat_names = []
    feature_names = list(numeric_cols) + cat_names

    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_)
        importances = np.abs(coef.ravel())
    else:
        return []

    if len(importances) != len(feature_names):
        return []
    total = float(np.sum(importances)) or 1.0
    pairs = sorted(
        zip(feature_names, importances / total),
        key=lambda x: float(x[1]),
        reverse=True,
    )[:15]
    return [{"feature": name, "importance": round(float(val), 4)} for name, val in pairs]


def train_sklearn_models(train_df: pd.DataFrame) -> dict:
    """Train 3 classifiers + 3 regressors in scikit-learn and upload .pkl artifacts to S3."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import (
        GradientBoostingClassifier,
        GradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        mean_absolute_error,
        mean_squared_error,
        precision_score,
        r2_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    exclude = set(KEY_COLUMNS + METADATA_COLUMNS + [CLASSIFICATION_TARGET, REGRESSION_TARGET])
    input_cols = [c for c in dict.fromkeys(ALL_FEATURES) if c in train_df.columns and c not in exclude]
    categorical_cols = [c for c in CATEGORICAL_FEATURES if c in input_cols]
    numeric_cols = [c for c in input_cols if c not in categorical_cols]
    assert_no_leakage(input_cols)

    train_df = train_df.sort_values("date").reset_index(drop=True)
    split_idx = int(len(train_df) * 0.8)
    train_rows = train_df.iloc[:split_idx]
    val_rows = train_df.iloc[split_idx:]

    X_train, X_val = train_rows[input_cols], val_rows[input_cols]
    y_clf_train, y_clf_val = train_rows[CLASSIFICATION_TARGET], val_rows[CLASSIFICATION_TARGET]
    y_reg_train, y_reg_val = train_rows[REGRESSION_TARGET], val_rows[REGRESSION_TARGET]

    def make_preprocessor():
        return ColumnTransformer([
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), numeric_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), categorical_cols),
        ])

    metrics: dict = {
        "engine": "scikit-learn",
        "dataset": {
            "total_train_rows": int(len(train_df)),
            "train_split_rows": int(len(train_rows)),
            "val_split_rows": int(len(val_rows)),
            "unique_routes": int(train_df["route_id"].nunique()),
            "positive_class_rate": round(float(train_df[CLASSIFICATION_TARGET].mean()), 4),
            "feature_count": int(len(input_cols)),
            "input_cols": input_cols,
        },
        "classification": {},
        "regression": {},
    }

    classifiers = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForestClassifier": RandomForestClassifier(
            max_depth=10, n_estimators=80, random_state=42, class_weight="balanced"
        ),
        "GradientBoostingClassifier": GradientBoostingClassifier(
            max_depth=5, n_estimators=80, random_state=42
        ),
    }

    best_clf_name, best_clf_auc, best_clf_model = None, -1.0, None
    for name, clf in classifiers.items():
        pipe = Pipeline([("preprocessor", make_preprocessor()), ("classifier", clf)])
        pipe.fit(X_train, y_clf_train)
        preds = pipe.predict(X_val)
        probs = pipe.predict_proba(X_val)[:, 1]
        m = {
            "roc_auc": round(float(roc_auc_score(y_clf_val, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_clf_val, probs)), 4),
            "f1": round(float(f1_score(y_clf_val, preds, zero_division=0)), 4),
            "precision": round(float(precision_score(y_clf_val, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_clf_val, preds, zero_division=0)), 4),
        }
        metrics["classification"][name] = m
        print(f"[CLF] {name}: {m}")
        if m["roc_auc"] > best_clf_auc:
            best_clf_auc = m["roc_auc"]
            best_clf_name = name
            best_clf_model = pipe

    regressors = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(max_depth=10, n_estimators=80, random_state=42),
        "GradientBoostingRegressor": GradientBoostingRegressor(max_depth=5, n_estimators=80, random_state=42),
    }

    best_reg_name, best_reg_rmse, best_reg_model = None, float("inf"), None
    for name, reg in regressors.items():
        pipe = Pipeline([("preprocessor", make_preprocessor()), ("regressor", reg)])
        pipe.fit(X_train, y_reg_train)
        preds = pipe.predict(X_val)
        m = {
            "rmse": round(float(np.sqrt(mean_squared_error(y_reg_val, preds))), 4),
            "mae": round(float(mean_absolute_error(y_reg_val, preds)), 4),
            "r2": round(float(r2_score(y_reg_val, preds)), 4),
        }
        metrics["regression"][name] = m
        print(f"[REG] {name}: {m}")
        if m["rmse"] < best_reg_rmse:
            best_reg_rmse = m["rmse"]
            best_reg_name = name
            best_reg_model = pipe

    metrics["best_classifier"] = best_clf_name
    metrics["best_regressor"] = best_reg_name
    metrics["classifier_feature_importance"] = _extract_feature_importances(
        best_clf_model, numeric_cols, categorical_cols
    )
    metrics["regressor_feature_importance"] = _extract_feature_importances(
        best_reg_model, numeric_cols, categorical_cols
    )

    clf_buf = BytesIO()
    pickle.dump(best_clf_model, clf_buf)
    upload_bytes(clf_buf.getvalue(), S3_BUCKET, f"{S3_MODELS_PREFIX}/classifier_pipeline.pkl")

    reg_buf = BytesIO()
    pickle.dump(best_reg_model, reg_buf)
    upload_bytes(reg_buf.getvalue(), S3_BUCKET, f"{S3_MODELS_PREFIX}/regressor_pipeline.pkl")

    return metrics


def train_pyspark_mllib() -> dict:
    """Train PySpark MLlib PipelineModels (StringIndexer -> OneHotEncoder -> VectorAssembler)."""
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import (
        GBTClassifier,
        LogisticRegression,
        RandomForestClassifier,
    )
    from pyspark.ml.evaluation import (
        BinaryClassificationEvaluator,
        MulticlassClassificationEvaluator,
        RegressionEvaluator,
    )
    from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
    from pyspark.ml.regression import (
        GBTRegressor,
        LinearRegression,
        RandomForestRegressor,
    )
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    spark = (
        SparkSession.builder
        .appName("ResilientSupply-MLlibTrain")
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

    df = spark.read.parquet(f"{S3_CURATED_URI}/train/")
    exclude = set(KEY_COLUMNS + METADATA_COLUMNS + [CLASSIFICATION_TARGET, REGRESSION_TARGET])
    input_cols = [c for c in dict.fromkeys(ALL_FEATURES) if c in df.columns and c not in exclude]
    categorical_cols = [c for c in CATEGORICAL_FEATURES if c in input_cols]
    numeric_cols = [c for c in input_cols if c not in categorical_cols]
    assert_no_leakage(input_cols)

    # Chronological 80/20 split inside Spark
    dates = [r[0] for r in df.select("date").distinct().orderBy("date").collect()]
    cutoff_date = dates[int(len(dates) * 0.8)]
    train_sdf = df.filter(F.col("date") <= F.lit(cutoff_date))
    val_sdf = df.filter(F.col("date") > F.lit(cutoff_date))

    indexers = [
        StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
        for c in categorical_cols
    ]
    encoders = [
        OneHotEncoder(inputCol=f"{c}_idx", outputCol=f"{c}_ohe", handleInvalid="keep")
        for c in categorical_cols
    ]
    assembler = VectorAssembler(
        inputCols=numeric_cols + [f"{c}_ohe" for c in categorical_cols],
        outputCol="features",
        handleInvalid="keep",
    )
    base_stages = indexers + encoders + [assembler]

    roc_eval = BinaryClassificationEvaluator(labelCol=CLASSIFICATION_TARGET, metricName="areaUnderROC")
    pr_eval = BinaryClassificationEvaluator(labelCol=CLASSIFICATION_TARGET, metricName="areaUnderPR")
    f1_eval = MulticlassClassificationEvaluator(labelCol=CLASSIFICATION_TARGET, metricName="f1")

    clf_specs = {
        "LogisticRegression": LogisticRegression(labelCol=CLASSIFICATION_TARGET, featuresCol="features", maxIter=100),
        "RandomForestClassifier": RandomForestClassifier(labelCol=CLASSIFICATION_TARGET, featuresCol="features", numTrees=60, maxDepth=10, seed=42),
        "GBTClassifier": GBTClassifier(labelCol=CLASSIFICATION_TARGET, featuresCol="features", maxIter=50, maxDepth=6, seed=42),
    }

    spark_metrics: dict = {"classification": {}, "regression": {}}
    best_clf_name, best_clf_auc, best_clf_model = None, -1.0, None
    for name, est in clf_specs.items():
        model = Pipeline(stages=base_stages + [est]).fit(train_sdf)
        preds = model.transform(val_sdf)
        m = {
            "roc_auc": round(float(roc_eval.evaluate(preds)), 4),
            "pr_auc": round(float(pr_eval.evaluate(preds)), 4),
            "f1": round(float(f1_eval.evaluate(preds)), 4),
        }
        spark_metrics["classification"][name] = m
        print(f"[PYSPARK CLF] {name}: {m}")
        if m["roc_auc"] > best_clf_auc:
            best_clf_auc = m["roc_auc"]
            best_clf_name = name
            best_clf_model = model

    rmse_eval = RegressionEvaluator(labelCol=REGRESSION_TARGET, metricName="rmse")
    mae_eval = RegressionEvaluator(labelCol=REGRESSION_TARGET, metricName="mae")
    r2_eval = RegressionEvaluator(labelCol=REGRESSION_TARGET, metricName="r2")

    reg_specs = {
        "LinearRegression": LinearRegression(labelCol=REGRESSION_TARGET, featuresCol="features", maxIter=100),
        "RandomForestRegressor": RandomForestRegressor(labelCol=REGRESSION_TARGET, featuresCol="features", numTrees=60, maxDepth=10, seed=42),
        "GBTRegressor": GBTRegressor(labelCol=REGRESSION_TARGET, featuresCol="features", maxIter=50, maxDepth=6, seed=42),
    }

    best_reg_name, best_reg_rmse, best_reg_model = None, float("inf"), None
    for name, est in reg_specs.items():
        model = Pipeline(stages=base_stages + [est]).fit(train_sdf)
        preds = model.transform(val_sdf)
        m = {
            "rmse": round(float(rmse_eval.evaluate(preds)), 4),
            "mae": round(float(mae_eval.evaluate(preds)), 4),
            "r2": round(float(r2_eval.evaluate(preds)), 4),
        }
        spark_metrics["regression"][name] = m
        print(f"[PYSPARK REG] {name}: {m}")
        if m["rmse"] < best_reg_rmse:
            best_reg_rmse = m["rmse"]
            best_reg_name = name
            best_reg_model = model

    best_clf_model.write().overwrite().save(f"{S3_MODELS_URI}/classifier_pipeline")
    best_reg_model.write().overwrite().save(f"{S3_MODELS_URI}/regressor_pipeline")

    spark_metrics["best_classifier"] = best_clf_name
    spark_metrics["best_regressor"] = best_reg_name
    spark.stop()
    print(f"[PYSPARK TRAIN] Saved MLlib PipelineModels to {S3_MODELS_URI}/")
    return spark_metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="ResilientAI ML training pipeline")
    parser.add_argument("--engine", choices=["auto", "spark", "sklearn"], default="auto")
    args = parser.parse_args()

    train_df = read_parquet_from_s3(S3_BUCKET, f"{S3_CURATED_DATA_PREFIX}/train/")
    if train_df.empty:
        print("[ERROR] No curated train data found in S3. Run prepare.py first.")
        return 1

    # Always export fast sklearn inference pipelines + feature importances for Copilot & Dashboard
    metrics = train_sklearn_models(train_df)

    use_spark = args.engine == "spark" or (args.engine == "auto" and _spark_available())
    if use_spark:
        spark_metrics = train_pyspark_mllib()
        metrics["engine"] = "pyspark-mllib + scikit-learn"
        metrics["pyspark_mllib"] = spark_metrics

    payload = json.dumps(metrics, indent=2).encode("utf-8")
    (Path.home() / "metrics.json").write_bytes(payload)
    upload_bytes(payload, S3_BUCKET, f"{S3_MODELS_PREFIX}/metrics.json")

    print(f"\n[TRAIN] Best classifier: {metrics['best_classifier']}")
    print(f"[TRAIN] Best regressor:  {metrics['best_regressor']}")
    print("[TRAIN] Models + metrics.json uploaded to S3.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
