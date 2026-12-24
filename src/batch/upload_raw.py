"""
upload_raw.py — Push local source CSVs to Amazon S3 (s3://<bucket>/raw/).

Run:  python src/batch/upload_raw.py
"""
import os
import sys
from pathlib import Path

import boto3
from botocore.exceptions import ClientError, NoCredentialsError

# Allow running both as a module and as a standalone script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (  # noqa: E402
    S3_BUCKET, S3_RAW_DATA_PREFIX, AWS_REGION, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY,
)

# Local source data folders (mounted into containers at /app/data)
RAW_GLOBAL_DIR = Path(__file__).resolve().parents[2] / "data" / "global-supply-chain-disruption"
RAW_CASRA_DIR = Path(__file__).resolve().parents[2] / "data" / "CaSRA"

# Files to upload: (local_folder, filename, s3_prefix_subfolder)
FILES_TO_UPLOAD = [
    (RAW_GLOBAL_DIR, "weekly_route_operations.csv", "global-supply-chain-disruption"),
    (RAW_GLOBAL_DIR, "trade_routes.csv", "global-supply-chain-disruption"),
    (RAW_GLOBAL_DIR, "country_metadata.csv", "global-supply-chain-disruption"),
    (RAW_GLOBAL_DIR, "commodity_market.csv", "global-supply-chain-disruption"),
    (RAW_GLOBAL_DIR, "geopolitical_events.csv", "global-supply-chain-disruption"),
    (RAW_GLOBAL_DIR, "weekly_timeline.csv", "global-supply-chain-disruption"),
    (RAW_CASRA_DIR, "Suppier_Disruption_LogTable_Coded.csv", "CaSRA"),
]


def get_s3_client():
    return boto3.client(
        "s3",
        region_name=AWS_REGION,
        aws_access_key_id=AWS_ACCESS_KEY_ID or None,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY or None,
    )


def bucket_exists(s3, bucket: str) -> bool:
    try:
        s3.head_bucket(Bucket=bucket)
        return True
    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code in ("404", "NoSuchBucket"):
            return False
        raise


def ensure_bucket(s3, bucket: str, region: str) -> None:
    if bucket_exists(s3, bucket):
        print(f"[S3] Bucket '{bucket}' already exists.")
        return
    create_kwargs = {"Bucket": bucket}
    if region != "us-east-1":
        create_kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
    s3.create_bucket(**create_kwargs)
    print(f"[S3] Created bucket '{bucket}' in region '{region}'.")


def upload_file(s3, local_path: Path, bucket: str, s3_key: str) -> None:
    s3.upload_file(str(local_path), bucket, s3_key)
    print(f"[S3] Uploaded {local_path.name} -> s3://{bucket}/{s3_key}")


def main() -> int:
    if not AWS_ACCESS_KEY_ID or not AWS_SECRET_ACCESS_KEY:
        print("[ERROR] AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY not set in .env")
        return 1

    s3 = get_s3_client()
    ensure_bucket(s3, S3_BUCKET, AWS_REGION)

    uploaded = 0
    for folder, filename, subfolder in FILES_TO_UPLOAD:
        local_path = folder / filename
        if not local_path.exists():
            print(f"[WARN] Skipping missing file: {local_path}")
            continue
        s3_key = f"{S3_RAW_DATA_PREFIX}/{subfolder}/{filename}"
        upload_file(s3, local_path, S3_BUCKET, s3_key)
        uploaded += 1

    print(f"\n[DONE] Uploaded {uploaded} file(s) to s3://{S3_BUCKET}/{S3_RAW_DATA_PREFIX}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
