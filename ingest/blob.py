"""
Shared helpers for the ingestion scripts: configuration access and a thin
wrapper around boto3 for uploading files/bytes to the MinIO blob store.
"""
import os
import shutil
import sys
from datetime import date



def env(name, default=None):
    """Read a config value from the environment (populated from config.env)."""
    value = os.environ.get(name, default)
    if value is None:
        sys.exit(f"Missing required config value: {name} (did you source config.env?)")
    return value


def study_period():
    """Return (start_date, end_date) as datetime.date objects."""
    return date.fromisoformat(env("START_DATE")), date.fromisoformat(env("END_DATE"))


# RUN_MODE=colab: Google Drive (mounted folder DATA_ROOT) is used as the blob
# store instead of MinIO. Keys keep the same layout (raw/divvy/..., raw/crime/...).
COLAB = os.environ.get("RUN_MODE") == "colab"


def _local(key):
    path = os.path.join(env("DATA_ROOT"), key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def s3_client():
    """Create an S3 client pointed at MinIO (path-style addressing, no TLS)."""
    if COLAB:
        return None
    import boto3
    from botocore.client import Config
    return boto3.client(
        "s3",
        endpoint_url=env("S3_ENDPOINT_HOST"),
        aws_access_key_id=env("S3_ACCESS_KEY"),
        aws_secret_access_key=env("S3_SECRET_KEY"),
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
        region_name="us-east-1",
    )


def ensure_bucket(client, bucket):
    """Create the bucket if it does not already exist (idempotent)."""
    if COLAB:
        os.makedirs(env("DATA_ROOT"), exist_ok=True)
        return
    from botocore.exceptions import ClientError
    try:
        client.head_bucket(Bucket=bucket)
    except ClientError:
        client.create_bucket(Bucket=bucket)
        print(f"[blob] created bucket {bucket}")


def object_exists(client, bucket, key):
    if COLAB:
        return os.path.exists(os.path.join(env("DATA_ROOT"), key))
    from botocore.exceptions import ClientError
    try:
        client.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError:
        return False


def upload_file(client, bucket, local_path, key):
    if COLAB:
        shutil.copyfile(local_path, _local(key))
        print(f"[blob] copied {local_path} -> Drive:{key}")
        return
    client.upload_file(local_path, bucket, key)
    print(f"[blob] uploaded {local_path} -> s3://{bucket}/{key}")


def upload_bytes(client, bucket, data: bytes, key):
    if COLAB:
        with open(_local(key), "wb") as fh:
            fh.write(data)
        print(f"[blob] wrote {len(data):,} bytes -> Drive:{key}")
        return
    client.put_object(Bucket=bucket, Key=key, Body=data)
    print(f"[blob] uploaded {len(data):,} bytes -> s3://{bucket}/{key}")
