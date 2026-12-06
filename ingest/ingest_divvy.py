"""
Dataset 1 - Divvy bike-share trip records (City of Chicago / Lyft open data).

Downloads one zip per month from the public Divvy S3 bucket, extracts the CSV
and uploads it unchanged to the blob store under raw/divvy/. Downloads are
cached in data/cache so re-running the pipeline does not re-download.
"""
import os
import zipfile

import requests

from blob import env, study_period, s3_client, ensure_bucket, object_exists, upload_file

BASE_URL = "https://divvy-tripdata.s3.amazonaws.com/{ym}-divvy-tripdata.zip"
CACHE_DIR = os.environ.get("CACHE_DIR",
                           os.path.join(os.path.dirname(__file__), "..", "data", "cache", "divvy"))


def months_in_period(start, end):
    """Yield 'YYYYMM' strings for every month touched by the study period."""
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield f"{y}{m:02d}"
        m += 1
        if m == 13:
            y, m = y + 1, 1


def download(url, dest):
    """Stream a (large) file to disk so memory use stays flat."""
    if os.path.exists(dest):
        print(f"[divvy] cached {dest}")
        return
    print(f"[divvy] downloading {url}")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = dest + ".part"
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
        os.replace(tmp, dest)


def main():
    start, end = study_period()
    bucket = env("S3_BUCKET")
    s3 = s3_client()
    ensure_bucket(s3, bucket)
    os.makedirs(CACHE_DIR, exist_ok=True)

    for ym in months_in_period(start, end):
        key = f"raw/divvy/{ym}-divvy-tripdata.csv"
        if object_exists(s3, bucket, key):
            print(f"[divvy] {key} already in blob storage, skipping")
            continue
        zip_path = os.path.join(CACHE_DIR, f"{ym}.zip")
        download(BASE_URL.format(ym=ym), zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            # Zips sometimes contain macOS metadata folders - ignore them
            csvs = [n for n in zf.namelist()
                    if n.endswith(".csv") and not n.startswith("__MACOSX")]
            for name in csvs:
                out = os.path.join(CACHE_DIR, os.path.basename(name))
                if not os.path.exists(out):
                    zf.extract(name, CACHE_DIR)
                    os.replace(os.path.join(CACHE_DIR, name), out)
                upload_file(s3, bucket, out, key)


if __name__ == "__main__":
    main()
