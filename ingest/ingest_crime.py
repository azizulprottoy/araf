"""
Dataset 3 - Reported crimes in Chicago, retrieved programmatically from the
City of Chicago Data Portal (Socrata SODA API, dataset ijzp-q8t2).

The API is paged: we request 50,000 rows at a time ordered by id and store
each page as a raw JSON document in blob storage under raw/crime/.
"""
import json
import time

import requests

from blob import env, study_period, s3_client, ensure_bucket, upload_bytes

API_URL = "https://data.cityofchicago.org/resource/ijzp-q8t2.json"
PAGE_SIZE = 50_000
FIELDS = "id,date,primary_type,description,location_description,arrest,domestic," \
         "community_area,latitude,longitude"


def fetch_page(params, headers, retries=5):
    for attempt in range(retries):
        r = requests.get(API_URL, params=params, headers=headers, timeout=180)
        if r.status_code == 200:
            return r.json()
        wait = 2 ** attempt
        print(f"[crime] HTTP {r.status_code}, retrying in {wait}s")
        time.sleep(wait)
    r.raise_for_status()


def main():
    start, end = study_period()
    bucket = env("S3_BUCKET")
    s3 = s3_client()
    ensure_bucket(s3, bucket)

    headers = {}
    token = env("SOCRATA_APP_TOKEN", "")
    if token:
        headers["X-App-Token"] = token

    where = f"date between '{start}T00:00:00' and '{end}T23:59:59'"
    offset, page, total = 0, 0, 0
    while True:
        params = {"$select": FIELDS, "$where": where, "$order": "id",
                  "$limit": PAGE_SIZE, "$offset": offset}
        rows = fetch_page(params, headers)
        if not rows:
            break
        key = f"raw/crime/page_{page:04d}.json"
        upload_bytes(s3, bucket, json.dumps(rows).encode("utf-8"), key)
        total += len(rows)
        offset += PAGE_SIZE
        page += 1
        if len(rows) < PAGE_SIZE:
            break
    print(f"[crime] stored {total:,} crime records in {page} pages")


if __name__ == "__main__":
    main()
