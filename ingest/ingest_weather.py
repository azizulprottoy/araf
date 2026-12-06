"""
Dataset 2 - Hourly historical weather for Chicago, retrieved programmatically
from the Open-Meteo Historical Weather (ERA5 reanalysis) REST API.

The raw JSON response (semi-structured: parallel arrays per variable) is
stored unmodified in blob storage under raw/weather/. Flattening is left to
Spark so that all transformation logic lives in the distributed layer.
"""
import json
import time

import requests

from blob import env, study_period, s3_client, ensure_bucket, upload_bytes

API_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARS = [
    "temperature_2m", "apparent_temperature", "precipitation", "rain", "snowfall",
    "wind_speed_10m", "relative_humidity_2m", "cloud_cover",
]


def fetch(params, retries=5):
    """GET with exponential back-off - the free API occasionally rate-limits."""
    for attempt in range(retries):
        r = requests.get(API_URL, params=params, timeout=120)
        if r.status_code == 200:
            return r.json()
        wait = 2 ** attempt
        print(f"[weather] HTTP {r.status_code}, retrying in {wait}s")
        time.sleep(wait)
    r.raise_for_status()


def main():
    start, end = study_period()
    bucket = env("S3_BUCKET")
    s3 = s3_client()
    ensure_bucket(s3, bucket)

    params = {
        "latitude": env("WEATHER_LAT"),
        "longitude": env("WEATHER_LON"),
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(HOURLY_VARS),
        "timezone": "America/Chicago",   # same local wall-clock as Divvy timestamps
        "wind_speed_unit": "kmh",
    }
    payload = fetch(params)
    n = len(payload["hourly"]["time"])
    print(f"[weather] received {n:,} hourly observations")
    key = f"raw/weather/open_meteo_{start}_{end}.json"
    upload_bytes(s3, bucket, json.dumps(payload).encode("utf-8"), key)


if __name__ == "__main__":
    main()
