#!/usr/bin/env bash
# Offline smoke test: runs every Spark job and the follow-up analysis against a
# synthetic data lake on the local filesystem (Spark local mode, Parquet sink).
# Needs: python3, Java 17+, `pip install pyspark==3.5.3 -r requirements.txt`.
set -euo pipefail
cd "$(dirname "$0")/.."
export RUN_MODE=local
export DATA_ROOT="$PWD/tests/tmp/lake"
export OUTPUT_DIR="$PWD/tests/tmp/output"
export SHUFFLE_PARTITIONS=4
rm -rf tests/tmp && mkdir -p "$DATA_ROOT" "$OUTPUT_DIR"
python3 tests/make_synthetic_data.py "$DATA_ROOT"
for job in 01_clean_and_stage 02_weather_ridership 03_crime_ridership 04_demand_model; do
  echo "=== $job ==="
  (cd spark && python3 "$job.py")
done
python3 analysis/followup_analysis.py
echo "Smoke test passed."
