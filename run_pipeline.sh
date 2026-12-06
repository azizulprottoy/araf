#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# End-to-end pipeline runner. Executes every stage in order without manual
# intervention:
#   0. start infrastructure (MinIO, Postgres, Spark master + 2 workers)
#   1. ingest 3 datasets into blob storage (Divvy CSV, Open-Meteo API, Chicago crime API)
#   2. run 4 Spark jobs on the cluster (read from blob, write to Postgres)
#   3. create reporting views in Postgres
#   4. run the follow-up statistical analysis + figures (Python)
#
# Usage:  ./run_pipeline.sh            run everything
#         ./run_pipeline.sh --skip-ingest   reuse data already in MinIO
# All output is also written to logs/pipeline_<timestamp>.log
# ---------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")"

SKIP_INGEST=false
[[ "${1:-}" == "--skip-ingest" ]] && SKIP_INGEST=true

mkdir -p logs results
LOG="logs/pipeline_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

# Export every variable in config.env to child processes
set -a; source config.env; set +a

PY=${PYTHON:-python3}
step() { echo; echo "=== [$(date +%H:%M:%S)] $* ==="; }

step "0. Starting infrastructure"
docker compose up -d --build
echo "Waiting for MinIO and Postgres to report healthy..."
for svc in minio postgres; do
  until [[ "$(docker inspect -f '{{.State.Health.Status}}' "$(docker compose ps -q $svc)")" == "healthy" ]]; do
    sleep 2
  done
done
echo "Infrastructure ready. Spark UI: http://localhost:8080  MinIO console: http://localhost:9001"

if [[ "$SKIP_INGEST" == false ]]; then
  step "1a. Ingest Divvy trips -> blob"
  $PY ingest/ingest_divvy.py
  step "1b. Ingest Open-Meteo weather (API) -> blob"
  $PY ingest/ingest_weather.py
  step "1c. Ingest Chicago crimes (API) -> blob"
  $PY ingest/ingest_crime.py
fi

submit() {
  docker compose exec -T spark-master /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 \
    --deploy-mode client \
    --driver-memory 2g \
    --executor-memory 1500m \
    --executor-cores 2 \
    --total-executor-cores 4 \
    --py-files /app/spark/common.py \
    "/app/spark/$1"
}

# Reporting views (step 3) depend on the Spark result tables. Spark's JDBC
# "overwrite" mode drops and recreates each table, which PostgreSQL refuses
# while a view still references it. Drop the views first so the pipeline can
# be re-run; step 3 recreates them.
step "1d. Dropping old reporting views in PostgreSQL (recreated in step 3)"
docker compose exec -T postgres psql -U "$PG_USER" -d "$PG_DB" -v ON_ERROR_STOP=1 -c \
  "DROP VIEW IF EXISTS v_daily_demand, v_temp_sensitivity, v_top_cells CASCADE;"

step "2a. Spark: clean and stage (raw -> curated)"
submit 01_clean_and_stage.py
step "2b. Spark: Analysis 1 - weather vs ridership"
submit 02_weather_ridership.py
step "2c. Spark: Analysis 2 - crime vs ridership"
submit 03_crime_ridership.py
step "2d. Spark: Analysis 3 - demand model (MLlib)"
submit 04_demand_model.py

step "3. Creating reporting views in PostgreSQL"
docker compose exec -T postgres psql -U "$PG_USER" -d "$PG_DB" < sql/views.sql

step "4. Follow-up analysis (Python, reads from PostgreSQL)"
$PY analysis/followup_analysis.py

step "Pipeline finished. Results in results/, log in $LOG"
