DATA INTENSIVE SCALABLE SYSTEMS PROJECT - CODE ARTEFACT
Weather, Crime and Urban Bike-Share Demand in Chicago (Divvy, 2024)
========================================================================

WHAT THIS DOES
--------------
A fully automated big-data pipeline:

  Ingest (Python)          ->  Blob storage (MinIO, S3 API)  ->  Spark cluster (PySpark + Spark SQL + MLlib)
  -> PostgreSQL (results)  ->  Follow-up statistics & figures (Python: pandas/statsmodels/scipy)

Datasets (all stored raw in blob storage before processing):
  1. Divvy trip records, 2024        - CSV, ~5.8 million rows, public download
                                       https://divvy-tripdata.s3.amazonaws.com/index.html
  2. Hourly weather, Chicago, 2024   - JSON via Open-Meteo Historical API (programmatic)
                                       https://archive-api.open-meteo.com/v1/archive
  3. Chicago reported crimes, 2024   - JSON via City of Chicago SODA API (programmatic, paged)
                                       https://data.cityofchicago.org/resource/ijzp-q8t2.json

REQUIREMENTS
------------
  - Docker Desktop (or Docker Engine + Compose v2), at least 8 GB RAM assigned to Docker
  - Python 3.10+ on the host
  - bash (Linux/macOS terminal; on Windows use WSL2 or Git Bash)
  - Internet access (downloads ~1.2 GB of Divvy zips on first run)

HOW TO RE-RUN EVERYTHING
------------------------
  1. pip install -r requirements.txt
  2. ./run_pipeline.sh

That single script starts the infrastructure, ingests all three datasets
into MinIO, submits the four Spark jobs to the cluster, creates SQL views
in PostgreSQL and runs the follow-up analysis. A full log is written to
logs/pipeline_<timestamp>.log.

  ./run_pipeline.sh --skip-ingest     re-run processing using data already in MinIO
  docker compose down                 stop the cluster (add -v to delete all stored data)

To process a different period, edit START_DATE / END_DATE in config.env.

WHERE TO LOOK WHILE IT RUNS
---------------------------
  Spark cluster UI ....... http://localhost:8080  (master + 2 workers)
  Spark job UI ........... http://localhost:4040  (while a job is running)
  MinIO console .......... http://localhost:9001  (minioadmin / minioadmin123)
  PostgreSQL ............. localhost:5432, db=bikeshare, user=analyst, pw=analyst123
                           docker compose exec postgres psql -U analyst -d bikeshare

OUTPUTS
-------
  Blob storage (bucket divvy-lake):
    raw/divvy, raw/weather, raw/crime           untouched source data
    curated/trips (partitioned by month), curated/weather_hourly,
    curated/crimes, curated/hourly_demand       cleaned Parquet
  PostgreSQL tables (written directly by Spark over JDBC):
    data_quality, hourly_demand, weather_band_summary, rain_penalty_by_hour,
    cell_crime_ridership, crime_quintile_summary, cell_correlations,
    model_metrics, feature_importance, hourly_predictions
    + views v_daily_demand, v_temp_sensitivity, v_top_cells
  Local:
    results/csv/*.csv       tables extracted from PostgreSQL
    results/figures/*.png   report figures
    results/stats.txt       statistical test output used in the report

PROJECT LAYOUT
--------------
  run_pipeline.sh                  orchestrates the whole pipeline
  config.env                       all settings (dates, endpoints, credentials)
  docker-compose.yml               MinIO, PostgreSQL, Spark master, 2 Spark workers
  docker/spark/Dockerfile          Spark 3.5.3 + s3a connector + Postgres JDBC driver
  ingest/ingest_divvy.py           dataset 1 -> blob
  ingest/ingest_weather.py         dataset 2 (API) -> blob
  ingest/ingest_crime.py           dataset 3 (API, paged) -> blob
  spark/common.py                  Spark session, s3a config, JDBC writer, grid binning
  spark/01_clean_and_stage.py      cleaning, validation, feature derivation, curated zone
  spark/02_weather_ridership.py    Analysis 1: weather sensitivity (broadcast join, Spark SQL)
  spark/03_crime_ridership.py      Analysis 2: crime exposure per grid cell (window fn, MLlib corr)
  spark/04_demand_model.py         Analysis 3: hourly demand model (MLlib GBT vs linear)
  sql/views.sql                    reporting views in PostgreSQL
  analysis/followup_analysis.py    extraction to CSV, OLS/HAC, Mann-Whitney, Spearman,
                                   Kruskal-Wallis, figures
  tests/smoke_test.sh              offline test of all jobs on synthetic data (no Docker)
  tests/make_synthetic_data.py     generates the synthetic test data

TROUBLESHOOTING
---------------
  - "port is already allocated": stop whatever uses ports 5432/8080/9000/9001.
  - Spark job killed / OutOfMemory: increase Docker's RAM, or shorten the period in config.env.
  - Crime API HTTP 429: add a free Socrata app token to SOCRATA_APP_TOKEN in config.env.
