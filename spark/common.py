"""
Shared utilities for all PySpark jobs:
  - building a SparkSession configured for the MinIO (s3a) blob store
  - resolving raw / curated data paths
  - writing result DataFrames directly to PostgreSQL over JDBC

Two run modes, selected with environment variables:
  RUN_MODE=cluster (default) : read/write s3a://<bucket>, write results to Postgres
  RUN_MODE=colab             : Google Colab. Read/write the mounted Google Drive
                               folder DATA_ROOT (blob store), Spark on the Colab VM,
                               results to the PostgreSQL server installed in Colab.
  RUN_MODE=local             : read/write a local folder (DATA_ROOT) and write
                               results as Parquet to OUTPUT_DIR. Used only for the
                               offline smoke test with synthetic data.
"""
import os

from pyspark.sql import SparkSession, DataFrame, functions as F

RUN_MODE = os.environ.get("RUN_MODE", "cluster")

# Approx. 550 m x 550 m grid cells at Chicago's latitude (41.9 N).
# 0.005 deg latitude ~ 556 m ; 0.0067 deg longitude ~ 555 m.
CELL_LAT_DEG = 0.005
CELL_LON_DEG = 0.0067

# Bounding box of the City of Chicago, used to drop corrupt coordinates
CHI_LAT = (41.60, 42.10)
CHI_LON = (-87.95, -87.50)


def get_spark(app_name: str) -> SparkSession:
    builder = SparkSession.builder.appName(app_name) \
        .config("spark.sql.session.timeZone", "UTC") \
        .config("spark.sql.shuffle.partitions", os.environ.get("SHUFFLE_PARTITIONS", "16")) \
        .config("spark.sql.adaptive.enabled", "true")
    if RUN_MODE == "local":
        builder = builder.master("local[*]")
    elif RUN_MODE == "colab":
        builder = builder.master("local[*]") \
            .config("spark.driver.memory", os.environ.get("DRIVER_MEMORY", "8g")) \
            .config("spark.jars", os.environ["JDBC_JAR"])
    else:
        # All timestamps are treated as naive Chicago wall-clock times; using UTC
        # as the session zone avoids silent DST shifts during parsing.
        builder = builder \
            .config("spark.hadoop.fs.s3a.endpoint", os.environ["S3_ENDPOINT_SPARK"]) \
            .config("spark.hadoop.fs.s3a.access.key", os.environ["S3_ACCESS_KEY"]) \
            .config("spark.hadoop.fs.s3a.secret.key", os.environ["S3_SECRET_KEY"]) \
            .config("spark.hadoop.fs.s3a.path.style.access", "true") \
            .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false") \
            .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem") \
            .config("spark.hadoop.fs.s3a.aws.credentials.provider",
                    "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider")
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def data_path(*parts: str) -> str:
    """Path inside the data lake, e.g. data_path('raw', 'divvy')."""
    if RUN_MODE in ("local", "colab"):
        root = os.environ["DATA_ROOT"]
    else:
        root = f"s3a://{os.environ['S3_BUCKET']}"
    return "/".join([root.rstrip("/")] + list(parts))


def write_table(df: DataFrame, table: str, partitions: int = 4) -> None:
    """
    Write a result DataFrame to the output database.
    Spark executors open parallel JDBC connections (one per partition) and
    insert directly into PostgreSQL - no intermediate files.
    """
    df = df.repartition(partitions)
    if RUN_MODE == "local":
        out = os.path.join(os.environ["OUTPUT_DIR"], table)
        df.write.mode("overwrite").parquet(out)
        print(f"[sink] wrote {table} -> {out}")
        return
    (df.write.format("jdbc")
       .option("url", os.environ["PG_JDBC_URL"])
       .option("dbtable", table)
       .option("user", os.environ["PG_USER"])
       .option("password", os.environ["PG_PASSWORD"])
       .option("driver", "org.postgresql.Driver")
       .option("batchsize", 10000)
       .mode("overwrite")
       .save())
    print(f"[sink] wrote {table} -> PostgreSQL")


def add_grid_cell(df: DataFrame, lat_col: str, lon_col: str, out_col: str = "cell_id") -> DataFrame:
    """Binning pattern: map a coordinate to a ~550 m square grid cell id."""
    return df.withColumn(
        out_col,
        F.concat_ws("_",
                    F.floor(F.col(lat_col) / CELL_LAT_DEG).cast("int"),
                    F.floor(F.col(lon_col) / CELL_LON_DEG).cast("int")))


def in_chicago(lat_col: str, lon_col: str):
    return (F.col(lat_col).between(*CHI_LAT)) & (F.col(lon_col).between(*CHI_LON))
