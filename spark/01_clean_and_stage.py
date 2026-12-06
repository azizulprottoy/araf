"""
Spark job 1 - Clean and stage all three raw datasets.

Reads raw files from blob storage, applies validation / filtering, derives
analysis features and writes curated, month-partitioned Parquet back to the
blob store (curated/ zone). Data-quality counts are written to PostgreSQL.

  raw/divvy/*.csv     (structured CSV)        -> curated/trips
  raw/weather/*.json  (semi-structured JSON)  -> curated/weather_hourly
  raw/crime/*.json    (semi-structured JSON)  -> curated/crimes
"""
from pyspark.sql import functions as F

from common import get_spark, data_path, write_table, add_grid_cell, in_chicago

spark = get_spark("01_clean_and_stage")
quality = []  # (dataset, stage, rows) tuples for the data_quality table

# ---------------------------------------------------------------------------
# 1. Divvy trips
# ---------------------------------------------------------------------------
trips_raw = (spark.read.option("header", True).option("inferSchema", False)
             .csv(data_path("raw", "divvy", "*.csv")))
n_raw = trips_raw.count()
quality.append(("divvy", "raw", n_raw))

trips = (trips_raw
         .withColumn("started_at", F.to_timestamp("started_at"))
         .withColumn("ended_at", F.to_timestamp("ended_at"))
         .withColumn("start_lat", F.col("start_lat").cast("double"))
         .withColumn("start_lng", F.col("start_lng").cast("double"))
         .withColumn("end_lat", F.col("end_lat").cast("double"))
         .withColumn("end_lng", F.col("end_lng").cast("double"))
         .dropna(subset=["ride_id", "started_at", "ended_at", "start_lat", "start_lng"]))

# Deduplicate on the natural key (some monthly files overlap at boundaries)
trips = trips.dropDuplicates(["ride_id"])
quality.append(("divvy", "after_null_and_dedupe", trips.count()))

trips = trips.withColumn(
    "duration_min",
    (F.unix_timestamp("ended_at") - F.unix_timestamp("started_at")) / 60.0)

# Filtering pattern: remove test rides / clock errors (<1 min) and
# lost / unreturned bikes (>24 h), and coordinates outside the city.
trips = trips.filter(F.col("duration_min").between(1, 1440)) \
             .filter(in_chicago("start_lat", "start_lng"))

# Haversine distance (km) between start and end points; null if no end coords
R = 6371.0
trips = trips.withColumn(
    "distance_km",
    2 * R * F.asin(F.sqrt(
        F.pow(F.sin(F.radians(F.col("end_lat") - F.col("start_lat")) / 2), 2) +
        F.cos(F.radians("start_lat")) * F.cos(F.radians("end_lat")) *
        F.pow(F.sin(F.radians(F.col("end_lng") - F.col("start_lng")) / 2), 2))))

trips = (trips
         .withColumn("hour_ts", F.date_trunc("hour", "started_at"))
         .withColumn("start_hour", F.hour("started_at"))
         .withColumn("dow", F.dayofweek("started_at"))          # 1=Sun..7=Sat
         .withColumn("is_weekend", F.col("dow").isin(1, 7).cast("int"))
         .withColumn("month", F.date_format("started_at", "yyyy-MM"))
         .withColumn("is_night", ((F.col("start_hour") >= 20) | (F.col("start_hour") < 6)).cast("int"))
         .withColumn("is_member", (F.col("member_casual") == "member").cast("int")))
trips = add_grid_cell(trips, "start_lat", "start_lng", "start_cell")

trips = trips.select("ride_id", "rideable_type", "member_casual", "is_member",
                     "started_at", "ended_at", "hour_ts", "start_hour", "dow",
                     "is_weekend", "is_night", "month", "duration_min", "distance_km",
                     "start_station_name", "start_lat", "start_lng", "start_cell",
                     "end_lat", "end_lng")
trips.write.mode("overwrite").partitionBy("month").parquet(data_path("curated", "trips"))
n_clean = spark.read.parquet(data_path("curated", "trips")).count()
quality.append(("divvy", "curated", n_clean))
print(f"[trips] raw={n_raw:,} curated={n_clean:,}")

# ---------------------------------------------------------------------------
# 2. Weather - flatten Open-Meteo's parallel arrays into one row per hour
# ---------------------------------------------------------------------------
w_raw = spark.read.option("multiLine", True).json(data_path("raw", "weather", "*.json"))
h = "hourly"
weather = (w_raw
           .select(F.explode(F.arrays_zip(
               F.col(f"{h}.time").alias("time"),
               F.col(f"{h}.temperature_2m").alias("temp_c"),
               F.col(f"{h}.apparent_temperature").alias("feels_like_c"),
               F.col(f"{h}.precipitation").alias("precip_mm"),
               F.col(f"{h}.rain").alias("rain_mm"),
               F.col(f"{h}.snowfall").alias("snow_cm"),
               F.col(f"{h}.wind_speed_10m").alias("wind_kmh"),
               F.col(f"{h}.relative_humidity_2m").alias("humidity"),
               F.col(f"{h}.cloud_cover").alias("cloud_cover"))).alias("r"))
           .select("r.*")
           .withColumn("hour_ts", F.to_timestamp("time", "yyyy-MM-dd'T'HH:mm"))
           .drop("time")
           .dropna(subset=["hour_ts", "temp_c"]))
# DST "fall back" produces a repeated local hour - keep one row per hour
weather = weather.dropDuplicates(["hour_ts"])
weather = weather.withColumn(
    "condition",
    F.when(F.col("snow_cm") > 0, "snow")
     .when(F.col("precip_mm") >= 2.5, "heavy_rain")
     .when(F.col("precip_mm") > 0, "light_rain")
     .otherwise("dry"))
weather.write.mode("overwrite").parquet(data_path("curated", "weather_hourly"))
quality.append(("weather", "curated", weather.count()))

# ---------------------------------------------------------------------------
# 3. Crimes
# ---------------------------------------------------------------------------
c_raw = spark.read.option("multiLine", True).json(data_path("raw", "crime", "*.json"))
quality.append(("crime", "raw", c_raw.count()))

VIOLENT = ["HOMICIDE", "ASSAULT", "BATTERY", "ROBBERY", "CRIMINAL SEXUAL ASSAULT",
           "CRIM SEXUAL ASSAULT", "KIDNAPPING", "HUMAN TRAFFICKING"]
PROPERTY = ["THEFT", "BURGLARY", "MOTOR VEHICLE THEFT", "CRIMINAL DAMAGE", "ARSON"]

crimes = (c_raw
          .withColumn("crime_ts", F.to_timestamp(F.substring("date", 1, 19), "yyyy-MM-dd'T'HH:mm:ss"))
          .withColumn("latitude", F.col("latitude").cast("double"))
          .withColumn("longitude", F.col("longitude").cast("double"))
          .dropna(subset=["id", "crime_ts", "latitude", "longitude"])
          .dropDuplicates(["id"])
          .filter(in_chicago("latitude", "longitude"))
          .withColumn("crime_hour", F.hour("crime_ts"))
          .withColumn("is_night", ((F.col("crime_hour") >= 20) | (F.col("crime_hour") < 6)).cast("int"))
          .withColumn("category",
                      F.when(F.col("primary_type").isin(VIOLENT), "violent")
                       .when(F.col("primary_type").isin(PROPERTY), "property")
                       .otherwise("other")))
crimes = add_grid_cell(crimes, "latitude", "longitude", "cell_id")
crimes = crimes.select("id", "crime_ts", "crime_hour", "is_night", "primary_type",
                       "category", "community_area", "latitude", "longitude", "cell_id")
crimes.write.mode("overwrite").parquet(data_path("curated", "crimes"))
quality.append(("crime", "curated", crimes.count()))

# ---------------------------------------------------------------------------
# Data quality summary -> PostgreSQL
# ---------------------------------------------------------------------------
dq = spark.createDataFrame(quality, ["dataset", "stage", "row_count"])
dq.show(truncate=False)
write_table(dq, "data_quality", partitions=1)
spark.stop()
