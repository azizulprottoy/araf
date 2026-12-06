"""
Spark job 2 - Analysis 1: How does weather change bike-share demand, and do
members (commuters) and casual riders respond differently?

Design patterns used:
  - Replicated (broadcast / map-side) join: the small hourly weather table is
    broadcast to every executor and joined to millions of trips without a shuffle.
  - Summarisation (group-by aggregation) and binning of temperature.
  - Spark SQL for the declarative aggregations (second processing language).

Outputs (PostgreSQL):
  hourly_demand         one row per hour of the study period (also saved to curated/)
  weather_band_summary  demand & trip length by temperature band x condition x rider type
  rain_penalty_by_hour  % drop in demand in wet vs dry hours, per hour of day & rider type
"""
from pyspark.sql import functions as F

from common import get_spark, data_path, write_table

spark = get_spark("02_weather_ridership")

trips = spark.read.parquet(data_path("curated", "trips"))
weather = spark.read.parquet(data_path("curated", "weather_hourly"))

# --- Replicated join: attach weather of the start hour to every trip --------
trips_w = trips.join(F.broadcast(weather), on="hour_ts", how="inner")
trips_w = trips_w.withColumn("temp_band", (F.floor(F.col("temp_c") / 5) * 5).cast("int"))
trips_w.createOrReplaceTempView("trips_w")
weather.createOrReplaceTempView("weather")

# --- Hourly demand table: full calendar of hours (zero-ride hours kept) ------
hourly_counts = (trips.groupBy("hour_ts").agg(
    F.count("*").alias("rides_total"),
    F.sum("is_member").alias("rides_member"),
    F.sum(1 - F.col("is_member")).alias("rides_casual"),
    F.round(F.avg("duration_min"), 2).alias("avg_duration_min")))

hourly = (weather.join(hourly_counts, on="hour_ts", how="left")
          .fillna(0, subset=["rides_total", "rides_member", "rides_casual"])
          .withColumn("hour", F.hour("hour_ts"))
          .withColumn("dow", F.dayofweek("hour_ts"))
          .withColumn("is_weekend", F.col("dow").isin(1, 7).cast("int"))
          .withColumn("month_num", F.month("hour_ts"))
          .orderBy("hour_ts"))
hourly.write.mode("overwrite").parquet(data_path("curated", "hourly_demand"))
write_table(hourly, "hourly_demand")

# --- Temperature band x condition x rider type (Spark SQL) ------------------
# "rides per hour" = trips in the cell / number of weather-hours in that cell,
# so bands with few hours are not over-weighted.
band_summary = spark.sql("""
    WITH hours AS (
        SELECT CAST(FLOOR(temp_c / 5) * 5 AS INT) AS temp_band, condition,
               COUNT(*) AS n_hours
        FROM weather GROUP BY 1, 2
    ),
    rides AS (
        SELECT temp_band, condition, member_casual,
               COUNT(*)                       AS rides,
               ROUND(AVG(duration_min), 2)    AS avg_duration_min,
               ROUND(AVG(distance_km), 3)     AS avg_distance_km,
               ROUND(AVG(CASE WHEN rideable_type = 'electric_bike' THEN 1 ELSE 0 END), 3)
                                              AS ebike_share
        FROM trips_w GROUP BY 1, 2, 3
    )
    SELECT r.temp_band, r.condition, r.member_casual, h.n_hours, r.rides,
           ROUND(r.rides / h.n_hours, 2) AS rides_per_hour,
           r.avg_duration_min, r.avg_distance_km, r.ebike_share
    FROM rides r JOIN hours h USING (temp_band, condition)
    ORDER BY temp_band, condition, member_casual
""")
write_table(band_summary, "weather_band_summary", partitions=1)

# --- Rain penalty: compare wet vs dry hours at the same hour-of-day ---------
hourly.createOrReplaceTempView("hourly")
rain_penalty = spark.sql("""
    WITH t AS (
        SELECT hour, is_weekend,
               CASE WHEN precip_mm > 0 OR snow_cm > 0 THEN 'wet' ELSE 'dry' END AS wet,
               rides_member, rides_casual
        FROM hourly
    ),
    agg AS (
        SELECT hour, is_weekend,
               AVG(CASE WHEN wet='dry' THEN rides_member END) AS dry_member,
               AVG(CASE WHEN wet='wet' THEN rides_member END) AS wet_member,
               AVG(CASE WHEN wet='dry' THEN rides_casual END) AS dry_casual,
               AVG(CASE WHEN wet='wet' THEN rides_casual END) AS wet_casual,
               SUM(CASE WHEN wet='wet' THEN 1 ELSE 0 END)     AS wet_hours
        FROM t GROUP BY hour, is_weekend
    )
    SELECT hour, is_weekend, wet_hours,
           ROUND(dry_member, 2) AS dry_member, ROUND(wet_member, 2) AS wet_member,
           ROUND(100 * (wet_member - dry_member) / dry_member, 1) AS member_pct_change,
           ROUND(dry_casual, 2) AS dry_casual, ROUND(wet_casual, 2) AS wet_casual,
           ROUND(100 * (wet_casual - dry_casual) / dry_casual, 1) AS casual_pct_change
    FROM agg ORDER BY is_weekend, hour
""")
write_table(rain_penalty, "rain_penalty_by_hour", partitions=1)

band_summary.show(10)
spark.stop()
