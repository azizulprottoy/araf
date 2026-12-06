"""
Spark job 3 - Analysis 2: Is local crime exposure associated with how, when
and by whom bike-share is used around a location?

Trips and crimes are both mapped onto a ~550 m grid (binning pattern). Each
dataset is summarised per cell (summarisation pattern) and the two summaries
are joined (reduce-side join). Cells are then ranked into violent-crime
quintiles with a window function (ntile), and rank correlations between the
cell-level metrics are computed with Spark MLlib.

Outputs (PostgreSQL):
  cell_crime_ridership    one row per grid cell with trip and crime metrics
  crime_quintile_summary  ridership behaviour by violent-crime quintile
  cell_correlations       Spearman correlations between cell metrics
"""
from pyspark.sql import functions as F, Window
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.stat import Correlation

from common import get_spark, data_path, write_table, CELL_LAT_DEG, CELL_LON_DEG

spark = get_spark("03_crime_ridership")
MIN_TRIPS = 200   # ignore cells with too few trips to give stable ratios

trips = spark.read.parquet(data_path("curated", "trips"))
crimes = spark.read.parquet(data_path("curated", "crimes"))

# --- Summarise trips per start cell -----------------------------------------
trip_cells = (trips.groupBy(F.col("start_cell").alias("cell_id")).agg(
    F.count("*").alias("trips"),
    F.countDistinct("start_station_name").alias("stations"),
    F.round(F.avg("is_night"), 4).alias("night_share"),
    F.round(1 - F.avg("is_member"), 4).alias("casual_share"),
    F.round(F.avg(F.when(F.col("rideable_type") == "electric_bike", 1).otherwise(0)), 4)
        .alias("ebike_share"),
    F.round(F.avg("duration_min"), 2).alias("avg_duration_min"),
    F.round(F.expr("percentile_approx(distance_km, 0.5)"), 3).alias("median_distance_km")))

# --- Summarise crimes per cell ----------------------------------------------
crime_cells = (crimes.groupBy("cell_id").agg(
    F.count("*").alias("crimes_total"),
    F.sum(F.when(F.col("category") == "violent", 1).otherwise(0)).alias("crimes_violent"),
    F.sum(F.when(F.col("category") == "property", 1).otherwise(0)).alias("crimes_property"),
    F.sum(F.when((F.col("category") == "violent") & (F.col("is_night") == 1), 1).otherwise(0))
        .alias("crimes_violent_night")))

# --- Join (reduce-side) and derive cell centroid -----------------------------
cells = (trip_cells.join(crime_cells, on="cell_id", how="left")
         .fillna(0, subset=["crimes_total", "crimes_violent", "crimes_property",
                            "crimes_violent_night"])
         .filter(F.col("trips") >= MIN_TRIPS)
         .withColumn("lat_idx", F.split("cell_id", "_").getItem(0).cast("int"))
         .withColumn("lon_idx", F.split("cell_id", "_").getItem(1).cast("int"))
         .withColumn("centroid_lat", F.round((F.col("lat_idx") + 0.5) * CELL_LAT_DEG, 5))
         .withColumn("centroid_lon", F.round((F.col("lon_idx") + 0.5) * CELL_LON_DEG, 5))
         .drop("lat_idx", "lon_idx")
         .withColumn("violent_per_1k_trips",
                     F.round(1000 * F.col("crimes_violent") / F.col("trips"), 3)))

# --- Quintiles of violent crime via a window function -----------------------
w = Window.orderBy("crimes_violent")
cells = cells.withColumn("violent_quintile", F.ntile(5).over(w))
cells.cache()
write_table(cells, "cell_crime_ridership")

quintiles = (cells.groupBy("violent_quintile").agg(
    F.count("*").alias("cells"),
    F.min("crimes_violent").alias("min_violent"),
    F.max("crimes_violent").alias("max_violent"),
    F.sum("trips").alias("trips"),
    F.round(F.avg("trips"), 0).alias("avg_trips_per_cell"),
    F.round(F.sum(F.col("night_share") * F.col("trips")) / F.sum("trips"), 4).alias("night_share"),
    F.round(F.sum(F.col("casual_share") * F.col("trips")) / F.sum("trips"), 4).alias("casual_share"),
    F.round(F.sum(F.col("ebike_share") * F.col("trips")) / F.sum("trips"), 4).alias("ebike_share"),
    F.round(F.avg("avg_duration_min"), 2).alias("avg_duration_min"))
    .orderBy("violent_quintile"))
write_table(quintiles, "crime_quintile_summary", partitions=1)

# --- Spearman correlation matrix (MLlib) ------------------------------------
metrics = ["trips", "night_share", "casual_share", "ebike_share", "avg_duration_min",
           "crimes_violent", "crimes_property"]
vec = VectorAssembler(inputCols=metrics, outputCol="v").transform(cells.select(metrics))
matrix = Correlation.corr(vec, "v", method="spearman").head()[0].toArray()
rows = [(a, b, float(round(matrix[i][j], 4)))
        for i, a in enumerate(metrics) for j, b in enumerate(metrics) if i < j]
corr_df = spark.createDataFrame(rows, ["metric_a", "metric_b", "spearman_rho"])
write_table(corr_df, "cell_correlations", partitions=1)

quintiles.show()
spark.stop()
