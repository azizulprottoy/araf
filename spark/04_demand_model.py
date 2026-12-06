"""
Spark job 4 - Analysis 3: How well can weather + calendar features predict
hourly city-wide bike-share demand, and which features matter most?

Uses Spark MLlib. A chronological train/test split (first 75% of hours train,
last 25% test) avoids leaking future information into training. Two models are
compared: a linear-regression baseline and a gradient-boosted tree regressor.

Outputs (PostgreSQL):
  model_metrics       RMSE / MAE / R2 per model on the hold-out period
  feature_importance  GBT feature importances
  hourly_predictions  actual vs predicted rides for each test hour
"""
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import VectorAssembler, OneHotEncoder
from pyspark.ml.regression import GBTRegressor, LinearRegression
from pyspark.sql import functions as F

from common import get_spark, data_path, write_table

spark = get_spark("04_demand_model")

hourly = spark.read.parquet(data_path("curated", "hourly_demand")) \
    .withColumn("label", F.col("rides_total").cast("double")) \
    .withColumn("ts_epoch", F.unix_timestamp("hour_ts"))

# Chronological split at the 75th percentile of time
cutoff = hourly.approxQuantile("ts_epoch", [0.75], 0.0)[0]
train = hourly.filter(F.col("ts_epoch") <= cutoff).cache()
test = hourly.filter(F.col("ts_epoch") > cutoff).cache()
print(f"[model] train hours={train.count():,} test hours={test.count():,}")

NUMERIC = ["temp_c", "feels_like_c", "precip_mm", "snow_cm", "wind_kmh",
           "humidity", "cloud_cover", "hour", "dow", "is_weekend", "month_num"]

# Tree model: raw numeric features (trees capture non-linear hour/temp effects)
gbt_pipe = Pipeline(stages=[
    VectorAssembler(inputCols=NUMERIC, outputCol="features"),
    GBTRegressor(featuresCol="features", labelCol="label", maxIter=80, maxDepth=6,
                 stepSize=0.1, seed=42)])

# Linear baseline: one-hot hour and day-of-week so it is a fair comparison
lr_pipe = Pipeline(stages=[
    OneHotEncoder(inputCols=["hour", "dow"], outputCols=["hour_oh", "dow_oh"]),
    VectorAssembler(inputCols=["temp_c", "precip_mm", "snow_cm", "wind_kmh",
                               "humidity", "is_weekend", "hour_oh", "dow_oh"],
                    outputCol="features"),
    LinearRegression(featuresCol="features", labelCol="label", regParam=0.1)])

metrics, preds_out = [], None
for name, pipe in [("linear_regression", lr_pipe), ("gbt_regressor", gbt_pipe)]:
    model = pipe.fit(train)
    preds = model.transform(test).withColumn("prediction",
                                             F.greatest(F.col("prediction"), F.lit(0.0)))
    row = [name, train.count(), test.count()]
    for m in ["rmse", "mae", "r2"]:
        row.append(float(RegressionEvaluator(labelCol="label", predictionCol="prediction",
                                             metricName=m).evaluate(preds)))
    metrics.append(tuple(row))
    print(f"[model] {name}: rmse={row[3]:.1f} mae={row[4]:.1f} r2={row[5]:.3f}")
    if name == "gbt_regressor":
        importances = model.stages[-1].featureImportances.toArray()
        fi = spark.createDataFrame(
            sorted([(f, float(i)) for f, i in zip(NUMERIC, importances)], key=lambda x: -x[1]),
            ["feature", "importance"])
        write_table(fi, "feature_importance", partitions=1)
        preds_out = preds.select("hour_ts", F.col("label").alias("actual_rides"),
                                 F.round("prediction", 1).alias("predicted_rides"),
                                 "temp_c", "precip_mm", "hour", "is_weekend")

write_table(spark.createDataFrame(metrics, ["model", "train_hours", "test_hours",
                                            "rmse", "mae", "r2"]),
            "model_metrics", partitions=1)
write_table(preds_out, "hourly_predictions")
spark.stop()
