-- ---------------------------------------------------------------------------
-- Reporting views created in PostgreSQL after the Spark jobs have written
-- their result tables. Used by the follow-up analysis and for quick checks
-- in the demo video (psql).
-- ---------------------------------------------------------------------------

-- Daily totals with daily weather, for time-series plots
CREATE OR REPLACE VIEW v_daily_demand AS
SELECT DATE(hour_ts)                 AS day,
       SUM(rides_total)              AS rides,
       SUM(rides_member)             AS rides_member,
       SUM(rides_casual)             AS rides_casual,
       ROUND(AVG(temp_c)::numeric, 1) AS mean_temp_c,
       ROUND(SUM(precip_mm)::numeric, 1) AS precip_mm,
       ROUND(SUM(snow_cm)::numeric, 1)   AS snow_cm
FROM hourly_demand
GROUP BY DATE(hour_ts)
ORDER BY day;

-- Casual vs member sensitivity to temperature (dry hours only)
CREATE OR REPLACE VIEW v_temp_sensitivity AS
SELECT temp_band,
       MAX(CASE WHEN member_casual = 'member' THEN rides_per_hour END) AS member_rides_per_hour,
       MAX(CASE WHEN member_casual = 'casual' THEN rides_per_hour END) AS casual_rides_per_hour,
       SUM(n_hours) / 2                                                 AS n_hours
FROM weather_band_summary
WHERE condition = 'dry'
GROUP BY temp_band
ORDER BY temp_band;

-- Top 20 busiest cells and their crime context
CREATE OR REPLACE VIEW v_top_cells AS
SELECT cell_id, centroid_lat, centroid_lon, trips, crimes_violent,
       violent_per_1k_trips, night_share, casual_share, violent_quintile
FROM cell_crime_ridership
ORDER BY trips DESC
LIMIT 20;
