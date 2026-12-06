"""
Generates a small synthetic data lake with the SAME file formats and schemas as
the real sources (Divvy CSV, Open-Meteo JSON, Socrata crime JSON). Used only
by tests/smoke_test.sh to check the Spark code end-to-end without Docker or
internet access. Not used in the real analysis.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

root = sys.argv[1]
rng = np.random.default_rng(7)
for d in ("raw/divvy", "raw/weather", "raw/crime"):
    os.makedirs(os.path.join(root, d), exist_ok=True)

hours = pd.date_range("2024-01-01", "2024-06-30 23:00", freq="h")
doy = hours.dayofyear.values
temp = -5 + 25 * (doy / 182) + 5 * np.sin((hours.hour.values - 9) / 24 * 2 * np.pi) \
       + rng.normal(0, 3, len(hours))
precip = np.where(rng.random(len(hours)) < 0.12, rng.gamma(1.2, 1.5, len(hours)), 0)
snow = np.where((temp < 0) & (precip > 0), precip * 0.7, 0)
weather = {"latitude": 41.88, "longitude": -87.63, "hourly": {
    "time": [t.strftime("%Y-%m-%dT%H:%M") for t in hours],
    "temperature_2m": temp.round(1).tolist(),
    "apparent_temperature": (temp - 2).round(1).tolist(),
    "precipitation": precip.round(1).tolist(), "rain": (precip - snow).round(1).tolist(),
    "snowfall": snow.round(2).tolist(),
    "wind_speed_10m": rng.gamma(3, 5, len(hours)).round(1).tolist(),
    "relative_humidity_2m": rng.integers(30, 100, len(hours)).tolist(),
    "cloud_cover": rng.integers(0, 100, len(hours)).tolist()}}
with open(os.path.join(root, "raw/weather/open_meteo_test.json"), "w") as fh:
    json.dump(weather, fh)

# Station grid with a "hotspot" structure so crimes and trips correlate
stations = pd.DataFrame({"lat": rng.uniform(41.75, 41.98, 120), "lng": rng.uniform(-87.75, -87.58, 120)})
stations["name"] = [f"Station {i}" for i in range(len(stations))]
stations["pop"] = rng.pareto(1.5, len(stations)) + 0.2
stations["crime"] = rng.pareto(1.2, len(stations)) + 0.1

hour_profile = np.array([1, .5, .3, .2, .3, .8, 2, 5, 7, 4, 3, 3.5, 4, 4, 4, 5, 7, 9, 7, 5, 3.5, 2.5, 2, 1.5])
rate = hour_profile[hours.hour] * np.clip((temp + 8) / 20, 0.05, None) * np.where(precip > 0, 0.55, 1) * 6
counts = rng.poisson(rate)
rows = []
for ts, n in zip(hours, counts):
    if n == 0:
        continue
    st = stations.sample(n, replace=True, weights="pop", random_state=int(rng.integers(1e9)))
    member = rng.random(n) < (0.75 if ts.dayofweek < 5 else 0.5)
    start = ts + pd.to_timedelta(rng.integers(0, 3600, n), unit="s")
    dur = rng.gamma(2, 6, n) * np.where(member, 1, 1.6) + 0.5
    for i in range(n):
        s = st.iloc[i]
        rows.append({
            "ride_id": f"R{len(rows):09d}",
            "rideable_type": rng.choice(["classic_bike", "electric_bike"]),
            "started_at": start[i].strftime("%Y-%m-%d %H:%M:%S"),
            "ended_at": (start[i] + pd.Timedelta(minutes=float(dur[i]))).strftime("%Y-%m-%d %H:%M:%S"),
            "start_station_name": s["name"], "start_station_id": s["name"][8:],
            "end_station_name": "", "end_station_id": "",
            "start_lat": round(s.lat, 6), "start_lng": round(s.lng, 6),
            "end_lat": round(s.lat + rng.normal(0, 0.01), 6), "end_lng": round(s.lng + rng.normal(0, 0.01), 6),
            "member_casual": "member" if member[i] else "casual"})
trips = pd.DataFrame(rows)
trips = pd.concat([trips, trips.head(50)])  # duplicates to exercise dedupe
trips["month"] = trips.started_at.str[:7].str.replace("-", "")
for ym, g in trips.groupby("month"):
    g.drop(columns="month").to_csv(os.path.join(root, f"raw/divvy/{ym}-divvy-tripdata.csv"), index=False)
print(f"trips: {len(trips):,}")

types = ["BATTERY", "THEFT", "ASSAULT", "ROBBERY", "BURGLARY", "NARCOTICS", "CRIMINAL DAMAGE"]
cr = []
for i in range(30000):
    s = stations.sample(1, weights="crime", random_state=int(rng.integers(1e9))).iloc[0]
    ts = hours[rng.integers(len(hours))] + pd.Timedelta(seconds=int(rng.integers(3600)))
    cr.append({"id": str(10_000_000 + i), "date": ts.strftime("%Y-%m-%dT%H:%M:%S.000"),
               "primary_type": rng.choice(types), "description": "x", "location_description": "STREET",
               "arrest": bool(rng.random() < .2), "domestic": False, "community_area": "8",
               "latitude": str(round(s.lat + rng.normal(0, .004), 6)),
               "longitude": str(round(s.lng + rng.normal(0, .004), 6))})
for p in range(3):
    with open(os.path.join(root, f"raw/crime/page_{p:04d}.json"), "w") as fh:
        json.dump(cr[p * 10000:(p + 1) * 10000], fh)
print("crimes: 30,000")
