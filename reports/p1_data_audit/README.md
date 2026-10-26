# Stage 1 · Data Audit & EDA

Full analysis: [`notebooks/01_data_audit_eda.ipynb`](../../notebooks/01_data_audit_eda.ipynb). Figures are in [`figures/`](figures) and every table behind them is in [`tables/`](tables).

## Workflow

```
Acquire ─► Understand ─► Assess quality ─► Explore ─► Prepare ─► Conclude
4 files     fields,       completeness,     demand,     drop /     findings,
+ zones     roles,        coverage,         supply,     fix /      open
            zones         validity,         speed       flag       questions
                          uniqueness        (train only)
```

Quality checks use all months. Pattern exploration uses only the warm-up and train periods (until 2024-05-15), so the validation and test periods stay unseen.

## Data at a glance

| | |
|---|---|
| Raw trips | 81,841,590 (Mar–Jun 2024, 4 files, 1.97 GB) |
| Clean trips | 81,840,480 (1,110 rows removed) |
| Providers | Uber 73–75 %, Lyft 25–27 % |
| Coverage | 122 / 122 days, 517 k–884 k trips per day |
| Study area | 66 Manhattan zones, 58 km² |

![Study area](figures/fig01_study_area.png)

## Data quality

| Dimension | Result | Action |
|---|---|---|
| Completeness | No missing values in the 8 fields used | none |
| Coverage | All days present; ~3 k requests per month fall in the previous month | drop label windows past the data range |
| Validity: zones | 4.1 % of drop-offs and < 0.01 % of pickups in zone 264/265 | zone → `NULL`; drop the row if both ends are unknown |
| Validity: time order | 0.88 % of trips have the request after the pickup (median gap 7 min; Lyft 1.66 %, Uber 0.62 %) | keep the trip; `request_valid = false` |
| Consistency | `trip_time` ≠ drop-off − pickup for 0.05 %: the 10 March DST switch (−3600 s) and 1 s rounding | use `trip_time` for durations |
| Uniqueness | 1 exact duplicate | keep one copy |
| Outliers | Rare long trips (p99.9 = 109 min, 53 miles) | keep; use robust statistics |

![Daily volume](figures/fig02_daily_volume.png)

## Key patterns (train period, workdays)

**Demand peaks in the evening.** Manhattan requests in the rush window (17:00–19:00) are 1.5× those in the normal window (10:00–12:00). After 19:00, drop-offs fall behind requests, and the gap is widest at 20:00–22:00.

![Time of day](figures/fig04_time_of_day.png)

**The supply–demand balance flips between windows.** Midtown Center goes from 232 more drop-offs than requests per hour (normal) to 268 more requests than drop-offs per hour (rush). 27 of 66 zones switch from a driver surplus to a request surplus. Raw demand rankings barely move (Spearman 0.93), and the top 10 zones hold 31 % of rush requests.

![Net flow](figures/fig06_net_flow_maps.png)

**Rush and normal hours move at the same speed.** The median speed is about 7.7–7.9 mph in both windows and 14 mph at night. Travel time τ must depend on the hour, but the difference between the windows comes from demand. Waits are longer in rush hour (median 3.9 vs 2.9 min).

![Speed and wait](figures/fig07_speed_and_wait.png)

## Data preparation

| Type | Rule | Rows |
|---|---|---:|
| Drop | pickup outside its file month | 0 |
| Drop | drop-off not after pickup, or `trip_time ≤ 0` | 7 |
| Drop | both zones unknown (264/265) | 1,102 |
| Drop | exact duplicate | 1 |
| Fix | one zone unknown → `NULL` | 3,376,570 fields |
| Flag | request after pickup → `request_valid = false` | 721,396 |

Outputs, written to `<data_root>/interim/`:

- `trips_clean.parquet`: `provider, request_datetime, pickup_datetime, dropoff_datetime, request_valid, pu_zone, do_zone, trip_miles, trip_time`, sorted by pickup time (1.05 GB).
- `zones.parquet`: zone ID, borough, name, centroid (km), area (km²), `in_study`.

## Open questions for Gate 1

1. Should trips with `request_valid = false` (0.88 %) be excluded from the label counts, or counted at their pickup time?
2. Should the rush window stay at 17:00–19:00, or extend into the 19:00–22:30 plateau?
3. Should the label be the raw request count or the net demand (requests − drop-offs)?
