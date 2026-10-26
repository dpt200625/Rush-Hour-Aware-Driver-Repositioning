# Stage 1 · Data Audit & EDA

Full analysis: [`notebooks/01_data_audit_eda.ipynb`](../../notebooks/01_data_audit_eda.ipynb). Figures are in [`figures/`](figures) and every table behind them is in [`tables/`](tables).

## Workflow

```
Acquire ─► Understand ─► Assess quality ─► Explore ─► Prepare ─► Conclude
4 files     fields,       completeness,     demand,     drop /     findings,
+ zones     roles,        coverage,         supply,     fix        Gate 1
            zones         validity,         speed,                 decisions
                          uniqueness        other fields
                                            (train only)
```

Quality checks use all months. Pattern exploration uses only the warm-up and train periods (until 2024-05-15), so the validation and test periods stay unseen. The Gate 1 decisions taken after this audit are applied throughout.

## Data at a glance

| | |
|---|---|
| Raw trips | 81,841,590 (Mar–Jun 2024, 4 files, 1.97 GB) |
| Clean trips | 81,119,084 (722,506 rows removed, 0.88 %) |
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
| Validity: time order | 0.88 % of trips have the request after the pickup | drop (reserved rides, see below) |
| Consistency | `trip_time` ≠ drop-off − pickup for 0.05 %: the 10 March DST switch (−3600 s) and 1 s rounding | use `trip_time` for durations |
| Uniqueness | 1 exact duplicate | keep one copy |
| Outliers | Rare long trips (p99.9 = 109 min, 53 miles) | keep; use robust statistics |

**Request after pickup = reserved rides.** The rate is about 0.9 % in every month, including April–June, which have no clock change, and no gap is exactly one hour, so this is not daylight saving. 96 % of the Uber cases have a request time on an exact 5-minute mark, and in 99.99 % the driver was on scene before the "request". These trips are longer ($48 vs $19) and peak at 3–6 am. The request field holds the scheduled pickup time, and the driver arrived early.

![Request after pickup](figures/fig03_request_after_pickup.png)

## Key patterns (train period)

**Two workday peaks.** Manhattan requests reach 6.9 k per 30 min at 08:30 (AM rush) and 8.3 k around 18:00 (PM rush), then stay high until 22:30. Weekends have no morning peak.

![Time of day](figures/fig05_time_of_day.png)

| Segment (workdays) | Requests / 30 min | Requests / drop-off |
|---|---:|---:|
| night 00–07 | 2,090 | 1.23 |
| **AM rush 07–09** | 6,068 | 1.09 |
| midday 09–17 | 5,631 | 1.04 |
| **PM rush 17–19** | 7,916 | 1.10 |
| evening 19–24 | 7,769 | 1.16 |
| weekend / holiday | 5,944 | 1.08 |

**AM and PM rush are mirror images.** Zone net rates (requests − drop-offs) in the two windows are negatively correlated (Spearman −0.46), and 39 of 66 zones change sign. Midtown Center absorbs 595 more drop-offs than requests per hour in the morning and lacks 265 drivers per hour in the evening. Pooled into one "rush" group it would show −165 per hour and hide the evening shortage, so the two windows are always reported separately.

![Net flow](figures/fig06_net_flow_maps.png)

**Speed depends on the hour, not on rush hour as such.** Median speed is about 13 mph at night, 9.3 in AM rush, 7.6 midday (the slowest period), 7.9 in PM rush and 9.8 in the evening. Waits are longest in the rush windows and the evening (p90 ≈ 8–8.6 min, vs 6.4 midday).

![Speed and wait](figures/fig07_speed_and_wait.png)

**Other raw columns.** Driver approach time (`on_scene − request`, Uber only) rises from 2.1 min midday to about 3.0 min in the rush windows. Within each rush window, zones with a larger request surplus have longer approaches (Spearman 0.55 AM, 0.32 PM). It is a candidate feature for Stage 3. Fares show no rush premium at the median, and the shared, wheelchair and Access-A-Ride flags are too rare to matter.

## Data preparation

| Type | Rule | Rows |
|---|---|---:|
| Drop | pickup outside its file month | 0 |
| Drop | drop-off not after pickup, or `trip_time ≤ 0` | 7 |
| Drop | request after pickup (reserved rides) | 721,408 |
| Drop | both zones unknown (264/265) | 1,090 |
| Drop | exact duplicate | 1 |
| Fix | one zone unknown → `NULL` | 3,328,986 fields |

Outputs, written to `<data_root>/interim/`:

- `trips_clean.parquet`: `provider, request_datetime, pickup_datetime, dropoff_datetime, pu_zone, do_zone, trip_miles, trip_time`, sorted by pickup time (1.04 GB).
- `zones.parquet`: zone ID, borough, name, centroid (km), area (km²), `in_study`.

## Gate 1 decisions (2026-10-27)

| Topic | Decision |
|---|---|
| Request after pickup | Drop the trip |
| Evaluation segments | AM rush 07–09 and PM rush 17–19 (separately and pooled); normal = all other workday hours, also reported as night / midday / evening; weekends and holidays separately |
| Task | Binary "best candidate" classification + ranking; one XGBoost regressor as a reference |
| Label | Net demand (requests − drop-offs); raw requests as a sensitivity check |
