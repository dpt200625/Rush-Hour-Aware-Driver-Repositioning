# Stage 2 · Aggregation & Travel Time

Full analysis: [`notebooks/02_aggregation_travel_time.ipynb`](../../notebooks/02_aggregation_travel_time.ipynb). Figures are in [`figures/`](figures), tables in [`tables/`](tables).

## What this stage produces

| Output (`<data_root>/processed/`) | Rows | Content |
|---|---:|---|
| `zone_events_1min.parquet` | 9.97 M | requests and drop-offs per study zone and minute, all four months |
| `candidate_travel_time.parquet` | 34,848 | stay + 10 nearest study zones per origin, with τ per hour and day type |
| `zone_approach_30min.parquet` | 377 k | median Uber driver approach time per zone and 30-min bin of driver arrival |

Counts cover all months, because counting fits nothing. τ is fitted on warm-up + train only. Approach times are binned by the driver's arrival on scene, when they become known; binned by request time, 11.4 % of the values in the bin before *t* would only be known after *t*.

## Candidates

Each origin keeps itself (*stay*) and its nearest Manhattan zones; the model uses K = 7 (median reach 1.6 km, max 6.9 km at the edges).

![Candidates](figures/fig01_candidate_examples.png)

## Travel time

τ = detour(origin, destination) × distance / speed(hour, day type), using trip-level medians, so no minimum-count threshold is needed. All 660 candidate pairs have trips. The trip-weighted error against the observed cell medians is 0.85 min, and 93 % of well-observed cells are within 2 min. Midday is the slowest period: the median τ is 10 min midday and in PM rush, 8 min in AM rush and the evening, and 6 min at night.

![Speed and tau check](figures/fig02_speed_and_tau_check.png)

## Net label audit (training states)

140,254 decision states (98.4 % of the zone × 30-min grid) keep a full candidate set.

| | Net (label) | Raw (sensitivity) |
|---|---:|---:|
| Label = busiest candidate zone | 28 % (PM rush 15 %) | 60 % (PM rush 67 %) |
| Label = stay | 11 % | 10 % |
| Same label as the other variant | 42 % | 42 % |

Ties at the top occur in 3.1 % of states, and every candidate is negative in 1.8 %. The net label is not dominated by the busiest zone, and it differs most from raw in PM rush.

![Label vs busiest zone](figures/fig03_label_vs_busiest_zone.png)
