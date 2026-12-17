# Stage 3 · Modelling Table

Full analysis: [`notebooks/03_modelling_table.ipynb`](../../notebooks/03_modelling_table.ipynb). Figures are in [`figures/`](figures), tables in [`tables/`](tables).

## What this stage produces

| Output (`<data_root>/processed/`) | Rows | Content |
|---|---:|---|
| `modelling_table.parquet` | 2.09 M | one row per (decision state, candidate up to rank 10): ids, split, segment, raw / net targets and 34 past-only features (28 in V1, 6 added in Stage 5) |

Train and validation are built now. The test month is built for the final run, after τ is refitted on warm-up + train + val, and stays sealed until Gate 2. `candidate_view(table, cfg, k)` cuts the table to K candidates and adds the within-state features and the `best_net` / `best_raw` labels, so K = 5, 7 and 10 share one table.

| Split | Days | States | % of zone × 30-min grid | AM rush | PM rush | Weekend / holiday |
|---|---:|---:|---:|---:|---:|---:|
| train | 45 | 140,254 | 98.4 | 8,651 | 8,643 | 37,507 |
| val | 16 | 49,928 | 98.5 | 2,893 | 2,886 | 15,648 |

Each rush window holds only about 2.9 k validation states, so its confidence intervals will be wide. Validation also has more weekend / holiday states (31 % against 27 %) because it includes Memorial Day, so results are compared per segment.

## Features

Every feature at decision time *t* uses events before *t* only.

| Group | Examples | Meaning |
|---|---|---|
| Candidate, recent | `dest_net_30`, `dest_req_60`, `dest_net_trend` | requests, drop-offs and net at the candidate in the last 30 / 60 / 120 min |
| Candidate, history | `dest_hist_net`, `dest_prev_net` | net in the arrival window on the same-type days of the last 28 days (mean), and on the latest such day |
| Candidate, history (V2) | `dest_hist_dow_net`, `dest_hist_net_recent`, `dest_hist_net_std`, `dest_hist_net_before` | added in Stage 5: same weekday only, recency-weighted (half-life 7 days), spread across days, and the windows next to the arrival window (6 features) |
| Origin, recent | `origin_net_30`, `origin_drop_30` | the same at the origin |
| Approach | `dest_approach` | median Uber approach time of drivers arriving in the last 30 min |
| Geometry, calendar | `tau_min`, `dist_km`, `rush`, `hour_sin` | travel cost and time of the decision |
| Within state | `dest_hist_net_gap`, `dest_net_30_rank` | gap to the best candidate of the same state, and rank (4 features, added per K) |
| Within state (V2) | `dest_prev_net_gap`, `dest_hist_req_rank` | the same for 4 more columns, added in Stage 5 (8 features) |

V1, the 32 features of the Stage 4 baselines, is every group except the two V2 rows; V2 adds 14, for 46 in all.

Only the approach times have gaps (1.6 % of rows, 3.4 % at night), and the same-weekday history (1.6 %: on Memorial Day, the earlier Mondays are workdays).

## Leakage checks

| Check | Result |
|---|---|
| Time travel: at six edge times (first train bin, AM rush, weekend night, last complete train bin, first validation bin, holiday), rebuild every row from events before *t* only | all 34 stored features identical; only the targets change |
| One split per state, *t* inside it | pass (2.09 M rows) |
| Label windows end inside their split | pass |

The time-travel check also runs on synthetic data in [`tests/test_features.py`](../../tests/test_features.py).

## One feature alone (train)

![Single-feature rules](figures/fig01_single_feature_rules.png)

Each rule picks the candidate with the highest value of one feature (K = 7; random is right 12.5 % of the time).

| Rule (Hit@1 %, net label) | AM rush | Midday | PM rush | Weekend | All | All, raw label |
|---|---:|---:|---:|---:|---:|---:|
| Always stay | 11.3 | 11.8 | 12.4 | 11.2 | 11.4 | 10.2 |
| Most requests, last 30 min | 31.8 | 28.9 | 32.0 | 33.7 | 35.8 | 71.9 |
| Highest net, last 30 min | 54.2 | 38.4 | 50.7 | 43.2 | 46.4 | 33.2 |
| Highest net, 28-day history (B0) | 68.3 | 49.2 | 57.6 | 49.3 | **54.9** | 39.6 |

- **History is the strongest single signal**, so B0 sets a high bar (55 %, above the 49 % of the simplified check before Gate 1, which used one fixed mean).
- **Rush hours are the most routine** (AM 68 %); midday and weekends are the hardest (49 %).
- **Raw would be trivial; net is not**: "most requests now" finds the raw label in 72 % of states, the net label in 36 %.
- **Approach time alone is no ranking signal** (14 %); the Stage 5 ablations will show whether it helps in combination.

## Decisions taken at this stage

| Decision | Choice | Why |
|---|---|---|
| History feature (also B0) | mean over the same-type days of the 28 days before the decision day | a mean over all of train would contain each row's own label day |
| Approach time | binned by the driver's arrival on scene | binned by request time, 11.4 % of the values before *t* are only known after *t* |
| Within-state features | gap and rank for `dest_net_30` and `dest_hist_net` | the label is relative to the other candidates of the same state |
| NDCG gain | log1p(max(net, 0)); states with no positive candidate reported separately | net can be negative, and log1p is undefined below −1 |
| Left out of V1 | zone ids (ablation, D6), OD flow | |
