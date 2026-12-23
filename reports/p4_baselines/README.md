# Stage 4 · Baselines

Full analysis: [`notebooks/04_baselines.ipynb`](../../notebooks/04_baselines.ipynb). Figures are in [`figures/`](figures), tables in [`tables/`](tables). Metrics: [`src/rushhour/evaluate.py`](../../src/rushhour/evaluate.py).

## Protocol

| Item | Choice |
|---|---|
| Data | K = 7 candidates, net label, 32 features; fit on train (140 k states), compare on validation (50 k states) |
| Pick | top score per state; ties go to the shorter trip, then the lower zone id (the label's rule), in one SQL window function |
| Metrics | Hit@1; NDCG@3 with gain log1p(max(net, 0)); regret = net of the best candidate − net of the pick |
| Intervals | paired block bootstrap over the 16 validation days, 1,000 resamples |
| Selection | one configuration per family, by validation Hit@1 (NDCG@3 breaks ties) |

Configurations are chosen on validation, so the numbers below are slightly optimistic. The test month stays sealed until Gate 2.

## Results on validation

| Model | Configuration | Hit@1 % (95 % CI) | vs B0, pp (95 % CI) | NDCG@3 | Regret | Fit | Scoring, per 1k states |
|---|---|---:|---:|---:|---:|---:|---:|
| R · always stay | — | 11.6 (11.5–11.8) | −40.4 | 0.51 | 42.9 | — | — |
| R · random | seed 42 | 12.5 (12.1–12.8) | −39.5 | 0.53 | 42.4 | — | — |
| R · persistence | net, last 30 min | 44.0 (42.2–45.8) | −8.0 (−9.5, −6.5) | 0.81 | 12.5 | — | — |
| **B0 · history** | 28-day net in the arrival window | **52.0** (49.2–54.5) | — | 0.85 | 9.0 | — | — |
| B1 · kNN | k = 100, distance weights, 200 k reference rows | 52.7 (50.4–54.8) | +0.7 (−0.1, +1.4) | 0.85 | 8.7 | — | 3.0 s |
| B2 · decision tree | depth 8, leaf 50 | 53.4 (51.0–55.7) | +1.4 (+1.0, +1.9) | 0.85 | 8.5 | 21 s | < 1 ms |
| **B3 · random forest** | 200 trees, `max_features` 0.3, leaf 50, `max_samples` 0.25 | **54.0** (51.4–56.4) | **+2.0** (+1.6, +2.4) | 0.86 | 8.3 | 104 s | 51 ms |

- **The models beat B0, but only by a little.** The forest adds 2.0 pp, the tree 1.4 pp; kNN's gain is not significant. Most of the signal is already in the 28-day history.
- **Deep trees with small leaves overfit**: at depth 16 and leaf 50, train Hit@1 reaches 64 % while validation falls to 50.9 %, below B0. Leaves of 500 rows keep validation flat near 53.3 %.
- **No gain from shorter trips**: every model's pick is about 8 min away on average. Ties are rare (under 0.3 % of states) except for persistence (3.5 %).
- 2.8 % of validation states have no candidate with a positive net and are left out of NDCG@3.

![Grid](figures/fig01_grid.png)

## By segment

![Hit@1 by segment](figures/fig02_hit_by_segment.png)

| Model (Hit@1 %) | Night | AM rush | Midday | PM rush | Evening | Weekend / holiday |
|---|---:|---:|---:|---:|---:|---:|
| R · persistence | 48.8 | 52.6 | 37.7 | 48.6 | 50.7 | 40.2 |
| B0 · history | 58.8 | 68.4 | 45.9 | 53.6 | 58.3 | 46.1 |
| B3 · random forest | 60.4 | 68.8 | 47.8 | 55.9 | 60.9 | 48.3 |
| B3 − B0, pp | +1.6 | +0.5 | +1.9 | +2.3 | +2.6 | +2.2 |

- The gain over B0 is smallest where history is already strong (AM rush) and largest in the evening, PM rush and on weekends.
- Midday and weekends stay the hardest (about 48 %). Each rush window holds only about 2.9 k validation states, so its interval spans about ±4 pp.

## Decisions

| # | Decision | Why |
|---|---|---|
| Q1 | Ties broken like the label (shorter τ, then lower zone id); tie rate reported per model | the pick and the label follow one rule |
| Q2 | kNN on 25 k train states (200 k rows), one query at k = 100 reused for k = 25 / 50 | the full train set would take about an hour per query; 2.5 min here |
| Q3 | DT: depth {4–16} × leaf {50, 500}; RF: 200 trees × `max_features` {sqrt, 0.3} × leaf {50, 200}, `max_samples` 0.25 | `max_samples` cuts the forest fit about four-fold |
| Q4 | Validation only; raw label and K = 5 / 10 sensitivity move to Stage 5 | keeps Stage 4 short; test stays sealed |

**Hand-off:** `processed/scores_val.parquet` (399 k rows) holds the validation scores of the 7 models above. B4 / B5 must beat the forest's 54.0 % on the same states, ideally in midday and on weekends.
