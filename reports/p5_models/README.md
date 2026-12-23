# Stage 5 · Models: B4, B5 and learning-to-rank

Full analysis: [`notebooks/05_models.ipynb`](../../notebooks/05_models.ipynb). Figures are in [`figures/`](figures), tables in [`tables/`](tables). Clusters: [`src/rushhour/clusters.py`](../../src/rushhour/clusters.py).

Stage 4 barely beat B0, so this stage follows the KDD feedback loop: diagnose first, go back to the features, then model.

## Protocol

| Item | Choice |
|---|---|
| Data | K = 7 candidates, net label; 32 V1 features + 14 V2 features (Stage 3) + 4 cluster features (B5) |
| Choices | feature groups, XGBoost settings, number of trees and k are chosen on a **holdout of the last 7 train days** (05-09 – 05-15), models fitted on the first 38 |
| Final models | refitted on all of train with the chosen settings, compared on validation (50 k states); test stays sealed |
| Intervals | paired block bootstrap over the 16 validation days, 1,000 resamples |
| Success criterion (fixed before the run) | B5 beats B4 if the interval of B5 − B4 Hit@1 excludes 0, over all states, in midday or on weekends |

## 1. Diagnosis of Stage 4

| Check | Value |
|---|---|
| Noise ceiling (Poisson redraw of the label window) | 67.1 % Hit@1 |
| States where the best two candidates are within 5 net trips | 30.5 % |
| B3 picks another zone than B0 | 9.2 % of states (then B3 right 41.8 %, B0 20.6 %, neither 37.6 %) |
| Share of the B0 → ceiling gap closed by B3 | 13 % |

![Hit@1 by margin](figures/fig01_hit_by_margin.png)

Close calls are near coin flips for every model. The limit was what the features know, so the next step went back to the features.

## 2. Features and B4

| Step | Result (holdout Hit@1) |
|---|---|
| V1 features, fixed XGBoost | 55.65 % |
| + same-weekday history | +0.62 pp (+0.39, +0.94) |
| + recency-weighted history and spread | +0.34 pp (+0.12, +0.56) |
| + neighbouring windows | +0.14 pp (−0.03, +0.32) |
| + within-state gaps / ranks for 4 more columns | +0.19 pp (−0.11, +0.52) |
| + all V2 (kept, 46 features) | +0.76 pp (+0.29, +1.27) |
| B4 grid: depth {4, 6, 8} × child weight {1, 50} | flat, 56.49 – 56.63 %; chosen depth 6, weight 50, 632 trees |

## 3. B5 · Zone clusters

K-means on each zone's z-scored net profile (48 slots × workday / other day, train days only). The silhouette is highest at k = 3 (0.31), a weak structure.

![Clusters](figures/fig02_clusters.png)

| Cluster | Zones | Example | Pattern |
|---|---:|---|---|
| 0 · offices | 15 | World Trade Center | drop-offs in the AM rush, request surplus in the PM rush |
| 1 · nightlife | 27 | Union Sq | request surplus late in the evening and at night |
| 2 · residential | 24 | Yorkville East | request surplus in the AM rush and through weekend days |

| Scope | B4 | B5 | B5 − B4, pp (95 % CI) |
|---|---:|---:|---:|
| All states | 54.76 | 54.85 | +0.09 (−0.06, +0.25) |
| Midday 09–17 | 48.74 | 48.68 | −0.07 (−0.22, +0.08) |
| Weekend / holiday | 49.17 | 49.37 | **+0.20 (+0.06, +0.44)** |

The criterion is met on weekends only. Three scopes were tested and the effect is 0.2 pp, so in practice the clusters add almost nothing.

## 4. Results on validation

| Model | Hit@1 % (95 % CI) | vs B0, pp | vs B3, pp | Gap closed | NDCG@3 | Regret | Fit | Scoring, per 1k states |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R · persistence | 44.0 (42.2–45.8) | −8.0 | −10.0 | — | 0.81 | 12.5 | — | — |
| B0 · history | 52.0 (49.2–54.5) | — | −2.0 | 0 % | 0.85 | 9.0 | — | — |
| B3 · random forest | 54.0 (51.4–56.4) | +2.0 (+1.6, +2.4) | — | 13 % | 0.86 | 8.3 | 104 s | 51 ms |
| B4 · XGBoost | 54.8 (52.3–57.0) | +2.8 (+2.2, +3.3) | +0.8 (+0.4, +1.2) | 18 % | 0.86 | 7.9 | 86 s | 79 ms |
| B5 · cluster-informed | 54.9 (52.4–57.1) | +2.8 (+2.2, +3.4) | +0.9 (+0.5, +1.3) | 19 % | 0.86 | 7.9 | 91 s | 78 ms |
| Ranker · binary label | 55.0 (52.6–57.3) | +3.0 (+2.4, +3.7) | +1.1 (+0.7, +1.5) | 20 % | 0.86 | 7.8 | 20 s | 14 ms |
| **Ranker · graded label** | **55.1** (52.8–57.3) | **+3.1** (+2.4, +3.9) | **+1.2** (+0.6, +1.8) | **21 %** | 0.87 | 7.7 | 30 s | 17 ms |
| Ref · regression | 53.3 (48.0–56.9) | +1.2 (−1.7, +3.2) | −0.7 (−3.8, +1.3) | 8 % | 0.85 | 8.5 | 39 s | 35 ms |

*Gap closed*: share of the way from B0 to the noise ceiling. The rankers use B5's features (B5 met the criterion); the graded label gives the best candidate 3, the second 2, the third 1.

- **Best model: the ranker with the graded label**, +1.2 pp over the Stage 4 forest, and 5 × faster to score than B4 (fewer trees).
- **The regression reference collapses on the Memorial Day holiday** (20 % Hit@1 against 43–45 % for the other models), hence its wide interval. The cause was not checked.

![Hit@1 by segment](figures/fig03_hit_by_segment.png)

| Model (Hit@1 %) | Night | AM rush | Midday | PM rush | Evening | Weekend / holiday |
|---|---:|---:|---:|---:|---:|---:|
| B0 · history | 58.8 | 68.4 | 45.9 | 53.6 | 58.3 | 46.1 |
| B3 · random forest | 60.4 | 68.8 | 47.8 | 55.9 | 60.9 | 48.3 |
| B4 · XGBoost | 60.9 | 69.3 | 48.7 | 55.8 | 62.1 | 49.2 |
| B5 · cluster-informed | 61.0 | 69.3 | 48.7 | 56.5 | 62.0 | 49.4 |
| Ranker · graded label | 61.4 | 70.3 | 48.4 | 56.0 | 62.6 | 49.8 |

Midday and weekends stay the hardest segments.

## 5. What matters

**Ablations** (validation Hit@1, pp against the full model):

| Variant | vs base, pp (95 % CI) |
|---|---:|
| B4 − 28-day history | **−5.5** (−6.3, −4.6) |
| B4 − recent counts | −1.4 (−1.7, −1.1) |
| B4 − within-state gaps / ranks | −0.7 (−1.1, −0.3) |
| B4 on the V1 features only | −0.7 (−1.0, −0.4) |
| B4 − approach time | +0.0 (−0.2, +0.2) |
| B5 with shuffled clusters | −0.2 (−0.4, +0.0) |
| B5 − cluster ids / − cluster profile | −0.0 / −0.1 (both include 0) |
| B5 + zone ids | +0.1 (−0.1, +0.4) |

B4 on the V1 features (54.07 %) matches the forest (53.97 %): the gain over Stage 4 comes from the new features, not from XGBoost.

**SHAP** (exact tree SHAP, 6,250 validation states):

![SHAP groups](figures/fig04_shap_groups.png)

- About 60 % of the weight is history (V1 + V2), 30 % recent counts, 2 % clusters. The top feature is `dest_hist_net_gap`.
- The AM rush leans more on history (47 % V1), midday more on recent counts (31 %).

## 6. Sensitivity

Settings refitted, not re-tuned:

| Model (Hit@1 %) | K = 7, net (main) | K = 5 | K = 10 | K = 7, raw label |
|---|---:|---:|---:|---:|
| B0 · history | 52.0 | 55.9 | 47.8 | 74.7 |
| B3 · random forest | 54.0 | 57.4 | 50.0 | 72.3 |
| B4 · XGBoost | 54.8 | 58.4 | 51.0 | 75.3 |
| B5 · cluster-informed | 54.9 | 58.4 | 51.2 | 75.4 |

The order holds, except that the forest falls below B0 on the raw label.

## Decisions

| # | Decision | Why |
|---|---|---|
| Q1 | Diagnose before tuning; go back to features | Stage 4 closed only 13 % of the gap to the ceiling |
| Q2 | Keep the net label (Gate 1) | the raw label is easier (75 %) but measures busyness, not opportunity |
| Q3 | Choices on a 7-day train holdout, validation only to report | Stage 4 chose on validation |
| Q4 | Keep a V2 group if it raises holdout Hit@1 | rule fixed before the run; all four kept |
| Q5 | k by silhouette (k = 3) | not by validation |
| Q6 | Ranker on B5 features, graded label | B5 met the criterion; graded labels reward a good second choice |

**Hand-off to Stage 6:** `processed/scores_val_p5.parquet` holds the validation scores of B4, B5, the two rankers and the regression reference. The test month is scored with B0, B3, B4, B5 and the graded ranker, with the settings fixed here.
