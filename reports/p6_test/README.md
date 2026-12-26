# Stage 6 · Final evaluation on the test month

Full analysis: [`notebooks/06_test.ipynb`](../../notebooks/06_test.ipynb). Figures are in [`figures/`](figures), tables in [`tables/`](tables).

## Protocol (Gate 2, fixed before the run)

| Item | Choice |
|---|---|
| Test data | June 2024: 93,693 decision states, K = 7, net label; never used before this stage |
| Models | R persistence, B0, B3, B4, B5, ranker with the graded label, regression reference |
| Fit | every model refitted on train + validation (61 days) with the Stage 4–5 settings and numbers of trees; travel time and B5's clusters refitted on the same days |
| Primary hypothesis | the ranker beats B3: the 95 % interval of their Hit@1 difference excludes 0 |
| Intervals | paired block bootstrap over the 30 June days, 1,000 resamples |
| One run | the first run stopped at a leakage check before any model was scored (equal values, different dtypes); the check now compares values |

All leakage checks pass on June, including Juneteenth and the last bin of the month.

## Results

| Model | Hit@1 % (95 % CI) | vs B0, pp | vs B3, pp | Gap closed | NDCG@3 | Regret | Scoring, per 1k states |
|---|---:|---:|---:|---:|---:|---:|---:|
| R · persistence | 45.2 (43.9–46.4) | −8.0 (−9.1, −6.6) | −10.0 | — | 0.81 | 12.1 | — |
| B0 · history | 53.2 (51.0–55.1) | — | −1.9 | 0 % | 0.86 | 8.9 | — |
| B3 · random forest | 55.2 (53.3–56.8) | +1.9 (+1.6, +2.4) | — | 14 % | 0.86 | 8.0 | 56 ms |
| B4 · XGBoost | 56.0 (54.1–57.5) | +2.7 (+2.2, +3.4) | +0.8 (+0.5, +1.1) | 19 % | 0.87 | 7.8 | 71 ms |
| B5 · cluster-informed | 56.1 (54.3–57.6) | +2.8 (+2.3, +3.5) | +0.9 (+0.6, +1.2) | 20 % | 0.87 | 7.7 | 40 ms |
| **Ranker · graded label** | **56.1** (54.2–57.7) | **+2.8** (+2.3, +3.5) | **+0.9** (+0.5, +1.2) | **20 %** | 0.87 | 7.6 | 17 ms |
| Ref · regression | 55.9 (54.2–57.5) | +2.7 (+1.9, +3.6) | +0.8 (+0.2, +1.4) | 19 % | 0.87 | 7.6 | 33 ms |

*Gap closed*: share of the way from B0 to the noise ceiling, 67.5 % on June.

- **The primary hypothesis holds**: the ranker beats the Stage 4 forest by +0.89 pp (+0.53, +1.23).
- **The boosted models are tied** at 55.9–56.1 %; the ranker's lead over B4 on validation does not carry over. The ranker keeps the best NDCG@3, ties the regression on regret (7.59 against 7.58) and scores about 4 × faster than B4.
- **Validation mostly carried over**: five of the seven models are about 1.2 pp higher on June than on validation, B0 included, so June is a slightly easier month. The ranker gains 0.9 pp and the regression 2.7 pp, which moves the regression ahead of the forest.

## By segment

![Hit@1 by segment](figures/fig01_hit_by_segment.png)

| Model (Hit@1 %) | Night | AM rush | Midday | PM rush | Evening | Weekend / holiday | Rush, pooled |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 · history | 58.7 | 68.5 | 48.4 | 59.0 | 61.6 | 47.3 | 63.7 |
| B3 · random forest | 61.4 | 68.6 | 49.4 | 60.2 | 63.2 | 49.9 | 64.4 |
| B4 · XGBoost | 62.3 | 69.4 | 49.8 | 60.3 | 64.9 | 50.7 | 64.8 |
| Ranker · graded label | 62.4 | 69.9 | 50.0 | 60.4 | 64.6 | 50.7 | 65.2 |
| Ranker − B0, pp | +3.7 | +1.4 | +1.6 | +1.5 | +3.0 | +3.4 | +1.4 (+0.7, +2.3) |

- The gain over B0 is smallest in the rush hours, where the 28-day history is already strong, and largest at night, in the evening and on weekends.
- In the AM rush the forest adds nothing over B0 (+0.1 pp); the ranker adds 1.4 pp (+0.5, +2.2).

## Over the month

![Hit@1 by day](figures/fig02_hit_by_day.png)

- No decline: for the ranker, weeks 1, 2 and 4 lie within 1 pp of each other.
- **Juneteenth** is the hardest day for B0 (38.7 %); the trained models recover to 43–49 %. The regression is the best model that day, so its Memorial Day collapse on validation was not a general holiday problem.

## B5 · zone clusters

| Scope | B5 − B4, pp (95 % CI) |
|---|---:|
| All states | +0.10 (−0.07, +0.26) |
| Midday | +0.14 (−0.13, +0.41) |
| Weekend / holiday | +0.16 (−0.15, +0.46) |

The weekend win on validation does not replicate: the clusters add nothing measurable on June.

## Conclusion

| Question | Answer |
|---|---|
| Best model | XGBoost ranker with a graded label: 56.1 % Hit@1, +2.8 pp over the 28-day history, +0.9 pp over a random forest; tied with B4 / B5 on accuracy but the fastest to score |
| Where it helps | most at night, in the evening and on weekends (+3 to +4 pp); least in the rush hours (+1.4 pp) |
| What made the difference | the Stage 5 history features (same weekday, recency, spread), not the model family or the zone clusters |
| Limit | the label is noisy: even a model knowing the true rates would reach at most about 67 %. This assumes Poisson noise; a later simulation that also lets the rates drift puts it at 61–66 % |

**Output:** `processed/scores_test.parquet` (750 k rows, 7 models).
