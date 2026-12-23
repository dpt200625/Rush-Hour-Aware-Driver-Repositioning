# Locked before the runs (2026-12-23)

**Final method:** the flow-balance adapter with **fixed weights** (`sota/`). Online updating gave nothing in June or July.

| Rule | Value |
|---|---|
| Data | July 2024 (31 days, 96,790 states); June (30 days) is added where its scores already exist |
| Status of the data | both months were opened before, so only exp01 repeats a pre-registered test; the rest is analysis and changes no model setting |
| Interval | 95 % paired bootstrap over days, 1,000 resamples (timing: over repeats or requests) |
| Test | sign-flip permutation over days, 10,000 flips, unless stated |
| Multiple tests | one primary hypothesis per experiment, Holm correction over the 16 |
| Reporting | every result is reported, significant or not |

| Exp | Criterion | Primary hypothesis |
|---|---|---|
| 01 | Accuracy | Hit@1 of the method is above the frozen ranker (June + July) |
| 02 | Accuracy | removing trips under way lowers Hit@1 |
| 03 | Accuracy | the gain over the ranker is above 0 in the rush hours |
| 04 | Efficiency | fitting the adapter (head + weights) is faster than retraining the ranker with the same inputs |
| 05 | Efficiency | fewer than 5 % of single live requests take longer than 100 ms |
| 06 | Robustness | with 20 % of live trips lost, the method still beats the ranker on the same feed |
| 07 | Robustness | with a feed 15 minutes late, the method still beats the ranker on the same feed |
| 08 | Robustness | built from Uber trips only, the method still beats a ranker built from Uber trips only |
| 09 | Scalability | the light method (no ranker) fitted on 7 days beats the ranker fitted on 61 days |
| 10 | Scalability | scoring time grows no faster than linearly: log-log slope below 1.1 |
| 11 | Interpretability | the weight of the inflow surprise is negative when refitted on May, June and July |
| 12 | Interpretability | predicted arrivals of trips under way are calibrated: slope within 0.9–1.1 |
| 13 | Complexity | the light method (no ranker) beats the ranker |
| 14 | Complexity | 400 trees in the head change Hit@1 by less than 0.3 pp against 150 |
| 15 | Reliability | the expected calibration error of the method is below 2 pp |
| 16 | Reliability | the gain is still above 0 in the last 14 days, 6 to 9 weeks after fitting |

README figures were chosen now, before seeing results: exp01, exp05, exp06 with exp07.
