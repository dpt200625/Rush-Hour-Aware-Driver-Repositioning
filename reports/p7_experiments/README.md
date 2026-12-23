# Stage 7 · Experiments on the final method

Sixteen experiments on the flow-balance adapter ([`sota/`](../../sota/README.md)), grouped by seven criteria. Each script in
[`experiments/`](../../experiments) states its purpose and hypothesis in the first lines; every number below comes from [`tables/`](tables).

![Architecture](figures/architecture.svg)

**Figure 1. Flow and architecture.** Trips under way pass through a survival model that gives the chance of ending in the label window. Those
arrivals and the recent counts are compared with their usual level ("surprise"). A conditional logit adds the surprises, a small tree head,
the 28-day history and the score of a frozen ranker. Bars show the fitted weights. 9–15 May was used only to choose the online forgetting rate.

## Setup

| Item | Choice |
|---|---|
| Method | fixed weights, locked with all 16 hypotheses before the runs: [PROTOCOL.md](../../experiments/PROTOCOL.md) |
| Data | July 2024 (31 days, 96,790 states); June (30 days, 93,693 states) is added in exp 01, 02, 03, 13 and 16 |
| Accuracy | Hit@1: share of states where the best of 8 zones is ranked first |
| Interval | 95 % paired bootstrap over days, 1,000 resamples; timing: over repeats or requests |
| p-value | sign-flip permutation over days unless stated; Holm correction over the 16 primary hypotheses |
| Machine | laptop CPU (Intel i5-13420H, 16 GB), no GPU |

Both months were opened before this stage, so the results describe a fixed method; no setting was changed after seeing them.

## Summary

| Exp | Criterion | Hypothesis | Result (95 % CI) | p, Holm | Verdict |
|---|---|---|---|---:|---|
| [01](../../experiments/exp01.py) | Accuracy | Beats the ranker, June + July | gain +2.95 pp (2.62, 3.28) | 0.002 | supported |
| [02](../../experiments/exp02.py) | Accuracy | Trips under way matter | −2.75 pp without them (−3.10, −2.42) | 0.002 | supported |
| [03](../../experiments/exp03.py) | Accuracy | Gain holds in rush hours | gain +1.71 pp (1.10, 2.33) | 0.002 | supported |
| [04](../../experiments/exp04.py) | Efficiency | Adapter trains faster than a retrained ranker | 0.22 × the time (0.22, 0.22) | 0.032 | supported |
| [05](../../experiments/exp05.py) | Efficiency | Under 5 % of live requests exceed 100 ms | 100 % exceed it (98.2, 100.0) | 1.000 | **not supported** |
| [06](../../experiments/exp06.py) | Robustness | Leads with 20 % of live trips lost | gain +2.10 pp (1.77, 2.43) | 0.002 | supported |
| [07](../../experiments/exp07.py) | Robustness | Leads with a feed 15 minutes late | gain −0.48 pp (−0.79, −0.18) | 0.032 | **not supported** |
| [08](../../experiments/exp08.py) | Robustness | Leads with Uber trips only | gain +2.95 pp (2.55, 3.33) | 0.002 | supported |
| [09](../../experiments/exp09.py) | Scalability | Light method, 7 days, beats ranker, 61 days | +1.20 pp (0.69, 1.66) | 0.002 | supported |
| [10](../../experiments/exp10.py) | Scalability | Scoring time grows at most linearly (slope < 1.1) | slope 0.49 (0.45, 0.54) | 0.007 | supported |
| [11](../../experiments/exp11.py) | Interpretability | Weight of arrivals is negative in all three fits | weakest −0.43 (−0.51, −0.34) | 0.007 | supported |
| [12](../../experiments/exp12.py) | Interpretability | Arrivals are calibrated (slope 0.9–1.1) | worst window 1.07 (1.02, 1.12) | 0.268 | **not supported** |
| [13](../../experiments/exp13.py) | Complexity | Method without the ranker beats the ranker | +2.18 pp (1.83, 2.56) | 0.002 | supported |
| [14](../../experiments/exp14.py) | Complexity | 400 trees change less than 0.3 pp | +0.00 pp (−0.09, 0.08) | < 0.001 | supported |
| [15](../../experiments/exp15.py) | Reliability | Calibration error below 2 pp | 1.29 pp (0.84, 1.99) | 0.078 | **not supported** |
| [16](../../experiments/exp16.py) | Reliability | Still ahead after 6–9 weeks | gain +2.90 pp (2.48, 3.33) | 0.002 | supported |

*pp: percentage points of Hit@1. "Gain" is always against the frozen ranker on the same data.*

**What the four failures mean.**

- **Late feed (07).** This is the main weakness. The method reads what is happening *now*, so a feed 15 minutes late makes it worse than the ranker.
- **Latency (05).** A request computed from raw events takes 0.3 s, not 0.1 s. More than half of that is the ranker's own inputs, which every model here needs.
- **Arrival calibration (12).** Fine for windows that start within 10 minutes; for 20–50 minutes ahead the interval of the slope (1.02–1.12) leaves the 0.9–1.1 band.
- **Probability calibration (15).** The error is 1.3 pp and its interval stays just below 2 pp, but the result is not significant after the Holm correction (p = 0.078).

## 1 · Accuracy

![Accuracy](figures/accuracy.png)

**Figure 2. Accuracy (exp 01).** (a) Hit@1 of eight models in both test months. (b) Lead of the method over each, with paired 95 % intervals.

- The method leads the ranker by 2.95 pp (2.62, 3.28) over 61 days, and the 28-day history by 5.86 pp.
- Against a ranker retrained from scratch on the same new inputs the lead is only 0.21 pp (0.05, 0.39), and not significant in either month alone. **The new inputs matter, not the adapter's form.**

![Gain](figures/gain.png)

**Figure 3. Where the gain comes from (exp 02, 03; June + July).** (a) Change when one part is removed and the rest refitted. (b) Gain over the ranker
by time segment. (c) Gain by how clearly the best zone leads the second.

- Trips under way carry the method: without them it loses 2.75 pp, almost the whole gain. Every other part adds 0.2 to 0.8 pp.
- The gain is positive in all six segments, smallest in the AM rush (+1.1 pp), where history is already strong.

## 2 · Efficiency

![Efficiency](figures/efficiency.png)

**Figure 4. Cost of an answer (exp 05).** (a) July Hit@1 against the time to answer one driver from raw events (200 requests; dot = median, tick = 95th percentile).
(b) Median time by step, for one driver and for all 66 zones at once.

- One driver takes 295 ms (median), 456 ms at the 95th percentile. The method adds about 80 ms to the ranker.
- All 66 zones together take 333 ms, hardly more than one. The city can be refreshed every minute, which turns each request into a lookup.
- The live answers equal the batch scores in 99.97 % of 6,715 cases.

| Training (exp 04) | Seconds (95 % CI) | Extra peak memory, GB | Size, KB |
|---|---:|---:|---:|
| B3 · random forest | 181.4 (150.4, 209.2) | 0.5 | 104,901 |
| B4 · XGBoost | 72.5 (68.3, 79.9) | 1.0 | 2,198 |
| Ranker · graded label | 39.8 (39.0, 40.6) | 1.1 | 908 |
| Ranker retrained, same inputs | 41.5 (41.1, 41.7) | 1.2 | 933 |
| Adapter (head + weights) | 9.1 (9.1, 9.2) | 0.5 | 384 |

## 3 · Robustness

![Robustness](figures/robustness.png)

**Figure 5. A damaged live feed (exp 06, 07; July).** Recent counts and trips under way come from the damaged feed; history and labels stay correct and nothing is
refitted. Lost trips and wrong destinations: mean of 3 random seeds. Late feed: the system sees the city as it was some minutes ago and does not know it.
Lines show the paired gain over the ranker on the same feed with 95 % intervals; online weights were added after the first delay results.

| Gain over the ranker on the same feed, pp | Fixed weights (locked) | Online weights (added later) |
|---|---:|---:|
| Clean feed | +2.75 | +2.67 |
| 20 % of trips lost | +2.10 | +2.11 |
| 40 % of trips lost | +1.00 | +1.30 |
| 20 % wrong destinations | +0.22 (−0.17, +0.61) | +1.14 |
| 40 % wrong destinations | −3.38 | +0.29 (+0.04, +0.55) |
| 5 minutes late | +1.53 | +1.53 |
| 10 minutes late | +0.30 (+0.01, +0.56) | +0.96 |
| 15 minutes late | **−0.48 (−0.79, −0.18)** | +0.41 (+0.19, +0.62) |
| 30 minutes late | −1.39 | +0.30 (+0.04, +0.55) |

- Lost trips hurt little; late data and wrong destinations hurt a lot.
- **Online weights are the safeguard.** They cost 0.08 pp on a clean feed but stayed above the ranker in every case tested. They were added after the first delay
  results, so this needs its own confirmation.
- A second remedy, history computed from the damaged feed itself, helps with lost trips (+1.94 pp at 40 %) but not with a late feed (−0.22 pp at 15 minutes).

| One company only (exp 08) | 28-day history | Ranker | Method | Gain, pp |
|---|---:|---:|---:|---:|
| Uber trips (75 %) | 51.4 | 53.7 | 56.6 | **+2.95 (+2.55, +3.33)** |
| Lyft trips (25 %) | 41.8 | 43.4 | 47.5 | **+4.14 (+3.79, +4.46)** |

Everything, labels included, is rebuilt from that company's trips, so compare within a row, not between rows. The method does not need both companies' data.

## 4 · Scalability

![Scale](figures/scale.png)

**Figure 6. Data, time and training (exp 09, 10, 04).** (a) July Hit@1 after fitting on the last 7 to 61 days before June. (b) Time to score 3,117 to 96,790 states
(mean of 7 repeats). (c) Training time with extra peak memory (mean of 5 repeats).

- Seven days of training are enough for the new inputs to beat the ranker trained on 61 days: +1.20 pp for the light method, +1.96 pp for a retrained ranker.
- Scoring all of July takes 5.5 s. The slope is 0.49 because the 28-day history is a fixed cost; from 50,000 to 97,000 states time grows almost linearly.

## 5 · Interpretability

![Explain](figures/explain.png)

**Figure 7. Weights and reasons (exp 11, 12).** (a) The 8 weights fitted separately on three periods; intervals from a one-step bootstrap over days. (b) Predicted and actual
arrivals of trips under way on July, in tenths of the predictions. (c) States where the method overrules the ranker, by the term that argued most for it.

- The weight of arrivals is negative in all three fits, as the theory says: more freed drivers make a zone worse. The large weights barely move.
- The method overrules the ranker in 18 % of states and is right 41 % of the time there, against 26 % for the ranker.
- Removing the main reason changes the choice in 78 % of those states; removing another term, in 12 %.
- **Limit:** in 69 % of the changes the main reason is the tree head, which is itself not readable at a glance.

## 6 · Complexity

![Complexity](figures/complexity.png)

**Figure 8. Size (exp 13, 14).** (a) Tree nodes against July Hit@1. (b) Size of the tree head, relative to 150 trees; the band marks ± 0.3 pp.

| Model (exp 13) | Inputs | Tree nodes | Logit weights | KB | July Hit@1, % |
|---|---:|---:|---:|---:|---:|
| B0 · history | 1 | 0 | 0 | 0 | 54.0 |
| Flow balance, 0 parameters | 2 | 0 | 0 | 0 | 56.0 |
| B3 · random forest | 32 | 1,310,412 | 0 | 104,901 | 55.8 |
| B4 · XGBoost | 46 | 52,320 | 0 | 2,198 | 56.7 |
| Ranker (frozen) | 50 | 22,526 | 0 | 908 | 57.0 |
| Method without the ranker | 27 | 8,380 | 7 | 384 | 59.0 |
| Ranker retrained, same inputs | 55 | 23,414 | 0 | 932 | 59.6 |
| Method | 77 | 30,906 | 8 | 1,292 | 59.8 |

- Without the ranker the method is smaller and still 2.18 pp better than the ranker.
- 50 trees lose 0.09 pp, 400 trees gain nothing.

## 7 · Reliability

![Reliability](figures/reliability.png)

**Figure 9. Trust (exp 15, 16).** (a) Stated probability of the chosen zone and how often it is best, in tenths of the states (July). (b) Hit@1 when only the surest states are answered.
(c) Gain per week since the last training day. (d) Gain per origin zone with 95 % intervals; blue = significant after Holm over 66 zones (June + July).

- The calibration error is 1.3 pp (0.8, 2.0). Answering only the surest half of the states raises Hit@1 from 59.8 % to 77.0 %.
- The gain shows no significant trend over nine weeks: −0.2 pp per 30 days (−0.9, +0.4). It is positive in all 66 zones, 52 of them significantly.

## Limits

- Manhattan, June and July 2024 only; the label is a proxy for a driver's real chance.
- The damage in exp 06 and 07 is simulated. Wrong destinations go to a random zone, which is harsher than a rider changing to a nearby one. Approach times stay clean.
- Timings are from one laptop; use them to compare models, not as production figures.

## Run

    python experiments/exp01.py        # ... exp16.py; exp13 reads the tables of exp01 and exp04
    python experiments/summary.py      # Holm correction over the 16 primary results
    python experiments/figures.py      # Figures 2-9
    python experiments/architecture.py # Figure 1
    python -m pytest experiments/test_common.py

They need the June and July data of `sota/` and keep intermediate results in `<data_root>/experiments`. Exp 04 and 06 are the longest (25 to 30 minutes each); exp 04, 05 and 10 should run on an idle machine.
