# Flow-balance adapter: a frozen ranker plus what is already on its way

A research branch of the project. It keeps the published Stage 6 ranker **frozen** and adds the one thing no Stage 4–6 model
could see: drivers who are still carrying a passenger at time *t* and will be freed, and compete, in the label window.

**Two test months, both locked beforehand ([PROTOCOL.md](PROTOCOL.md)).** July 2024 had never been opened before and was scored once
(96,790 states); June (93,693 states) had already been scored once in Stage 6. Every model was fitted on data up to 31 May or earlier.

| Model | June Hit@1 % | July Hit@1 % | July vs frozen ranker, pp (95 % CI) | July NDCG@3 | July regret |
|---|---:|---:|---:|---:|---:|
| B0 · 28-day history | 53.22 | 54.02 | −2.99 (−3.71, −2.41) | 0.85 | 8.19 |
| B3 · random forest | 55.16 | 55.84 | −1.16 (−1.59, −0.85) | 0.86 | 7.46 |
| B4 · XGBoost | 55.96 | 56.66 | −0.34 (−0.52, −0.16) | 0.86 | 7.08 |
| Published ranker, frozen | 56.05 | 57.00 | — | 0.87 | 6.91 |
| Flow balance, **0 fitted parameters** on B0 | 55.11 | 56.01 | −1.00 (−1.78, −0.30) | 0.87 | 7.48 |
| Adapter without trips under way | 56.08 | 57.16 | +0.16 (−0.00, +0.35) | 0.87 | 6.85 |
| Method without the ranker | 58.45 | 58.99 | +1.98 (+1.54, +2.39) | 0.89 | 6.21 |
| Ranker retrained from scratch with the same inputs | 58.94 | 59.59 | +2.59 (+2.27, +2.90) | 0.89 | 6.00 |
| **Method, online theta (primary)** | **59.17** | **59.67** | **+2.67 (+2.38, +2.95)** | **0.89** | **5.98** |
| Method, static theta | 59.21 | 59.75 | +2.75 (+2.44, +3.05) | 0.89 | 5.96 |

| Hypothesis | June | July | Verdict |
|---|---:|---:|---|
| H1: the method beats the published ranker | +3.11 (+2.56, +3.72) | +2.67 (+2.38, +2.95) | **confirmed twice** |
| H2: online updating beats a fixed theta | −0.04 (−0.16, +0.09) | −0.08 (−0.18, +0.03) | **not supported** on a clean feed; it does help when the feed is late ([Stage 7](../reports/p7_experiments/README.md)) |
| H3: the gain needs trips under way | +3.08 (+2.53, +3.66) | +2.51 (+2.18, +2.83) | **confirmed twice** |

The lead over B0 about doubles: 2.8 to 5.9 pp in June, 3.0 to 5.7 pp in July.

| Gain over the ranker, pp | Night | AM rush | Midday | PM rush | Evening | Weekend / holiday |
|---|---:|---:|---:|---:|---:|---:|
| June | +1.7 | +1.4 | +3.1 | +2.0 | +2.1 | +4.6 |
| July | +2.2 | +1.0 | +3.3 | +2.6 | +2.2 | +3.1 |

## 1. The general problem

*Top-1 selection among K options whose values are differences of exogenous count flows, with delayed full feedback.*
At time t, with information G_t, choose j to match argmax_j N_j, where N_j = R_j − D_j (requests − drop-offs) in [t+τ_j, t+τ_j+30).
After the window closes, N_j is seen for **every** option, chosen or not.

**(1) Information sets the limit, not architecture.** The best possible accuracy is A(G) = E[max_j P(j is best | G)].
For F ⊂ G, Jensen's inequality gives A(G) ≥ A(F), and no model that reads only F can exceed A(F). Stage 5 showed the symptom:
forest, boosting and rankers all stop within 1 pp of each other.

**(2) Part of the future is already determined.** A trip k under way at t has a known destination and age a_k. With survival function S of its duration,

    P(k ends in [t+u, t+v)) = (S(a_k+u) − S(a_k+v)) / S(a_k) = p_k
    D_j = Σ_k Bernoulli(p_k)  [under way]  +  Poisson  [not yet requested]

This is the departure process of an M_t/G/∞ queue. The known part has variance Σ p(1−p), below the Poisson variance Σ p.
On validation, 47 % of the window's drop-offs come from trips under way.

**(3) Surprise, not level.** The 28-day history already holds the usual inflow, so only `inflow − usual inflow` is new.
Hence the parameter-free rule: `net = usual net − inflow surprise`.

**(4) Reinforcement learning adds nothing here.** One driver does not change the counts and the horizon is one step, so the optimal
policy is argmax_j E[N_j | G_t]: a supervised problem. RL sees only the chosen option and throws away 7 of 8 outcomes.
It becomes the right tool once many drivers follow the advice or income is summed over a shift.

## 2. Method

    trips under way ──► survival model ──► inflow surprise ─┐
    counts before t ──► surprises vs 28 days ───────────────┼─► small tree head ─► net surprise ─┐
    frozen P6 ranker ─► score ──────────────────────────────┴────────────────────────────────────┴─► softmax(θ · φ_j), 8 weights

| Part | File | Size |
|---|---|---|
| Survival model: log-duration = zone-pair median + hour shift + empirical residual | [inflight.py](../src/rushhour/inflight.py) | medians |
| Surprises, divided by the state's Poisson noise √volume | [flow.py](../src/rushhour/flow.py) | none |
| Tree head for a zone's net surprise | [head.py](../src/rushhour/head.py) | 150 trees, depth 5, eta 0.08, child weight 200 |
| Conditional logit; online Newton step with delayed labels, forgetting 0.98 | [adapter.py](../src/rushhour/adapter.py) | 8 weights |

- **Faithful to the baselines:** θ = (1, 0, …, 0) is exactly the frozen ranker. The loss is convex, so calibration has one optimum.
- **Interpretable:** each weight says how much one noise unit of a term counts. On June: ranker 0.83, history 0.32, inflow −0.44 (more drivers coming lowers a zone), head 0.68.
- **Dimension:** 50 features shrink to 8 terms with physical meaning, and 8 weights are fitted on 49,928 states.
- **Regret:** for exp-concave losses, delayed online Newton has regret O(d_max · n · ln T) [7]. That bounds log-loss, not Hit@1, and this variant
  (Laplace filter with forgetting) is not the exact algorithm of the theorem.

- **Run time, June batch on this laptop's CPU, per 1,000 states:** ranker 17 ms, surprises and head 39 ms, adapter 4 ms. The sum, about 60 ms, is close to the
  forest (56 ms) and B4 (71 ms) but slower than the ranker alone; without the ranker it is about 43 ms. Building the inflow for all four months takes about a minute.
  A single live request takes about 0.3 s from raw events ([Stage 7](../reports/p7_experiments/README.md), exp 05).

## 3. Survey

| Topic | Work | Taken from it |
|---|---|---|
| Test-time adaptation, frozen forecaster | [1] TAFAS, AAAI 2025 · [2] ELF, ICML 2025 · [3] ST-TTC, NeurIPS 2025 | keep the base frozen, adapt a small output module; ELF runs on one CPU |
| Honest evaluation of adaptation | [4] delay-aware audit, arXiv 2026 | a label is used only after its window closes; the audit finds adapters can turn harmful |
| Ranking as a decision | [5] Mandi et al., ICML 2022 | regret and ranking losses for choosing among options |
| Trees against neural rankers | [6] Qin et al., ICLR 2021 · SetRank, SIGIR 2020 | boosted trees are a fair, strong base |
| Delayed online learning | [7] Qiu et al., ICML 2025 | Newton steps under delay |
| Tabular foundation models | [8] TabPFN-2.5 report | not run, see below |
| Temporal shift in tables | [9] TabReD | many new architectures lose their gains on time splits |
| Distillation | [10] Ranking Distillation, KDD 2018 | tested in T5 |
| City flows | [11] ST-ResNet, AAAI 2017 | history + recent + trend; no trips under way |
| Queueing | [12] Eick, Massey, Whitt, 1993 | the M_t/G/∞ model |

**TabPFN was not run.** Its package page allows up to 5,000 samples on CPU; this task has 1.1 M training rows and scores 750 k. It also needs a download of
PyTorch and gated weights. By (1) it would still be limited by its inputs.

[1]: https://arxiv.org/abs/2501.04970
[2]: https://proceedings.mlr.press/v267/lee25ag.html
[3]: https://arxiv.org/abs/2506.00635
[4]: https://arxiv.org/abs/2610.12232
[5]: https://proceedings.mlr.press/v162/mandi22a.html
[6]: https://iclr.cc/virtual/2021/poster/2911
[7]: https://proceedings.mlr.press/v267/qiu25a.html
[8]: https://arxiv.org/abs/2511.08667
[9]: https://arxiv.org/abs/2406.19380
[10]: https://arxiv.org/abs/1809.07428
[11]: https://arxiv.org/abs/1610.00081
[12]: https://pubsonline.informs.org/doi/10.1287/opre.41.4.731

## 4. Small tests (validation, frozen published ranker = 55.13 %)

| Question | Test | Hit@1 % | Answer |
|---|---|---:|---|
| Is there unused signal? | T1: flow balance, 0 parameters | 54.04 | yes, B0 alone is 52.00 |
| Does pure test-time adaptation help? | T3: adapter on existing inputs | 55.2 | no, +0.1 pp |
| Do trips under way help? | T3: 7 weights, ranker frozen | 57.34 | **yes, +2.2 pp** |
| Is it an artefact? | T3: inflow taken from a random day | 55.18 | no, the gain disappears |
| Does a learned city-wide representation help? | T4: reduced-rank regression on 264 inputs | 57.57 | a little, +0.2 pp over the adapter |
| Does RL help? | T5: bandit feedback vs full feedback, same start | 56.6 vs 57.3 | no, it learns more slowly |
| Can a small tree model be distilled? | T5: 60 trees from the teacher / from labels | 55.7 / 56.4 | not well; the teacher has 57.57 |
| Does a small residual head help? | T7: adapter + head | 57.9 | yes, +0.5 pp |
| What is left in this channel? | T7: perfect arrival times of trips under way | 58.5 | about 0.5 pp |
| What is left overall? | T4 oracles: exact drop-offs / exact requests | 61.7 / 74.6 | **new requests are the bottleneck** |

The adapter acts as the distilled form: the method without the 202-tree ranker keeps 58.45 % on June.

## 5. Limits

- **It was built on platform-level data.** Destinations and progress of Uber and Lyft trips together are in the TLC records, but no single company sees both, and a single driver sees neither. Rebuilt from one company's trips, the gain remains: +3.0 pp for Uber, +4.1 pp for Lyft ([Stage 7](../reports/p7_experiments/README.md), exp 08).
- **Two summer months of one year.** July is a clean confirmation, but no other season or city was tested.
- **"SOTA" holds only against this project's models.** There is no public benchmark for this task. A short search found repositioning work that simulates future vehicle states, so using future supply is not new in itself; no exact match for this estimator was found, which is not proof of novelty.
- The destination is the recorded drop-off zone; a rider may change it during the trip.
- The label is still a proxy, and advice followed by many drivers would change the flows.

## Run

    python sota/build_inflight.py      # about 1 minute, writes processed/inflight.npz
    python sota/retrain.py             # reference: ranker retrained with the same inputs
    python sota/run.py test            # June, results in sota/tables/
    python sota/july.py data           # July: download (468 MB) and build under <data_root>/july; then: boosted, forest, retrained
    python sota/run.py july
    python -m pytest sota/test_sota.py # gradient, label delay, leakage on real data

The small tests are in `experiments/` (run with `PYTHONPATH=sota`, T1 first, then T2 `base` and `teacher`, T6, and the rest); `run.py val` needs T2 `base`.
