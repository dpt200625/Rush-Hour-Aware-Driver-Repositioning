# Rush-Hour-Aware Driver Repositioning with Urban Demand Clusters

After a ride-hailing driver drops off a passenger in zone *i* at time *t*, which nearby zone offers the best chance of the next pickup? This project ranks candidate destination zones by predicted near-future demand, net of competing drivers, and studies how the answer changes between the **morning and evening rush hours** and **normal hours** in New York City.

**Result.** The final method finds the best of 8 zones in **59.8 %** of states in July 2024, a month never opened during development. The 28-day history reaches 54.0 % and the best earlier model 57.0 %.

## Demo

**[rush-hour-driver.streamlit.app](https://rush-hour-driver.streamlit.app)**: pick a moment in July 2024, click the driver's zone, and compare the advice with what really happened. The app sleeps when nobody uses it, so it may have to wake up first.

[![Demo](reports/figures/demo.png)](https://rush-hour-driver.streamlit.app)

## Final method: flow-balance adapter

![Flow and architecture](reports/p7_experiments/figures/architecture.svg)

Drivers who are still carrying a passenger will soon be free and compete for the next request. The method predicts where they will arrive, compares that and the recent counts with the usual level, and corrects a frozen XGBoost ranker with 8 readable weights. Code and theory: [`sota/`](sota/README.md).

### Accuracy

![Accuracy](reports/p7_experiments/figures/accuracy.png)

- It beats every earlier model in both test months: +2.9 pp over the ranker (95 % CI +2.6 to +3.3) and +5.9 pp over the 28-day history.
- Trips under way create almost all of the gain. A ranker retrained with the same new inputs comes within 0.2 pp.

### Efficiency

![Efficiency](reports/p7_experiments/figures/efficiency.png)

- One answer from raw events takes about 0.3 s on a laptop CPU, 80 ms more than the ranker. This misses the 100 ms target set beforehand.
- All 66 zones together take about as long as one answer, so the city can be refreshed every minute and each request becomes a lookup.

### Robustness

![Robustness](reports/p7_experiments/figures/robustness.png)

- With 20 % of live trips lost the method keeps a lead of +2.1 pp. Built from Uber trips only, it still leads by +3.0 pp.
- **It needs fresh data:** with a feed 15 minutes late, fixed weights fall below the ranker (−0.5 pp). Online weights stayed above it in every case tested, but were added after seeing this result.

All 16 experiments, including those that failed: [report](reports/p7_experiments/README.md) · [scripts](experiments).

## Task

| | |
|---|---|
| Decision state | Origin zone *i*, decision time *t* (30-minute grid) |
| Candidates | Stay in *i* + the *K* = 7 nearest zones by centroid distance |
| Label | *y* = 1 for the candidate with the largest **net demand** (requests − drop-offs) in [*t* + τ<sub>ij</sub>, *t* + τ<sub>ij</sub> + 30 min], where τ<sub>ij</sub> is the estimated travel time; raw request counts are a sensitivity check |
| Features | Known before *t* only: recent requests / drop-offs at the candidate and origin, the candidate's 28-day history in its arrival window, driver approach time, travel time, calendar, and gaps to the best candidate of the same state |
| Learning setup | Binary classification per candidate, then ranking within each decision state; XGBoost learning-to-rank (`rank:ndcg`) and one XGBoost regressor on the same target are compared |
| Segments | Rush: workdays 07:00–09:00 (AM) and 17:00–19:00 (PM) · Normal: all other workday hours, also reported as night / midday / evening · Weekends and holidays reported separately |
| Primary metrics | Hit@1; NDCG@3 with gain log1p(max(net, 0)), where states with no positive candidate are reported separately |
| Secondary metrics | PR-AUC, regret (net of the best candidate − net of the chosen one), mean estimated travel time of the chosen zone, inference time |

Models are trained on all hours; segments only slice the evaluation. The label is a proxy built from recorded trips: drop-offs stand in for drivers who become free, so it measures observed demand net of that supply, not the probability that a driver actually finds a passenger.

## Models

| ID | Model | Role |
|---|---|---|
| R | Always-Stay, Random, Persistence | Reference baselines |
| B0 | Historical Average | Statistical baseline |
| B1 | k-Nearest Neighbors | Instance-based classifier |
| B2 | Decision Tree | Interpretable classifier |
| B3 | Random Forest | Main supervised baseline |
| B4 | XGBoost | Strong tabular baseline |
| B5 | Cluster-Informed XGBoost | First proposal: B4 + K-means demand-profile cluster features |
| B6 | Graph Neural Network | Optional spatial baseline; left for later work |
| Ranker | XGBoost learning-to-rank | Learns the order within each decision state directly, with a binary or a graded label |
| Ref | XGBoost regression | Predicts net demand per candidate and ranks it the same way; shows what the 0/1 label loses |
| **Final** | Flow-balance adapter | Frozen ranker corrected by trips under way and recent surprises |

All models share the same candidates, labels, splits and metrics. K-means is used only to build features for B5, and it is fitted on the training period only.

## ML process

The stages follow the knowledge-discovery (KDD) process. When an evaluation is weak, the project steps back to an earlier stage instead of tuning the model harder.

![KDD process](reports/figures/kdd.png)

| KDD step | Stages | Feedback so far |
|---|---|---|
| Selection | 1: HVFHV records, Uber, 66 Manhattan zones, March–June 2024 | |
| Preprocessing | 1: cleaning (0.88 % removed) · 2: zone × minute events | Gate 1: label changed from raw requests to net demand |
| Transformation | 2: travel time, label · 3: features, splits | Stage 3 found approach-time leakage and went back to Stage 2 aggregation |
| Mining / modelling | 4: baselines · 5: B4, B5, learning-to-rank | Stage 5: the XGBoost grid is flat; the gain comes from the new features |
| Interpretation / evaluation | 4–5: validation · 6: test month, scored once · 7: fresh month and 16 experiments | Stage 4 models barely beat B0 and agree with it in 91 % of states, so Stage 5 first goes back to transformation (new history and within-state features), which adds 0.7 pp |
| Knowledge | reports, README | Stage 6 confirms on June that the ranker beats the forest; its lead over B4 / B5 and the clusters' weekend gain do not replicate |

## Dataset

**Source.** NYC Taxi & Limousine Commission (TLC), *TLC Trip Record Data*, High Volume For-Hire Vehicle (HVFHV) trip records.

- Trip records: <https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>
- Data dictionary: [HVFHS Trip Records Data Dictionary (PDF)](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_hvfhs.pdf)
- Zone lookup: [`taxi_zone_lookup.csv`](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv)
- Zone boundaries: [`taxi_zones.zip`](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip) (shapefile)
- Same trips on NYC Open Data: [2024 High Volume FHV Trip Data, `bqxa-629f`](https://data.cityofnewyork.us/d/bqxa-629f)
- Terms of use: [NYC.gov Terms of Use](https://www.nyc.gov/main/terms-of-use)

**Files used.**

| File | Records | Size | Role |
|---|---:|---:|---|
| `fhvhv_tripdata_2024-03.parquet` | 21,280,788 | 508 MB | Warm-up (lag features only) |
| `fhvhv_tripdata_2024-04.parquet` | 19,733,038 | 476 MB | Train |
| `fhvhv_tripdata_2024-05.parquet` | 20,704,538 | 499 MB | Train / validation |
| `fhvhv_tripdata_2024-06.parquet` | 20,123,226 | 484 MB | Test |
| `fhvhv_tripdata_2024-07.parquet` | 19,182,934 | 468 MB | Fresh test for the final method |

Each file is available at `https://d37ci6vzurychx.cloudfront.net/trip-data/<file>`.

**Fields used.** `request_datetime`, `pickup_datetime`, `dropoff_datetime`, `PULocationID`, `DOLocationID`, `trip_time`, `trip_miles`, `hvfhs_license_num`, and `on_scene_datetime` (reported by Uber only) for the driver approach-time feature.

**Splits.** The data are split chronologically. All candidates of a decision state stay in the same partition, and every label window lies inside its partition.

| Partition | Period |
|---|---|
| Warm-up | 2024-03-01 – 2024-03-31 |
| Train | 2024-04-01 – 2024-05-15 |
| Validation | 2024-05-16 – 2024-05-31 |
| Test | 2024-06-01 – 2024-06-30 |
| Fresh test | 2024-07-01 – 2024-07-31 |

**Scope.** The study covers Manhattan taxi zones, excluding the island zones 103–105. Holidays (2024-05-27, 2024-06-19, 2024-07-04) are not treated as weekdays.

**What is republished.** The demo data hold only counts and averages per zone and time, computed here from cleaned Manhattan trips, and no individual trips. This is a personal project, not affiliated with the City of New York, Uber or Lyft.

**Citation.**

```bibtex
@misc{nyctlc_hvfhv_2024,
  author       = {{NYC Taxi and Limousine Commission}},
  title        = {{TLC Trip Record Data: High Volume For-Hire Vehicle Trip Records, March--July 2024}},
  howpublished = {\url{https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page}},
  note         = {Accessed 2026-10-26}
}
```

## Reproducing

Requires Python 3.12+.

```bash
git clone https://github.com/dpt200625/Rush-Hour-Aware-Driver-Repositioning.git
cd Rush-Hour-Aware-Driver-Repositioning
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Point the project to a data directory with about 5 GB of free space:

```bash
export RUSHHOUR_DATA_ROOT=/path/to/nyc-tlc   # Windows PowerShell: $env:RUSHHOUR_DATA_ROOT="D:\path\to\nyc-tlc"
```

Run the test suite:

```bash
pytest
```

All experiment settings live in [`configs/default.yaml`](configs/default.yaml).

**Stage 1: download and audit the data** (~2 GB download, ~10 min to run the notebook):

```bash
python -m rushhour.download
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_audit_eda.ipynb
```

**Stage 2: aggregate events, fit travel time, audit the label** (~7 min):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/02_aggregation_travel_time.ipynb
```

**Stage 3: build the modelling table and check it for leakage** (~1 min):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/03_modelling_table.ipynb
```

**Stage 4: fit and compare the baselines on validation** (~11 min):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/04_baselines.ipynb
```

**Stage 5: diagnose, add features, fit B4, B5 and the rankers** (~45 min):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/05_models.ipynb
```

**Stage 6: refit on train + validation and score the test month once** (~10 min):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/06_test.ipynb
```

**Final method and Stage 7: build the final method, fetch July, run the experiments**: see [`sota/`](sota/README.md#run) and the [Stage 7 report](reports/p7_experiments/README.md#run).

**Train the final method** (~2 min, after stages 1–6, `sota/build_inflight.py` and `sota/july.py data`):

```bash
python -m rushhour.train         # writes <data_root>/models/flow_balance.joblib and prints July Hit@1: 59.75 %
```

**Run the demo and the API** on the July 2024 replay; both use the same prediction code:

```bash
streamlit run demo/app.py        # map: pick a moment, click the driver's zone, compare with what happened
uvicorn rushhour.api:app         # docs at http://localhost:8000/docs
curl "http://localhost:8000/recommend?zone=239&time=2024-07-10T17:30&k=3"
```

Neither needs the trip data: the model and the July counts (19 MB) are downloaded on first use. `docker compose up` starts both in containers limited to 690 MB of memory.

| Stage | Description | Status |
|---|---|---|
| 1 | Download, audit and clean raw data | Done: [report](reports/p1_data_audit/README.md) |
| 2 | Zone × minute events, candidates, travel time, label audit | Done: [report](reports/p2_aggregation/README.md) |
| 3 | Decision states, features, labels, splits, leakage checks | Done: [report](reports/p3_modelling_table/README.md) |
| 4 | Baselines R, B0–B3 | Done: [report](reports/p4_baselines/README.md) |
| 5 | B4, B5, learning-to-rank, ablations, SHAP | Done: [report](reports/p5_models/README.md) |
| 6 | Test evaluation of the Stage 4–5 models | Done: [report](reports/p6_test/README.md) |
| 7 | Final method and 16 experiments | Done: [method](sota/README.md), [report](reports/p7_experiments/README.md) |
| 8 | Product: training script, API, map demo, Docker, CI, deployment | Done: [demo](https://rush-hour-driver.streamlit.app) |

## Results

| Stage | Highlights |
|---|---|
| [1 · Data audit & EDA](reports/p1_data_audit/README.md) | 81.8 M trips, 0.88 % removed (mostly reserved rides). Workdays have an AM and a PM peak that are mirror images: 39 of 66 Manhattan zones switch between a driver surplus and a request surplus. |
| [2 · Aggregation & travel time](reports/p2_aggregation/README.md) | Travel time τ fitted without count thresholds (0.85 min error). The net label is the busiest candidate in only 28 % of states, against 60 % for raw counts. |
| [3 · Modelling table](reports/p3_modelling_table/README.md) | 190 k decision states, 2.09 M rows, 32 past-only features (46 after Stage 5); all leakage checks pass. One feature alone, the 28-day history (B0), already finds the net label in 55 % of train states (68 % in AM rush), which sets the bar for the models. |
| [4 · Baselines](reports/p4_baselines/README.md) | On validation, B0 finds the label in 52.0 % of states. The best classic model, a random forest, reaches 54.0 % (+2.0 pp, 95 % CI +1.6 to +2.4 over 16 bootstrapped days); a decision tree adds 1.4 pp and kNN no significant gain. The gain is smallest in AM rush (+0.5 pp), where history is already strong. |
| [5 · Models](reports/p5_models/README.md) | The label is noisy: even a perfect model would find it in at most about 67 % of states. New history features (same weekday, recency, spread) add 0.7 pp; the best model, an XGBoost **ranker with a graded label, reaches 55.1 %** (+3.1 pp over B0, +1.2 pp over the forest). Zone clusters (B5) meet the pre-set criterion only on weekends (+0.2 pp) and barely beat random clusters. |
| [6 · Test month](reports/p6_test/README.md) | **June 2024 (93 k states, scored once):** the graded ranker finds the best zone in **56.1 %** of states, +2.8 pp over the 28-day history and +0.9 pp (95 % CI +0.5 to +1.2) over the random forest, the pre-set primary test. It ties B4 / B5 on accuracy but scores 4 × faster. Gains are largest at night, in the evening and on weekends (+3 to +4 pp) and smallest in the rush hours (+1.4 pp); zone clusters add nothing. |
| [7 · Final method & experiments](reports/p7_experiments/README.md) | The flow-balance adapter reaches **59.2 %** in June and **59.8 %** in July, +2.9 pp over the ranker. The gain holds in all 66 zones and over nine weeks. Weak points: a late feed, and latency above target. |
| 8 · Product | The deployed demo redraws in 0.75 s (median of 20 new moments, one user). Demo and API each stay under 600 MiB of memory in Docker. |


## License

[MIT](LICENSE)
