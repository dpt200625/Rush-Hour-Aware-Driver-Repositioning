# Rush-Hour-Aware Driver Repositioning with Urban Demand Clusters

After a ride-hailing driver drops off a passenger in zone *i* at time *t*, which nearby zone offers the best chance of the next pickup? This project ranks candidate destination zones by predicted near-future demand and studies how the answer changes between the **evening rush hour** and **normal hours** in New York City.

## Task

| | |
|---|---|
| Decision state | Origin zone *i*, decision time *t* (30-minute grid) |
| Candidates | Stay in *i* + the *K* = 7 nearest zones by centroid distance |
| Label | *y* = 1 for the candidate with the most observed requests in [*t* + τ<sub>ij</sub>, *t* + τ<sub>ij</sub> + 30 min], where τ<sub>ij</sub> is the estimated travel time |
| Learning setup | Binary classification per candidate, then ranking within each decision state |
| Segments | Rush: weekdays 17:00–19:00 · Normal: weekdays 10:00–12:00 (public holidays excluded) |
| Primary metrics | Hit@1, NDCG@3 |
| Secondary metrics | PR-AUC, mean estimated travel time of the chosen zone, inference time |

The label is a proxy built from recorded trips. It measures observed demand, not the probability that a driver actually finds a passenger.

## Models

| ID | Model | Role |
|---|---|---|
| R | Always-Stay, Random, Persistence | Reference baselines |
| B0 | Historical Average | Statistical baseline |
| B1 | k-Nearest Neighbors | Instance-based classifier |
| B2 | Decision Tree | Interpretable classifier |
| B3 | Random Forest | Main supervised baseline |
| B4 | XGBoost | Strong tabular baseline |
| B5 | Cluster-Informed XGBoost | Proposed: B4 + K-means demand-profile cluster features |
| B6 | Graph Neural Network | Optional spatial baseline |

All models share the same candidates, labels, splits and metrics. K-means is used only to build features for B5, and it is fitted on the training period only.

## Dataset

**Source.** NYC Taxi & Limousine Commission (TLC), *TLC Trip Record Data*, High Volume For-Hire Vehicle (HVFHV) trip records.

- Trip records: <https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>
- Data dictionary: [HVFHS Trip Records Data Dictionary (PDF)](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_hvfhs.pdf)
- Zone lookup: [`taxi_zone_lookup.csv`](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv)
- Zone boundaries: [`taxi_zones.zip`](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip) (shapefile)
- Terms of use: [NYC.gov Terms of Use](https://www.nyc.gov/home/terms-of-use.page)

**Files used.**

| File | Records | Size | Role |
|---|---:|---:|---|
| `fhvhv_tripdata_2024-03.parquet` | 21,280,788 | 508 MB | Warm-up (lag features only) |
| `fhvhv_tripdata_2024-04.parquet` | 19,733,038 | 476 MB | Train |
| `fhvhv_tripdata_2024-05.parquet` | 20,704,538 | 499 MB | Train / validation |
| `fhvhv_tripdata_2024-06.parquet` | 20,123,226 | 484 MB | Test |

Each file is available at `https://d37ci6vzurychx.cloudfront.net/trip-data/<file>`.

**Fields used.** `request_datetime`, `pickup_datetime`, `dropoff_datetime`, `PULocationID`, `DOLocationID`, `trip_time`, `trip_miles`, `hvfhs_license_num`.

**Splits.** The data are split chronologically. All candidates of a decision state stay in the same partition, and every label window lies inside its partition.

| Partition | Period |
|---|---|
| Warm-up | 2024-03-01 – 2024-03-31 |
| Train | 2024-04-01 – 2024-05-15 |
| Validation | 2024-05-16 – 2024-05-31 |
| Test | 2024-06-01 – 2024-06-30 |

**Scope.** The study covers Manhattan taxi zones, excluding the island zones 103–105. Holidays (2024-05-27, 2024-06-19) are not treated as weekdays.

**Citation.**

```bibtex
@misc{nyctlc_hvfhv_2024,
  author       = {{NYC Taxi and Limousine Commission}},
  title        = {{TLC Trip Record Data: High Volume For-Hire Vehicle Trip Records, March--June 2024}},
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
pip install -e .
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

| Stage | Description | Status |
|---|---|---|
| 1 | Download, audit and clean raw data | Done: [report](reports/p1_data_audit/README.md) |
| 2 | Zone × time aggregation, travel-time estimates | Planned |
| 3 | Decision states, candidates, features, labels | Planned |
| 4 | Baselines R, B0–B3 | Planned |
| 5 | B4, B5 and ablations | Planned |
| 6 | Final test evaluation | Planned |

## Results

| Stage | Highlights |
|---|---|
| [1 · Data audit & EDA](reports/p1_data_audit/README.md) | 81.8 M trips, 1,110 removed. In rush hour Manhattan requests are 1.5× the normal window, and 27 of 66 zones flip from a driver surplus to a request surplus. |

Model results (Hit@1 and NDCG@3 per model on the rush, normal and all-hours segments, with day-level bootstrap confidence intervals) will be added to `reports/`.

## License

[MIT](LICENSE)
