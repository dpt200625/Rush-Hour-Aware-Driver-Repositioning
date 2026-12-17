"""Stage 5 (B5): group zones by the shape of their daily net-demand profile, fitted on train days only.

A zone's profile is its mean net (requests - drop-offs) per 30-minute slot, on workdays and on other
days side by side, z-scored within the zone so that K-means groups zones by when they gain or lose
drivers, not by how busy they are.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from rushhour.config import DAY_MINUTES, Config

CLUSTER_COLUMNS = ["dest_cluster", "origin_cluster", "same_cluster", "cluster_profile_net"]


def zone_profiles(events: pd.DataFrame, zones: list[int], start, end, is_workday, bin_minutes: int) -> pd.DataFrame:
    """Zones x (workday, slot): mean net per day in [start, end), z-scored per zone."""
    ev = events[(events["minute"] >= start) & (events["minute"] < end) & events["zone_id"].isin(zones)]
    days = pd.date_range(start, end, freq="D", inclusive="left")
    day_type = pd.Series([is_workday(d.date()) for d in days], index=days)
    workday = ev["minute"].dt.normalize().map(day_type).rename("workday")
    slot = ((ev["minute"].dt.hour * 60 + ev["minute"].dt.minute) // bin_minutes).rename("slot")
    net = (ev["requests"] - ev["dropoffs"]).groupby([ev["zone_id"], workday, slot]).sum()
    mean = net / day_type.value_counts().reindex(net.index.get_level_values("workday")).to_numpy()
    grid = pd.MultiIndex.from_product([[True, False], range(DAY_MINUTES // bin_minutes)], names=["workday", "slot"])
    profile = mean.unstack(["workday", "slot"]).reindex(index=zones, columns=grid, fill_value=0).fillna(0)
    return profile.sub(profile.mean(axis=1), axis=0).div(profile.std(axis=1).replace(0, 1), axis=0)


def fit_clusters(profiles: pd.DataFrame, ks: list[int], seed: int) -> tuple[dict[int, pd.Series], pd.Series]:
    """K-means for every k: zone -> cluster labels, and the silhouette score of each k."""
    labels, silhouette = {}, {}
    for k in ks:
        fit = KMeans(k, n_init=20, random_state=seed).fit(profiles)
        labels[k] = pd.Series(fit.labels_, index=profiles.index, name="cluster")
        silhouette[k] = silhouette_score(profiles, fit.labels_)
    return labels, pd.Series(silhouette, name="silhouette")


def shuffled(labels: pd.Series, seed: int) -> pd.Series:
    """The same cluster sizes assigned to random zones (ablation: does the grouping itself matter?)."""
    return pd.Series(np.random.default_rng(seed).permutation(labels.to_numpy()), index=labels.index, name=labels.name)


def cluster_features(rows: pd.DataFrame, labels: pd.Series, profiles: pd.DataFrame, cfg: Config) -> dict:
    """Cluster of the candidate and the origin, whether they match, and the candidate cluster's mean
    profile (z-scored net) in the slot and day type of the arrival t + tau."""
    bin_minutes = cfg["time"]["bin_minutes"]
    centres = profiles.groupby(labels).mean()  # cluster x (workday, slot)
    arrive = rows["t"] + pd.to_timedelta(rows["tau_min"], unit="min")
    workday = arrive.dt.normalize().map({d: cfg.is_workday(d.date()) for d in arrive.dt.normalize().unique()})
    slot = (arrive.dt.hour * 60 + arrive.dt.minute) // bin_minutes
    dest, origin = labels.reindex(rows["dest"]).to_numpy(), labels.reindex(rows["origin"]).to_numpy()
    column = centres.columns.get_indexer(pd.MultiIndex.from_arrays([workday.to_numpy(), slot.to_numpy()]))
    clusters = pd.CategoricalDtype(sorted(labels.unique()))
    return {
        "dest_cluster": pd.Categorical(dest, dtype=clusters),
        "origin_cluster": pd.Categorical(origin, dtype=clusters),
        "same_cluster": dest == origin,
        "cluster_profile_net": centres.to_numpy()[centres.index.get_indexer(dest), column].astype("float32"),
    }
