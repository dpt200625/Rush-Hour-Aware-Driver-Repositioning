"""Write the expected drop-offs of trips under way; the duration model is fitted up to 8 May (before the holdout)."""
import numpy as np

from rushhour import load_config
from rushhour.inflight import OFFSETS, expected_dropoffs, fit_durations, open_trips
from rushhour.zones import zone_table

cfg = load_config()
z = zone_table(cfg)
ids = sorted(z.loc[z["in_study"], "zone_id"].tolist())
con = open_trips(cfg)
grid, cum = expected_dropoffs(con, fit_durations(con, ids, "2024-03-01", "2024-05-09"), ids, "2024-03-01", "2024-07-01")
np.savez_compressed(cfg.data_dir("processed") / "inflight.npz", times=grid.to_numpy(), zones=ids, offsets=OFFSETS, cum=cum.astype("float32"))
print(cum.shape, "mean expected drop-offs in the next 30 min:", cum[..., 6].mean().round(1))
