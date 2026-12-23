"""One table with the primary result of all 16 experiments; Holm correction over the 16 p-values."""
import pandas as pd

from common import TABLES, holm, save

table = pd.concat([pd.read_csv(TABLES / f"exp{i:02d}_primary.csv") for i in range(1, 17)], ignore_index=True)
table["p_holm"] = holm(table["p"])
table["verdict"] = (table["supported"] & (table["p_holm"] < 0.05)).map({True: "supported", False: "not supported"})
save("summary", table.drop(columns="supported"), 4)
