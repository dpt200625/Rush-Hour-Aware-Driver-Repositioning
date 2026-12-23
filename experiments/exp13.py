"""Exp 13 · Complexity · How much complexity does each point of accuracy cost?

Hypothesis: the light method (no ranker) beats the ranker.
Method:     inputs, tree nodes and size on disk (from exp04) next to July Hit@1 (from exp01); paired test on June + July.
"""
import numpy as np
import pandas as pd

from common import B3, B4, RANKER, TABLES, compare, days, hits, primary, rows, save, score, weights

cost = pd.read_csv(TABLES / "exp04_training.csv").set_index("model")
hit = pd.read_csv(TABLES / "exp01_models.csv").query("month == 'july'").set_index("model")["hit"]
head = cost.loc["Adapter (head + weights)"]
old, retrained = cost.loc[RANKER], cost.loc["Ranker retrained, same inputs"]
# model: (inputs, tree nodes, fitted weights, kB); the head reads 21 inputs and the adapter 8 terms
table = [("B0 · history", 1, 0, 0, 0), ("Flow balance, 0 parameters", 2, 0, 0, 0), (B3, 32, cost.loc[B3, "nodes"], 0, cost.loc[B3, "kb"]),
         (B4, 46, cost.loc[B4, "nodes"], 0, cost.loc[B4, "kb"]), ("Ranker (frozen)", 50, old["nodes"], 0, old["kb"]),
         ("Method without the ranker", 21 + 6, head["nodes"], 7, head["kb"]), ("Ranker retrained, same inputs", 55, retrained["nodes"], 0, retrained["kb"]),
         ("Method", 50 + 21 + 6, old["nodes"] + head["nodes"], 8, old["kb"] + head["kb"])]
table = pd.DataFrame(table, columns=["model", "inputs", "tree_nodes", "weights", "kb"])
save("exp13_complexity", table.assign(july_hit=table["model"].map(hit)), 1)

theta = weights(rows("calib"), ranker=False)
data = [rows(m) for m in ("june", "july")]
light = np.concatenate([hits(d, score(d, theta, ranker=False)) for d in data])
ranker = np.concatenate([hits(d, d["frozen"]) for d in data])
g = compare(light, ranker, np.concatenate([days(d) for d in data]))
primary("exp13", "light method − ranker, pp", g["diff"], g["low"], g["high"], g["p"], g["low"] > 0)
