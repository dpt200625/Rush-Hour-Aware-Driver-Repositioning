"""Draws every results figure from the saved tables: `python experiments/figures.py [name ...]`."""

from __future__ import annotations

import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ROOT, TABLES

FIGURES = ROOT / "reports" / "p7_experiments" / "figures"
BLUE, ORANGE, INK, SOFT, GREY, PALE = "#2a78d6", "#eb6834", "#1f2933", "#5f6b76", "#9aa5b1", "#dfe4e9"
MM = 1 / 25.4
NAMES = {"B0 · history": "28-day history", "Flow balance, 0 parameters": "Flow balance, no fitting", "B3 · random forest": "Random forest",
         "B4 · XGBoost": "XGBoost", "Ranker (frozen)": "Ranker", "Ranker · graded label": "Ranker", "Method without the ranker": "Method without ranker",
         "Ranker retrained, same inputs": "Ranker retrained", "Adapter (head + weights)": "Adapter only", "Method": "Method"}
SEGMENTS = {"night": "Night", "am_rush": "AM rush", "midday": "Midday", "pm_rush": "PM rush", "evening": "Evening", "weekend": "Weekend, holiday"}
mpl.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "axes.edgecolor": SOFT, "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.labelcolor": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.titlelocation": "left", "axes.titlepad": 7})


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"{name}.csv")


def panels(widths: list[float], height: float, gap: float = 0.35, share_y: bool = False):
    fig, axes = plt.subplots(1, len(widths), figsize=(183 * MM, height * MM), width_ratios=widths, sharey=share_y, layout="constrained")
    fig.get_layout_engine().set(wspace=gap / 6, w_pad=0.04, h_pad=0.04)
    axes = np.atleast_1d(axes)
    for ax, letter in zip(axes, "abcdef"):
        ax.annotate(letter, (0, 1), (-4, 9), xycoords="axes fraction", textcoords="offset points", weight="bold", fontsize=9, ha="right")
    return fig, axes


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=300, facecolor="white")
    plt.close(fig)
    print(name)


def dots(ax, x, low, high, y, color, **kw) -> None:
    ax.errorbar(x, y, xerr=[np.subtract(x, low), np.subtract(high, x)], fmt="o", color=color, ms=kw.pop("ms", 4), lw=1.1, capsize=0, **kw)


def line(ax, x, d: pd.DataFrame, color, label, style="-") -> None:
    ax.plot(x, d["hit"], style, color=color, lw=1.4, marker="o", ms=3.5, label=label)
    ax.fill_between(x, d["low"], d["high"], color=color, alpha=0.12, lw=0)


# --- README figures ----------------------------------------------------------------------------

def accuracy() -> None:
    models, gaps = read("exp01_models"), read("exp01_gaps")
    order = models[models["month"] == "july"].sort_values("hit")["model"].tolist()
    fig, (a, b) = panels([1, 1.05], 66)
    for month, color, shift in (("june", GREY, -0.14), ("july", BLUE, 0.14)):
        m = models[models["month"] == month].set_index("model").loc[order]
        a.scatter(m["hit"], np.arange(len(order)) + shift, s=20, color=color, label=month.title(), zorder=3)
        g = gaps[gaps["scope"] == month].set_index("method_minus").loc[order[:-1]]
        dots(b, g["diff"], g["low"], g["high"], np.arange(len(g)) + shift, color)
    july = models[models["month"] == "july"].set_index("model").loc[order, "hit"]
    for i, v in enumerate(july):
        a.text(v + 0.25, i + 0.14, f"{v:.1f}", va="center", fontsize=6.5)
    a.set(yticks=range(len(order)), xlim=(52.6, 61), xlabel="States where the best zone is found (%)", title="Accuracy on two test months")
    a.set_yticklabels([NAMES[m] for m in order])
    a.get_yticklabels()[-1].set_weight("bold")
    a.grid(axis="y", color=PALE, lw=0.5)
    a.set_axisbelow(True)
    a.legend(loc="lower right", handletextpad=0.1)
    b.axvline(0, color=SOFT, lw=0.8, ls=(0, (3, 3)))
    b.set(yticks=range(len(order) - 1), ylim=a.get_ylim(), xlim=(-0.5, 7.4), xlabel="Lead of the method (pp, 95 % CI over days)", title="Lead over each model")
    b.set_yticklabels([NAMES[m] for m in order[:-1]])
    save(fig, "accuracy")


def efficiency() -> None:
    ms, hit = read("exp05_latency"), read("exp01_models").query("month == 'july'").set_index("model")
    one = ms[ms["request"] == "one driver"].set_index("model")
    fig, (a, b) = panels([1.25, 1], 62)
    for key, model, color, place in (("B0 · history", "B0 · history", GREY, (42, -2.5)), ("B3 · random forest", "B3 · random forest", GREY, (4, -10)),
                                     ("B4 · XGBoost", "B4 · XGBoost", GREY, (-7, -4)), ("Ranker · graded label", "Ranker (frozen)", ORANGE, (-4, 5)), ("Method", "Method", BLUE, (-4, 6))):
        r, h = one.loc[key], hit.loc[model]
        a.plot([r["p50"], r["p95"]], [h["hit"]] * 2, color=color, lw=1.2)
        a.plot(r["p95"], h["hit"], "|", color=color, ms=6)
        a.scatter(r["p50"], h["hit"], s=26, color=color, zorder=3)
        a.annotate(NAMES[model], (r["p50"], h["hit"]), place, textcoords="offset points", ha="left" if place[0] > 0 else "right", color=color if color != GREY else INK, weight="bold" if model == "Method" else None)
    a.axvline(100, color=SOFT, lw=0.8, ls=(0, (3, 3)))
    a.text(100, 60.75, " 100 ms", fontsize=6.5, color=SOFT, va="top")
    a.set(xlabel="Time to answer one driver (ms); dot = median, tick = 95th percentile", ylabel="Hit@1 on July (%)", ylim=(53, 60.8), title="Accuracy against waiting time")
    a.set_xlim(0, None)
    parts = [("part: ranker features", "Ranker inputs", PALE), ("part: ranker", "Ranker", ORANGE), ("part: trips under way", "Trips under way", BLUE), ("part: surprises, head, weights", "Surprises, head, weights", "#8fbcf0")]
    for y, request in enumerate(("whole city", "one driver")):
        d, left = ms[ms["request"] == request].set_index("model"), 0
        for key, label, color in parts:
            b.barh(y, d.loc[key, "p50"], left=left, color=color, height=0.5, label=label if y else None)
            left += d.loc[key, "p50"]
        b.text(left + 3, y, f"{d.loc['Method', 'p50']:.0f} ms", va="center", fontsize=6.5)
    b.set(yticks=[0, 1], yticklabels=["66 zones\nat once", "1 driver"], xlabel="Median time (ms)", title="Where the time goes")
    b.set_xlim(0, b.get_xlim()[1] * 1.12)
    b.set_ylim(-0.5, 2.25)
    b.legend(loc="upper left", ncols=2, handlelength=1, columnspacing=1)
    save(fig, "efficiency")


def robustness() -> None:
    noise, late = read("exp06_noise"), read("exp07_delay")
    sets = [(noise[noise["noise"] == "lost trips"], "share", "Live trips lost (%)", "Lost trips"),
            (noise[noise["noise"] == "wrong destination"], "share", "Wrong destinations (%)", "Wrong destinations"),
            (late, "late_min", "Feed delay (minutes)", "Late feed")]
    fig, axes = panels([1, 1, 1], 60, share_y=True)
    for ax, (d, x, label, title) in zip(axes, sets):
        for model, color, name in (("method − ranker", BLUE, "Method, fixed weights"), ("method, online weights − ranker", "#1baf7a", "Method, online weights")):
            m = d[d["model"] == model]
            line(ax, m[x], m, color, name)
        ax.axhline(0, color=ORANGE, lw=1.2, ls=(0, (3, 3)))
        ax.set(xlabel=label, title=title, xticks=sorted(d[x].unique()))
    axes[0].set_ylabel("Gain over the ranker (pp, 95 % CI)")
    axes[0].text(0, -0.12, "Ranker on the same feed", fontsize=6.5, color=ORANGE, va="top")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(fig, "robustness")


# --- report figures ----------------------------------------------------------------------------

def gain() -> None:
    abl = read("exp02_ablation").query("scope == 'both' and variant != 'Full method'").sort_values("diff", ascending=False)
    seg, lead = read("exp03_segments"), read("exp03_lead")
    fig, (a, b, c) = panels([1, 1, 0.9], 58)
    dots(a, abl["diff"], abl["low"], abl["high"], range(len(abl)), BLUE)
    a.set(yticks=range(len(abl)), yticklabels=[v.replace("− ", "").capitalize() for v in abl["variant"]], xlabel="Change in Hit@1 when removed (pp)", title="What creates the gain")
    seg = seg.sort_values("diff")
    dots(b, seg["diff"], seg["low"], seg["high"], range(len(seg)), BLUE)
    b.set(yticks=range(len(seg)), yticklabels=[SEGMENTS[s] for s in seg["segment"]], xlabel="Gain over the ranker (pp)", title="When it helps")
    dots(c, lead["diff"], lead["low"], lead["high"], range(len(lead)), BLUE)
    c.set(yticks=range(len(lead)), yticklabels=lead["lead"], ylabel="Lead of the best zone (trips)", xlabel="Gain over the ranker (pp)", title="Close calls and clear ones")
    for ax in (a, b, c):
        ax.axvline(0, color=SOFT, lw=0.8, ls=(0, (3, 3)))
        ax.margins(y=0.12)
    save(fig, "gain")


def scale() -> None:
    curve, times, train = read("exp09_learning_curve"), read("exp10_time"), read("exp04_training")
    fig, (a, b, c) = panels([1.1, 1, 1.1], 60)
    for model, color, name in (("Ranker", ORANGE, "Ranker"), ("Ranker + flow inputs", GREY, "Ranker + new inputs"), ("Light method", BLUE, "Method without ranker")):
        m = curve[curve["model"] == model]
        a.plot(m["train_days"], m["hit"], "o-", color=color, ms=3.5, lw=1.4, label=name)
    a.set(xscale="log", xlabel="Days of training data", ylabel="Hit@1 on July (%)", title="Data needed")
    a.set_xticks([7, 14, 28, 61], ["7", "14", "28", "61"])
    a.minorticks_off()
    a.set_ylim(55.8, 60)
    a.legend(loc="center right", bbox_to_anchor=(1.02, 0.42))
    for part, color, name in (("ranker", ORANGE, "Ranker"), ("method", BLUE, "Method")):
        b.plot(times["states"], times[part], "o-", color=color, ms=3.5, lw=1.4, label=name)
    b.set(xscale="log", yscale="log", xlabel="States scored", ylabel="Seconds", title="Scoring time")
    b.set_xticks([3e3, 1e4, 3e4, 1e5], ["3k", "10k", "30k", "100k"])
    b.set_yticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
    b.minorticks_off()
    b.legend(loc="upper left")
    train = train.sort_values("seconds")
    colors = [BLUE if "Adapter" in m else GREY for m in train["model"]]
    c.barh(range(len(train)), train["seconds"], color=colors, height=0.6)
    for i, (s, mb) in enumerate(zip(train["seconds"], train["peak_mb"])):
        c.text(s, i, f" {s:.0f} s, {mb / 1000:.1f} GB", va="center", fontsize=6.5)
    c.set(yticks=range(len(train)), yticklabels=[NAMES[m] for m in train["model"]], xlabel="Training time (s), extra peak memory", title="Training cost")
    c.set_xlim(0, train["seconds"].max() * 1.45)
    save(fig, "scale")


def explain() -> None:
    w, bins, why = read("exp11_weights"), read("exp12_arrival_bins"), read("exp12_reasons")
    labels = {"frozen ranker": "Ranker score", "dest_hist_net": "28-day history", "inflow_surprise": "Arrivals", "req_surprise_30": "Requests, 30 min",
              "req_surprise_60": "Requests, 60 min", "drop_surprise_30": "Drop-offs, 30 min", "near_req_surprise": "Nearby requests", "head": "Tree head"}
    fig, (a, b, c) = panels([1.15, 0.85, 1.1], 64)
    for shift, (month, color) in zip((-0.22, 0, 0.22), (("16–31 May", GREY), ("june", "#8fbcf0"), ("july", BLUE))):
        m = w[w["fitted_on"] == month].iloc[::-1]
        dots(a, m["weight"], m["low"], m["high"], np.arange(len(m)) + shift, color, ms=3, label=f"Fitted on {month.replace('june', 'June').replace('july', 'July')}")
    a.set(yticks=range(8), yticklabels=[labels[t] for t in list(labels)[::-1]], xlabel="Weight (95 % CI)", title="Weights are stable")
    a.axvline(0, color=SOFT, lw=0.8, ls=(0, (3, 3)))
    a.legend(loc="lower left", bbox_to_anchor=(0.46, 0.32), handletextpad=0.1, fontsize=6)
    for window, color in (("0–30 min", GREY), ("10–40 min", "#8fbcf0"), ("20–50 min", BLUE)):
        d = bins[bins["window"] == window]
        b.plot(d["predicted"], d["actual"], "o", ms=3.5, color=color, label=window)
    top = bins[["predicted", "actual"]].to_numpy().max() * 1.05
    b.plot([0, top], [0, top], color=SOFT, lw=0.8, ls=(0, (3, 3)), zorder=0)
    b.set(xlabel="Predicted arrivals per zone", ylabel="Actual arrivals", title="Predicted and actual arrivals")
    b.legend(loc="lower right", handletextpad=0.1)
    why = why[(why["reason"] != "all changes") & (why["share_of_changes"] > 1)].iloc[::-1]
    y = np.arange(len(why))
    c.barh(y + 0.18, why["method_right"], height=0.32, color=BLUE, label="Method right")
    c.barh(y - 0.18, why["ranker_right"], height=0.32, color=ORANGE, label="Ranker right")
    c.set(yticks=y, yticklabels=[f"{labels[r]}\n({s:.0f} % of changes)" for r, s in zip(why["reason"], why["share_of_changes"])], xlabel="Best zone found (%)", title="When it overrules the ranker")
    c.set_ylim(-0.6, len(why) + 0.25)
    c.legend(loc="upper left", ncols=2, handlelength=1, columnspacing=1)
    save(fig, "explain")


def complexity() -> None:
    size, head = read("exp13_complexity"), read("exp14_head_size")
    fig, (a, b) = panels([1.4, 1], 60)
    place = {"B0 · history": (6, -3), "Flow balance, 0 parameters": (6, -3), "Method without the ranker": (-6, -3), "Method": (6, 2), "Ranker retrained, same inputs": (-4, 6),
             "Ranker (frozen)": (-6, -3), "B4 · XGBoost": (4, 5), "B3 · random forest": (-6, -3)}
    for _, r in size.iterrows():
        ours = r["model"].startswith("Method")
        x = max(r["tree_nodes"], 300)
        a.scatter(x, r["july_hit"], s=26, color=BLUE if ours else GREY, zorder=3)
        dx, dy = place[r["model"]]
        a.annotate(NAMES[r["model"]], (x, r["july_hit"]), (dx, dy), textcoords="offset points", ha="left" if dx > 0 else "right" if dx < 0 else "center", color=BLUE if ours else INK)
    a.set(xscale="log", xlabel="Tree nodes in the fitted model", ylabel="Hit@1 on July (%)", title="Size against accuracy", ylim=(53.4, 60.6))
    a.set_xticks([300, 1e4, 1e5, 1e6], ["none", "10k", "100k", "1M"])
    a.minorticks_off()
    b.axhspan(-0.3, 0.3, color=PALE, alpha=0.6, lw=0)
    x = range(len(head))
    b.errorbar(x, head["diff"], yerr=[head["diff"] - head["low"], head["high"] - head["diff"]], fmt="o-", color=BLUE, ms=4, lw=1.2)
    b.set(xticks=x, xticklabels=head["trees"], xlabel="Trees in the head", ylabel="Hit@1 against 150 trees (pp)", title="Size of the tree head")
    b.text(0.02, 0.235, "± 0.3 pp", fontsize=6.5, color=SOFT, va="center", transform=b.get_yaxis_transform())
    save(fig, "complexity")


def reliability() -> None:
    cal, cover, weeks, zones = read("exp15_calibration"), read("exp15_coverage"), read("exp16_weeks"), read("exp16_zones")
    fig, (a, b, c, d) = panels([1, 1, 1.1, 1], 56)
    for model, color, name in (("Ranker (frozen)", ORANGE, "Ranker"), ("Method", BLUE, "Method")):
        m = cal[cal["model"] == model]
        a.errorbar(m["predicted"], m["observed"], yerr=[m["observed"] - m["low"], m["high"] - m["observed"]], fmt="o", ms=3, lw=1, color=color, label=name)
        m = cover[cover["model"] == model]
        line(b, m["answered"], m, color, name)
    a.plot([22, 100], [22, 100], color=SOFT, lw=0.8, ls=(0, (3, 3)), zorder=0)
    a.set(xlabel="Stated probability (%)", ylabel="Best zone found (%)", title="Calibration")
    a.legend(loc="upper left", handletextpad=0.1)
    b.set(xlabel="States answered, surest first (%)", ylabel="Hit@1 (%)", title="Answering only sure cases")
    b.invert_xaxis()
    c.errorbar(weeks["week"], weeks["diff"], yerr=[weeks["diff"] - weeks["low"], weeks["high"] - weeks["diff"]], fmt="o-", ms=3.5, lw=1.2, color=BLUE)
    c.set(xlabel="Weeks after 31 May", ylabel="Gain over the ranker (pp)", title="Over time", xticks=weeks["week"], ylim=(0, 6))
    z = zones.sort_values("diff").reset_index(drop=True)
    d.errorbar(z.index, z["diff"], yerr=[z["diff"] - z["low"], z["high"] - z["diff"]], fmt="none", ecolor=PALE, lw=1)
    sure = z["p_holm"] < 0.05
    d.scatter(z.index[sure], z["diff"][sure], s=7, color=BLUE, zorder=3, label="significant")
    d.scatter(z.index[~sure], z["diff"][~sure], s=7, color=GREY, zorder=3, label="not significant")
    d.axhline(0, color=SOFT, lw=0.8, ls=(0, (3, 3)))
    d.set(xlabel="66 origin zones, sorted", ylabel="Gain over the ranker (pp)", title="Across zones")
    d.legend(loc="upper left", handletextpad=0.1)
    save(fig, "reliability")


ALL = {f.__name__: f for f in (accuracy, efficiency, robustness, gain, scale, explain, complexity, reliability)}
if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
