"""Shared plotting style and helpers for report figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from shapely.geometry.base import BaseGeometry

# Categorical slots, in fixed order.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK_2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
HIGHLIGHT = "#f0efec"  # neutral band for shaded time windows

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_seq", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#184f95", "#6da7ec", "#f0efec", "#ef8f8e", "#b8302f"])


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlepad": 14,
            "axes.titlelocation": "left",
            "axes.labelcolor": INK_2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.prop_cycle": mpl.cycler(color=SERIES),
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "lines.linewidth": 2,
            "legend.frameon": False,
        }
    )


def save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    return path


def _patch(geom: BaseGeometry) -> PathPatch:
    """Polygon or MultiPolygon (with holes) -> one matplotlib patch."""
    verts, codes = [], []
    for poly in getattr(geom, "geoms", [geom]):
        for ring in [poly.exterior, *poly.interiors]:
            xy = list(ring.coords)
            verts += xy
            codes += [MplPath.MOVETO] + [MplPath.LINETO] * (len(xy) - 2) + [MplPath.CLOSEPOLY]
    return PathPatch(MplPath(verts, codes))


def choropleth(
    ax: plt.Axes,
    shapes: dict[int, BaseGeometry],
    values: dict[int, float],
    cmap=SEQUENTIAL,
    norm: Normalize | None = None,
    missing_color: str = HIGHLIGHT,
) -> mpl.cm.ScalarMappable:
    """Fill zone polygons by value; zones without a value are drawn in a neutral color."""
    ids = list(shapes)
    vals = [values.get(z) for z in ids]
    known = [v for v in vals if v is not None]
    norm = norm or Normalize(min(known), max(known))
    colors = [cmap(norm(v)) if v is not None else missing_color for v in vals]
    ax.add_collection(
        PatchCollection([_patch(shapes[z]) for z in ids], facecolors=colors, edgecolors=SURFACE, linewidths=0.4)
    )
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_axis_off()
    return mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
