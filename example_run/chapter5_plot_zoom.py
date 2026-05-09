from __future__ import annotations

from typing import Iterable, Mapping, Tuple

import numpy as np
import matplotlib.pyplot as plt


InsetBounds = Tuple[float, float, float, float]


INSET_BOUNDS = {
    "upper left": (0.055, 0.56, 0.36, 0.36),
    "upper right": (0.59, 0.56, 0.36, 0.36),
}


def add_trajectory_inset(
    ax: plt.Axes,
    series: Iterable[Mapping[str, object]],
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    *,
    loc: str = "upper left",
    label: str = "zoomed detail",
) -> plt.Axes:
    bounds: InsetBounds = INSET_BOUNDS.get(loc, INSET_BOUNDS["upper left"])
    inset = ax.inset_axes(bounds)

    for item in series:
        x = np.asarray(item["x"], dtype=float)
        y = np.asarray(item["y"], dtype=float)
        plot_kwargs = {k: v for k, v in item.items() if k not in {"x", "y", "label"}}
        plot_kwargs.setdefault("linewidth", 1.4)
        inset.plot(x, y, **plot_kwargs)

    inset.set_xlim(*xlim)
    inset.set_ylim(*ylim)
    inset.set_aspect("equal", adjustable="box")
    inset.set_title(label, fontsize=8, pad=2)
    inset.grid(True, color="#D8DDE6", linewidth=0.6, alpha=0.9)
    inset.tick_params(axis="both", which="major", labelsize=7, length=2)
    for spine in inset.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(0.9)

    try:
        ax.indicate_inset_zoom(inset, edgecolor="#333333", linewidth=0.9, alpha=0.9)
    except AttributeError:
        rect = plt.Rectangle(
            (xlim[0], ylim[0]),
            xlim[1] - xlim[0],
            ylim[1] - ylim[0],
            fill=False,
            edgecolor="#333333",
            linewidth=0.9,
        )
        ax.add_patch(rect)
    return inset
