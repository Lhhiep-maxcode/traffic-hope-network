#!/usr/bin/env python3
"""Plot data-efficiency F1 from detector config JSON."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np


matplotlib.use("Agg")

PALETTE = [
    "#123E8A",
    "#EF6A5B",
    "#F59E0B",
    "#7B72D8",
    "#15803D",
    "#0F766E",
    "#7C8596",
]


def parse_config_key(key: str) -> tuple[str, int]:
    """Parse keys following {model}-{domain}-{num_samples}."""
    name, size = key.rsplit("-", 1)
    return name, int(size)


def load_series(path: Path) -> dict[str, dict[int, dict[str, float]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    series: dict[str, dict[int, dict[str, float]]] = {}
    bad_keys = []

    for key, row in data.items():
        try:
            name, size = parse_config_key(key)
            precision = row["test_precision"]
            recall = row["test_recall"]
        except (KeyError, TypeError, ValueError):
            bad_keys.append(key)
            continue

        if precision is None or recall is None:
            continue
        precision = float(precision)
        recall = float(recall)
        f1 = row.get("test_f1")
        f1 = float(f1) if f1 is not None else 2 * precision * recall / max(precision + recall, 1e-12)
        series.setdefault(name, {})[size] = {
            "f1": f1 * 100.0,
        }

    if bad_keys:
        preview = ", ".join(bad_keys[:5])
        raise ValueError(
            "Could not parse these config keys as {name}-{num_samples}: "
            f"{preview}"
        )
    if not series:
        raise ValueError(f"No plottable F1 values found in {path}.")
    return series


def nice_axis(values: list[float]) -> tuple[float, float, list[float]]:
    lo, hi = min(values), max(values)
    pad = max((hi - lo) * 0.12, 2.0)
    y_min = max(0.0, math.floor((lo - pad) / 5.0) * 5.0)
    y_max = min(100.0, math.ceil((hi + pad) / 5.0) * 5.0)
    if y_max - y_min < 10.0:
        y_min = max(0.0, y_min - 5.0)
        y_max = min(100.0, y_max + 5.0)

    span = y_max - y_min
    step = 20.0 if span > 70 else 10.0 if span > 30 else 5.0
    start = math.ceil(y_min / step) * step
    ticks = []
    value = start
    while value <= y_max + 1e-9:
        ticks.append(value)
        value += step
    if not ticks or ticks[0] > y_min:
        ticks = [y_min] + ticks
    if ticks[-1] < y_max:
        ticks.append(y_max)
    return y_min, y_max, ticks


def add_background(ax, x_min: float, x_max: float, y_min: float, y_max: float) -> None:
    left = np.array([1.00, 0.957, 0.945])
    right = np.array([0.945, 0.969, 1.00])
    gradient = np.linspace(left, right, 256)[None, :, :]
    ax.imshow(
        gradient,
        extent=[x_min, x_max, y_min, y_max],
        aspect="auto",
        interpolation="bicubic",
        zorder=0,
    )


def draw_f1_figure(
    output_path: Path,
    series: dict[str, dict[int, dict[str, float]]],
) -> None:
    names = sorted(series)
    sizes = sorted({size for points in series.values() for size in points})
    values = [points[size]["f1"] for points in series.values() for size in points]
    y_min, y_max, y_ticks = nice_axis(values)
    x_lookup = {size: i for i, size in enumerate(sizes)}
    colors = {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(names)}

    fig, ax = plt.subplots(figsize=(8.4, 6.6))
    x_min, x_max = -0.35, len(sizes) - 0.65
    add_background(ax, x_min, x_max, y_min, y_max)

    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#CBD3E1", linestyle=(0, (5, 5)), linewidth=1.0)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("#101827")
        ax.spines[spine].set_linewidth(2.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for name in names:
        points = sorted(series[name].items())
        xs = [x_lookup[size] for size, _ in points]
        ys = [row["f1"] for _, row in points]
        color = colors[name]
        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=3.0,
            marker="o",
            markersize=7.5,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=1.7,
            alpha=0.92,
            label=name,
            zorder=3,
        )

    # Equal categorical spacing: every data-size value gets one slot, even if
    # the true numeric gaps differ.
    ax.set_xlim(x_min, x_max)
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([str(size) for size in sizes], fontsize=11)
    ax.set_ylim(y_min, y_max)
    ax.set_yticks(y_ticks)
    ax.tick_params(axis="y", labelsize=12, colors="#172033")
    ax.tick_params(axis="x", labelsize=11, colors="#172033")

    ax.set_xlabel("Calibration data size", fontsize=21, fontweight="bold", color="#111827", labelpad=15)
    ax.set_ylabel("Test F1 (%)", fontsize=21, fontweight="bold", color="#111827", labelpad=15)

    legend = ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=2,
        frameon=False,
        fontsize=13,
        handlelength=2.2,
        columnspacing=1.4,
    )
    for line in legend.get_lines():
        line.set_linewidth(3.0)

    fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.88))
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    base = Path(__file__).parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-path",
        type=Path,
        default=base / "output" / "detector_config_data_ablation.json",
    )
    parser.add_argument("--output-dir", type=Path, default=base / "output")
    parser.add_argument("--prefix", default="data_efficiency")
    args = parser.parse_args()

    series = load_series(args.input_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{args.prefix}_f1.pdf"

    draw_f1_figure(output_path, series)
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
