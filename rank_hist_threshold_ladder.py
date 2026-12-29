"""Rank-histogram tails against the rain threshold (AMS 2027 example figure).

One panel. For each ensemble the share of cells where the observation is below
every member (solid) and above every member (dashed), divided by what a flat
histogram gives, against the threshold that defines "rain". 1 means flat; above 1
the tail is too heavy. Reads example-data/rank_ladder_3km.csv, made by
trim_data_ams_2027.py in the HAFS-WoFS project.

    python rank_hist_threshold_ladder.py [--data DIR] [--fig DIR] [--res 3km]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent          # holds the three folders
ENSEMBLES = {"wofs": ("WoFS (18)", "#222222", "o"),
             "hafs": ("HAFS A+B", "#009E73", "s"),
             "hfsa": ("HFSA", "#0072B2", "^"),
             "hfsb": ("HFSB", "#E69F00", "D")}        # Okabe-Ito


def tails(df):
    """One row per ensemble and threshold: below-all and above-all shares over
    the flat share, summed over every storm and member count."""
    rows = []
    for (source, t), g in df.groupby(["source", "rain_mm"]):
        total = g["count"].sum()
        first = g[g["rank"] == 0]["count"].sum()
        last = g[g["rank"] == g["n_members"]]["count"].sum()
        by_n = g.groupby("n_members")["count"].sum()
        flat = float((by_n / (by_n.index + 1)).sum())     # cells per rank if flat
        rows.append({"source": source, "rain_mm": t, "n_cells": int(total),
                     "below": first / flat, "above": last / flat})
    return pd.DataFrame(rows)


def plot(df, out_path):
    t = tails(df)
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for key, (label, color, marker) in ENSEMBLES.items():
        d = t[t["source"] == key].sort_values("rain_mm")
        for col, ls in (("below", "-"), ("above", "--")):
            ax.plot(d["rain_mm"], d[col], ls=ls, color=color, marker=marker,
                    ms=5, lw=1.6)
    ax.axhline(1.0, color="#555555", lw=1, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = sorted(df["rain_mm"].unique())
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.set_yticks([0.5, 1, 2, 3, 5], ["0.5", "1", "2", "3", "5"])
    ax.minorticks_off()
    ax.set_xlabel("Rain threshold (mm per 3 h)")
    ax.set_ylabel("Share of cells / share if flat")
    ax.set_title("Rank-histogram end bins against the rain threshold",
                 fontsize=11, loc="left")
    handles = [Line2D([], [], color=c, marker=m, label=lab)
               for lab, c, m in ENSEMBLES.values()]
    handles += [Line2D([], [], color="#555555", ls="-", label="obs below all members"),
                Line2D([], [], color="#555555", ls="--", label="obs above all members")]
    ax.legend(handles=handles, frameon=False, fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default=ROOT / "example-data")
    ap.add_argument("--fig", default=ROOT / "example-figures")
    ap.add_argument("--res", default="3km")
    a = ap.parse_args()
    df = pd.read_csv(Path(a.data) / f"rank_ladder_{a.res}.csv")
    print(plot(df, Path(a.fig) / f"rank_hist_threshold_ladder_{a.res}.png"))


if __name__ == "__main__":
    main()
