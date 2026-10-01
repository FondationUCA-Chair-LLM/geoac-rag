# -*- coding: utf-8 -*-
"""Aggregated figure: reconstruction cost n* as a function of the encoder dimension d.

Central plot of the multi-encoder finding: reconstruction n* stays flat and well below the
n = d reference line as d triples, so the cost is set by the embeddings' low effective rank,
not by the encoder dimension. Reads results/summary_nstar_vs_d.csv and plots reconstruction
n*@0.80 per construction, with the n = d reference as a dashed line.
Output: results/fig_nstar_vs_d.{pdf,png}.
"""
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SUMMARY = os.path.join(HERE, "results", "summary_nstar_vs_d.csv")

INK, MUTED, GRID = "#1e1e1e", "#5c5b57", "#e8e7e1"
STYLE = {"Trans-RAG": ("#2E5C8A", "o"), "Thuillier": ("#C8552E", "s"),
         "DCPE (SDK)": ("#8C7A4B", "^"), "Fusion TR(+)Th": ("#2F7D6E", "D")}
LABEL = {"Trans-RAG": "Trans-RAG", "Thuillier": "Thuillier",
         "DCPE (SDK)": "DCPE", "Fusion TR(+)Th": r"Fusion (TR $\oplus$ Th)"}
ORDER = ["Trans-RAG", "Thuillier", "DCPE (SDK)", "Fusion TR(+)Th"]

plt.rcParams.update({
    "font.family": "serif", "pdf.fonttype": 42, "mathtext.fontset": "cm",
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": "#b5b4ab",
    "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.labelcolor": INK, "text.color": INK,
})


def main():
    if not os.path.exists(SUMMARY):
        print("No summary_nstar_vs_d.csv: run run.py first."); return
    pts = defaultdict(list)   # construction -> [(d, nstar), ...]
    dims = set()
    with open(SUMMARY, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ns = r.get("recon_nstar_0.80", "")
            if ns in ("", None):
                continue
            d = int(r["d"]); pts[r["construction"]].append((d, int(ns))); dims.add(d)
    if not dims:
        print("No usable n* (threshold 0.80 never crossed?)."); return

    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    dd = sorted(dims)
    ax.plot(dd, dd, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1, label=r"$n = d$ (reference)")
    for name in ORDER:
        if name not in pts:
            continue
        xs = sorted(pts[name]); color, marker = STYLE[name]
        ax.plot([x for x, _ in xs], [y for _, y in xs], color=color, marker=marker, lw=1.7,
                ms=5, mfc="white", mew=1.3, label=LABEL[name], zorder=4)

    ax.set_xlabel(r"Encoder dimension $d$")
    ax.set_ylabel(r"Reconstruction cost $n^\star_{0.80}$ (aligned pairs)")
    ax.set_xticks(dd); ax.set_xticklabels([str(x) for x in dd])
    ax.legend(frameon=False, loc="upper left", handlelength=1.8, fontsize=7.6, labelspacing=0.35)

    for ext in ("pdf", "png"):
        out = os.path.join(HERE, "results", f"fig_nstar_vs_d.{ext}")
        fig.savefig(out, bbox_inches="tight", dpi=200)
        print("written", os.path.relpath(out, HERE))


if __name__ == "__main__":
    main()
