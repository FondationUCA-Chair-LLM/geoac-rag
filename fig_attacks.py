# -*- coding: utf-8 -*-
"""Per-encoder figure: reconstruction | forge (2 panels, 4 curves each).

Walks results/<encoder>/ and, for each one containing the curve CSVs, writes
results/<encoder>/fig_attacks.{pdf,png}. Panel (a) is reconstruction, panel (b) is query
forgery; the curves visualize the same data as the evaluation table (Section 5).
"""
import csv
import glob
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
THRESHOLD = 0.80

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


def load_curve(path, ycol):
    data = defaultdict(lambda: ([], []))
    if not os.path.exists(path):
        return data
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get(ycol) in ("", None):
                continue
            xs, ys = data[r["construction"]]
            xs.append(int(r["n"])); ys.append(float(r[ycol]))
    return data


def draw(ax, data, title, legend=False):
    ax.set_xscale("log"); ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for name in ORDER:
        if name in data:
            xs, ys = data[name]; color, marker = STYLE[name]
            ax.plot(xs, ys, color=color, marker=marker, lw=1.7, ms=4.2, mfc="white", mew=1.2,
                    label=LABEL[name], zorder=4)
    ax.axhline(THRESHOLD, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=2)
    ax.text(11, THRESHOLD + 0.015, r"$\tau = 0.80$", color=MUTED, fontsize=7.5, va="bottom", ha="left")
    ax.set_xlabel(r"Aligned pairs $n$"); ax.set_title(title, loc="left", fontsize=9, pad=6)
    if legend:
        ax.legend(frameon=False, loc="lower right", handlelength=1.8, fontsize=7.4, labelspacing=0.3)


def main():
    for rec_csv in sorted(glob.glob(os.path.join(RESULTS, "*", "related_work_frontier_curve.csv"))):
        outdir = os.path.dirname(rec_csv)
        rec = load_curve(rec_csv, "running_max")
        forge = load_curve(os.path.join(outdir, "related_work_forge_curve.csv"), "forge_recovery")
        fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True,
                                       gridspec_kw=dict(wspace=0.10))
        draw(axa, rec, r"(a) Reconstruction $v^{\prime}\!\to\!e$", legend=True)
        draw(axb, forge, r"(b) Query forgery $e\!\to\!v^{\prime}$")
        axa.set_ylabel(r"Top-10 recovery"); axa.set_ylim(0, 1.02)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(outdir, f"fig_attacks.{ext}"), bbox_inches="tight", dpi=200)
        plt.close(fig)
        print("written", os.path.relpath(os.path.join(outdir, "fig_attacks.pdf"), HERE))


if __name__ == "__main__":
    main()
