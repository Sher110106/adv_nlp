"""
Publication-quality Pareto plot: Hallucination Rate vs. Latency.

Produces figures/pareto_latency_hall.pdf for ACL paper inclusion.
SelfCheckGPT (99.5%, 19s) excluded from plot to avoid axis compression;
noted in caption. LLM-Judge included as baseline reference.

Usage:
    python scripts/plot_pareto.py
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

os.makedirs("figures", exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size': 9,
    'axes.labelsize': 10,
    'legend.fontsize': 7.5,
    'figure.figsize': (3.3, 2.6),
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
})

# Data from Table 1 (HotpotQA 1K)
METHODS = [
    {"label": "Sentence NLI",     "hall": 24.8, "lat": 3596,  "marker": "o", "color": "#2196F3", "size": 40},
    {"label": "Atomic NLI*",      "hall": 12.4, "lat": 4509,  "marker": "s", "color": "#F44336", "size": 35},
    {"label": "AdaptRAG",         "hall": 19.4, "lat": 4662,  "marker": "*", "color": "#4CAF50", "size": 120},
    {"label": "Adapt+SR+Rev",     "hall": 18.2, "lat": 6092,  "marker": "D", "color": "#FF9800", "size": 30},
    {"label": "SR+Atom+Rev",      "hall": 11.3, "lat": 7753,  "marker": "D", "color": "#9C27B0", "size": 30},
    {"label": "LLM-Judge",        "hall": 36.9, "lat": 2200,  "marker": "x", "color": "#999999", "size": 35},
]


def compute_pareto_frontier(methods):
    """Return methods on the Pareto frontier (minimizing both hall and lat)."""
    pareto = []
    for m in methods:
        dominated = False
        for o in methods:
            if o is m:
                continue
            if o["lat"] <= m["lat"] and o["hall"] <= m["hall"] \
               and (o["lat"] < m["lat"] or o["hall"] < m["hall"]):
                dominated = True
                break
        if not dominated:
            pareto.append(m)
    return sorted(pareto, key=lambda x: x["lat"])


def main():
    fig, ax = plt.subplots()

    # Pareto frontier line (only our methods, not baselines)
    our_methods = [m for m in METHODS if m["color"] != "#999999"]
    pf = compute_pareto_frontier(our_methods)
    if len(pf) >= 2:
        pf_lats = [p["lat"] for p in pf]
        pf_halls = [p["hall"] for p in pf]
        ax.plot(pf_lats, pf_halls, color="#555555", linewidth=0.8,
                linestyle="--", alpha=0.5, zorder=1)

    # Plot points
    for m in METHODS:
        is_ours = m["label"] == "AdaptRAG"
        zorder = 5 if is_ours else 3
        edgecolor = "black" if is_ours else "white"
        lw = 0.8 if is_ours else 0.4

        ax.scatter(m["lat"], m["hall"], color=m["color"], marker=m["marker"],
                   s=m["size"], zorder=zorder, edgecolors=edgecolor, linewidths=lw)

    # Labels with manual offsets to avoid overlap
    offsets = {
        "Sentence NLI":  (-100, 2.5, "right"),
        "Atomic NLI*":   (-100, -2.5, "right"),
        "AdaptRAG":      (150, 1.5, "left"),
        "Adapt+SR+Rev":  (150, 0.5, "left"),
        "SR+Atom+Rev":   (150, -1.5, "left"),
        "LLM-Judge":     (100, 1.5, "left"),
    }

    for m in METHODS:
        dx, dy, ha = offsets.get(m["label"], (100, 0, "left"))
        fontweight = "bold" if m["label"] == "AdaptRAG" else "normal"
        ax.annotate(m["label"], xy=(m["lat"], m["hall"]),
                    xytext=(m["lat"] + dx, m["hall"] + dy),
                    fontsize=6.5, ha=ha, va="center", color=m["color"],
                    fontweight=fontweight,
                    arrowprops=dict(arrowstyle="-", color="#cccccc", lw=0.3)
                    if abs(dx) > 120 else None)

    ax.set_xlabel("Average Latency (ms)")
    ax.set_ylabel("Hallucination Rate (%)")
    ax.set_xlim(1500, 8500)
    ax.set_ylim(5, 42)
    ax.grid(True, linestyle=":", alpha=0.3, linewidth=0.4)

    # Note about SelfCheckGPT in lower-right
    ax.text(0.97, 0.03, "SelfCheckGPT: 99.5%, 19s\n(off scale)",
            transform=ax.transAxes, fontsize=5.5, ha="right", va="bottom",
            color="#999999", fontstyle="italic")

    plt.tight_layout(pad=0.3)
    plt.savefig("figures/pareto_latency_hall.pdf")
    plt.savefig("figures/pareto_latency_hall.png", dpi=200)
    print("Saved figures/pareto_latency_hall.pdf")
    plt.close()


if __name__ == "__main__":
    main()
