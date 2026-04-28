"""
Publication-quality router analysis figure: Hallucination rate by question type.

Grouped bar chart showing Sentence NLI vs AdaptRAG across 2WikiMultiHopQA
question types. Data from Table 2.

Produces figures/router_analysis.pdf for ACL paper inclusion.

Usage:
    python scripts/plot_router_analysis.py
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("figures", exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size': 9,
    'axes.labelsize': 10,
    'legend.fontsize': 8,
    'figure.figsize': (3.3, 2.4),
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.linewidth': 0.6,
})

# Data from Table 2 (2WikiMultiHopQA 1K)
TYPES = ["Comparison\n(n=216)", "Bridge-comp\n(n=228)", "Compositional\n(n=428)", "Inference\n(n=128)"]
SENT_HALL = [54.9, 46.2, 41.7, 29.3]
ADAPT_HALL = [33.9, 36.0, 41.9, 29.4]
GAPS = [21.0, 10.2, -0.2, -0.1]


def main():
    fig, ax = plt.subplots()

    x = np.arange(len(TYPES))
    width = 0.33

    bars1 = ax.bar(x - width/2, SENT_HALL, width, label="Sentence NLI",
                   color="#2196F3", alpha=0.85, edgecolor="white", linewidth=0.3)
    bars2 = ax.bar(x + width/2, ADAPT_HALL, width, label="AdaptRAG",
                   color="#4CAF50", alpha=0.85, edgecolor="white", linewidth=0.3)

    # Annotate significant gaps
    for i, gap in enumerate(GAPS):
        if abs(gap) > 1:
            mid_y = (SENT_HALL[i] + ADAPT_HALL[i]) / 2
            color = "#d32f2f" if gap > 5 else "#666666"
            fontweight = "bold" if gap > 10 else "normal"
            ax.annotate(f"\u2212{abs(gap):.0f}pp", xy=(x[i], mid_y),
                        fontsize=6.5, ha="center", va="center",
                        color=color, fontweight=fontweight,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                  ec="none", alpha=0.8))

    ax.set_ylabel("Hallucination Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(TYPES, fontsize=7)
    ax.set_ylim(0, 62)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(axis="y", linestyle=":", alpha=0.3, linewidth=0.4)
    ax.set_axisbelow(True)

    plt.tight_layout(pad=0.3)
    plt.savefig("figures/router_analysis.pdf")
    plt.savefig("figures/router_analysis.png", dpi=200)
    print("Saved figures/router_analysis.pdf")
    plt.close()


if __name__ == "__main__":
    main()
