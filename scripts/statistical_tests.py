"""
Statistical significance tests for the adaptive verification paper.

Tests:
  1. Bootstrap 95% CI on hallucination rate, EM_short, F1_short for each config
  2. McNemar's test: adaptive router vs sentence-only / atomic-only (per-question EM)
  3. Bootstrap pairwise test: hallucination rate differences
  4. Cohen's h: effect size for hallucination rate differences (proportion comparison)
  5. Holm-Bonferroni correction across all pairwise tests
  6. Per-question-type breakdown: comparison vs bridge hallucination rates

Usage:
    python scripts/statistical_tests.py
    python scripts/statistical_tests.py --n-bootstrap 2000
    python scripts/statistical_tests.py --results-csv results/adaptive_results.csv
"""

import os
import sys
import argparse

import numpy as np
import pandas as pd
from scipy.stats import chi2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

os.makedirs("results", exist_ok=True)


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------

def bootstrap_ci(values: np.ndarray, n_bootstrap: int = 1000, ci: float = 0.95) -> tuple:
    """Return (mean, lower_ci, upper_ci) via percentile bootstrap."""
    means = [np.mean(np.random.choice(values, size=len(values), replace=True))
             for _ in range(n_bootstrap)]
    alpha = 1 - ci
    lower = np.percentile(means, 100 * alpha / 2)
    upper = np.percentile(means, 100 * (1 - alpha / 2))
    return float(np.mean(values)), float(lower), float(upper)


# ---------------------------------------------------------------------------
# McNemar's test
# ---------------------------------------------------------------------------

def mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """
    McNemar's test: does system A differ significantly from system B?

    correct_a[i] = 1 if system A got question i correct, else 0.
    correct_b[i] = 1 if system B got question i correct, else 0.

    Uses continuity-corrected McNemar chi-squared test.
    Returns {'b': int, 'c': int, 'chi2': float, 'p': float, 'significant': bool}
    """
    b = int(np.sum((correct_a == 1) & (correct_b == 0)))  # A correct, B wrong
    c = int(np.sum((correct_a == 0) & (correct_b == 1)))  # A wrong, B correct

    if (b + c) == 0:
        return {"b": b, "c": c, "chi2": 0.0, "p": 1.0, "significant": False}

    # Continuity-corrected McNemar
    chi2_stat = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = 1 - chi2.cdf(chi2_stat, df=1)

    return {
        "b": b,
        "c": c,
        "chi2": float(chi2_stat),
        "p": float(p_value),
        "significant": p_value < 0.05,
    }


# ---------------------------------------------------------------------------
# Bootstrap pairwise test
# ---------------------------------------------------------------------------

def bootstrap_pairwise_test(values_a: np.ndarray, values_b: np.ndarray,
                             n_bootstrap: int = 1000) -> dict:
    """
    Test H0: mean(A) == mean(B) via bootstrap permutation test.
    Returns p-value (two-sided) and observed difference.
    """
    observed_diff = float(np.mean(values_a) - np.mean(values_b))
    combined = np.concatenate([values_a, values_b])
    n_a = len(values_a)

    null_diffs = []
    for _ in range(n_bootstrap):
        perm = np.random.permutation(combined)
        null_diff = np.mean(perm[:n_a]) - np.mean(perm[n_a:])
        null_diffs.append(null_diff)

    p_value = float(np.mean(np.abs(null_diffs) >= abs(observed_diff)))
    return {"diff": observed_diff, "p": p_value, "significant": p_value < 0.05}


# ---------------------------------------------------------------------------
# Cohen's h (effect size for two proportions)
# ---------------------------------------------------------------------------

def cohens_h(p1: float, p2: float) -> float:
    """
    Cohen's h = 2 * arcsin(sqrt(p1)) - 2 * arcsin(sqrt(p2))
    Interpretation: |h| < 0.2 small, 0.2–0.5 medium, > 0.5 large.
    """
    return float(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2)))


# ---------------------------------------------------------------------------
# Holm-Bonferroni correction
# ---------------------------------------------------------------------------

def holm_bonferroni(p_values: list) -> list:
    """
    Holm-Bonferroni step-down correction.
    Returns adjusted p-values in the same order as input.
    """
    n = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [None] * n
    prev_adj = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = max(prev_adj, p * (n - rank))
        adj = min(adj, 1.0)
        adjusted[orig_idx] = adj
        prev_adj = adj
    return adjusted


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--results-csv", default="results/adaptive_results_short.csv",
                        help="Per-question results from evaluate_adaptive.py")
    args = parser.parse_args()

    results_path = args.results_csv
    if not os.path.exists(results_path):
        # Try the non-short version
        results_path = "results/adaptive_results.csv"

    if not os.path.exists(results_path):
        print(f"ERROR: {args.results_csv} not found. Run evaluate_adaptive.py first.")
        sys.exit(1)

    df = pd.read_csv(results_path)
    configs = df["config"].unique().tolist()
    print(f"Loaded {len(df)} rows from {results_path}")
    print(f"Configs: {configs}\n")

    em_col = "EM_short" if "EM_short" in df.columns else "EM"
    f1_col = "F1_short" if "F1_short" in df.columns else "F1"

    # -----------------------------------------------------------------------
    # 1. Bootstrap CIs per config
    # -----------------------------------------------------------------------
    print("=" * 70)
    print("Bootstrap 95% CI (n_bootstrap={})".format(args.n_bootstrap))
    print("=" * 70)
    print(f"{'Config':<32}  {'Hall%':>16}  {'EM_short':>16}  {'F1_short':>16}")
    print("-" * 70)

    ci_rows = []
    for cfg in configs:
        sub = df[df["config"] == cfg]
        hall_mean, hall_lo, hall_hi = bootstrap_ci(sub["hallucination_rate"].values, args.n_bootstrap)
        em_mean, em_lo, em_hi       = bootstrap_ci(sub[em_col].values, args.n_bootstrap)
        f1_mean, f1_lo, f1_hi       = bootstrap_ci(sub[f1_col].values, args.n_bootstrap)

        print(f"{cfg:<32}  {hall_mean:.3f} [{hall_lo:.3f},{hall_hi:.3f}]  "
              f"{em_mean:.3f} [{em_lo:.3f},{em_hi:.3f}]  "
              f"{f1_mean:.3f} [{f1_lo:.3f},{f1_hi:.3f}]")

        ci_rows.append({
            "config": cfg,
            "hall_mean": hall_mean, "hall_lo": hall_lo, "hall_hi": hall_hi,
            "em_mean": em_mean, "em_lo": em_lo, "em_hi": em_hi,
            "f1_mean": f1_mean, "f1_lo": f1_lo, "f1_hi": f1_hi,
        })

    pd.DataFrame(ci_rows).to_csv("results/bootstrap_ci.csv", index=False)
    print("\nSaved to results/bootstrap_ci.csv\n")

    # -----------------------------------------------------------------------
    # 2. McNemar's test: Adaptive vs. Sentence / Atomic
    # -----------------------------------------------------------------------
    if "Adaptive Router" not in configs:
        print("No 'Adaptive Router' config found — skipping McNemar tests.")
        return

    pivot = df.pivot_table(index="question", columns="config", values=em_col, aggfunc="first")

    print("=" * 70)
    print("McNemar's Test (H0: no difference in per-question correctness)")
    print("Using EM_short as binary correct/incorrect proxy")
    print("=" * 70)

    baseline_configs = [c for c in configs if c != "Adaptive Router"]
    mcnemar_rows = []
    for ref_cfg in baseline_configs:
        if ref_cfg not in pivot.columns or "Adaptive Router" not in pivot.columns:
            continue
        valid = pivot[["Adaptive Router", ref_cfg]].dropna()
        a_correct = (valid["Adaptive Router"] > 0.5).astype(int).values
        b_correct = (valid[ref_cfg] > 0.5).astype(int).values
        result = mcnemar_test(a_correct, b_correct)

        sig_str = "* p<0.05" if result["significant"] else "ns"
        print(f"  Adaptive vs {ref_cfg:<28}  "
              f"b={result['b']:3d}  c={result['c']:3d}  "
              f"chi2={result['chi2']:.2f}  p={result['p']:.4f}  {sig_str}")
        mcnemar_rows.append({"comparison": f"Adaptive vs {ref_cfg}", **result})

    pd.DataFrame(mcnemar_rows).to_csv("results/mcnemar_tests.csv", index=False)
    print("\nSaved to results/mcnemar_tests.csv\n")

    # -----------------------------------------------------------------------
    # 3. Bootstrap pairwise test on hallucination rate
    # -----------------------------------------------------------------------
    print("=" * 70)
    print("Bootstrap Pairwise Test: hallucination rate (n={})".format(args.n_bootstrap))
    print("H0: mean(Adaptive) hallucination rate == mean(other)")
    print("=" * 70)

    adaptive_hall = df[df["config"] == "Adaptive Router"]["hallucination_rate"].values
    pairwise_rows = []
    for ref_cfg in baseline_configs:
        ref_hall = df[df["config"] == ref_cfg]["hallucination_rate"].values
        result = bootstrap_pairwise_test(adaptive_hall, ref_hall, args.n_bootstrap)
        sig_str = "* p<0.05" if result["significant"] else "ns"
        print(f"  Adaptive vs {ref_cfg:<28}  "
              f"diff={result['diff']:+.4f}  p={result['p']:.4f}  {sig_str}")
        pairwise_rows.append({"comparison": f"Adaptive vs {ref_cfg}", **result})

    pd.DataFrame(pairwise_rows).to_csv("results/pairwise_tests.csv", index=False)
    print("\nSaved to results/pairwise_tests.csv")

    # -----------------------------------------------------------------------
    # 4. Cohen's h effect sizes + Holm-Bonferroni correction
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Cohen's h (effect size) + Holm-Bonferroni correction")
    print("=" * 70)

    adaptive_hall_rate = float(np.mean(adaptive_hall))
    raw_p_values = [r["p"] for r in pairwise_rows]
    adjusted_p   = holm_bonferroni(raw_p_values)

    effect_rows = []
    for i, (ref_cfg, row) in enumerate(zip(baseline_configs, pairwise_rows)):
        ref_hall = df[df["config"] == ref_cfg]["hallucination_rate"].values
        ref_rate = float(np.mean(ref_hall))
        h = cohens_h(adaptive_hall_rate, ref_rate)
        adj_p = adjusted_p[i]
        mag = "large" if abs(h) >= 0.5 else ("medium" if abs(h) >= 0.2 else "small")
        sig_raw  = "* p<0.05" if row["p"] < 0.05 else "ns"
        sig_adj  = "* p<0.05" if adj_p < 0.05 else "ns"
        print(f"  Adaptive vs {ref_cfg:<28}  "
              f"h={h:+.3f} ({mag})  "
              f"p_raw={row['p']:.4f} {sig_raw}  "
              f"p_adj={adj_p:.4f} {sig_adj}")
        effect_rows.append({
            "comparison": f"Adaptive vs {ref_cfg}",
            "adaptive_hall": adaptive_hall_rate,
            "ref_hall": ref_rate,
            "cohens_h": h,
            "magnitude": mag,
            "p_raw": row["p"],
            "p_adj_holm": adj_p,
            "sig_raw": row["p"] < 0.05,
            "sig_adj": adj_p < 0.05,
        })

    pd.DataFrame(effect_rows).to_csv("results/effect_sizes.csv", index=False)
    print("\nSaved to results/effect_sizes.csv")

    # -----------------------------------------------------------------------
    # 5. Per-question-type breakdown (if question_type column present)
    # -----------------------------------------------------------------------
    if "question_type" in df.columns:
        print("\n" + "=" * 70)
        print("Hallucination Rate by Question Type")
        print("=" * 70)

        type_rows = []
        q_types = sorted(df["question_type"].dropna().unique())
        configs_for_type = ["Sentence NLI Only", "Atomic NLI Only", "Adaptive Router"]
        configs_for_type = [c for c in configs_for_type if c in configs]

        header = f"{'Type':<20}" + "".join(f"  {c[:18]:>18}" for c in configs_for_type)
        print(header)
        print("-" * len(header))

        for q_type in q_types:
            row = {"question_type": q_type}
            line = f"  {q_type:<18}"
            for cfg in configs_for_type:
                subset = df[(df["config"] == cfg) & (df["question_type"] == q_type)]
                if len(subset) == 0:
                    line += f"  {'N/A':>18}"
                    row[cfg] = None
                    continue
                mean_h, lo, hi = bootstrap_ci(subset["hallucination_rate"].values, args.n_bootstrap)
                line += f"  {mean_h:.3f}[{lo:.3f},{hi:.3f}]"
                row[cfg + "_hall"] = mean_h
                row[cfg + "_lo"]   = lo
                row[cfg + "_hi"]   = hi

                # Cohen's h vs Adaptive if this config is a comparator
                if cfg != "Adaptive Router" and "Adaptive Router" in configs:
                    adap_sub = df[(df["config"] == "Adaptive Router") &
                                  (df["question_type"] == q_type)]
                    if len(adap_sub) > 0:
                        adap_mean = adap_sub["hallucination_rate"].mean()
                        h = cohens_h(adap_mean, mean_h)
                        row[f"cohens_h_vs_{cfg}"] = h

            print(line)
            type_rows.append(row)

        pd.DataFrame(type_rows).to_csv("results/hallucination_by_type.csv", index=False)
        print("\nSaved to results/hallucination_by_type.csv")
    else:
        print("\n(No question_type column found — run evaluate_2wiki.py or add type labels "
              "to add per-type breakdown)")

    print("\nAll statistical tests complete.")


if __name__ == "__main__":
    main()
