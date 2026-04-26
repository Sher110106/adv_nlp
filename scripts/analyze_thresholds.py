"""
Compute precision-recall curves at different detection thresholds.
Works offline on existing RAGTruth results CSV (no re-running needed).

Usage:
    python scripts/analyze_thresholds.py
    python scripts/analyze_thresholds.py --results results/ragtruth_results.csv
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd

os.makedirs("results", exist_ok=True)


def compute_pr_at_threshold(df: pd.DataFrame, threshold: float) -> dict:
    pred = df["hallucination_rate"] > threshold
    gold = df["gold_hallucinated"].astype(bool)

    tp = (pred & gold).sum()
    fp = (pred & ~gold).sum()
    fn = (~pred & gold).sum()
    tn = (~pred & ~gold).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "threshold": threshold,
        "precision": float(precision),
        "recall":    float(recall),
        "f1":        float(f1),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "pred_positive_rate": float(pred.mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/ragtruth_results.csv")
    parser.add_argument("--thresholds", default="0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    args = parser.parse_args()

    if not os.path.exists(args.results):
        print(f"ERROR: {args.results} not found. Run evaluate_ragtruth.py first.")
        sys.exit(1)

    df = pd.read_csv(args.results)
    if "gold_hallucinated" not in df.columns:
        print("ERROR: no gold_hallucinated column — need RAGTruth results")
        sys.exit(1)

    configs = df["config"].unique().tolist()
    thresholds = [float(t) for t in args.thresholds.split(",")]

    all_rows = []
    print(f"{'Config':<22} {'Thresh':>7}  {'Prec':>6}  {'Rec':>6}  {'F1':>6}  {'FlagRate':>9}")
    print("-" * 65)

    best_f1_per_config = {}

    for cfg in configs:
        sub = df[df["config"] == cfg].copy()
        best_f1 = 0.0
        best_thresh = 0.0

        for t in thresholds:
            m = compute_pr_at_threshold(sub, t)
            m["config"] = cfg
            all_rows.append(m)

            marker = " ← best F1" if False else ""
            print(f"{cfg:<22} {t:>7.2f}  {m['precision']:>6.3f}  {m['recall']:>6.3f}  "
                  f"{m['f1']:>6.3f}  {m['pred_positive_rate']:>8.1%}")

            if m["f1"] > best_f1:
                best_f1 = m["f1"]
                best_thresh = t

        best_f1_per_config[cfg] = {"threshold": best_thresh, "f1": best_f1}
        print(f"  → Best F1={best_f1:.3f} at threshold={best_thresh:.2f}\n")

    # Summary: best threshold per config
    print("\n" + "=" * 65)
    print("Best threshold per config (maximizing F1):")
    for cfg, vals in best_f1_per_config.items():
        print(f"  {cfg:<25}  threshold={vals['threshold']:.2f}  F1={vals['f1']:.3f}")

    # Also print LettuceDetect for comparison
    print(f"\n  {'LettuceDetect (fixed)':<25}  threshold=n/a      F1=0.674  (latency=146ms)")

    # Save all rows
    out = pd.DataFrame(all_rows)
    out.to_csv("results/ragtruth_threshold_analysis.csv", index=False)
    print("\nSaved to results/ragtruth_threshold_analysis.csv")

    # Find best config+threshold combination
    best_row = out.loc[out["f1"].idxmax()]
    print(f"\nOverall best: {best_row['config']} @ thresh={best_row['threshold']:.2f}  "
          f"F1={best_row['f1']:.3f}  Prec={best_row['precision']:.3f}  Rec={best_row['recall']:.3f}")


if __name__ == "__main__":
    main()
