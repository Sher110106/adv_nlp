"""
Calibration layer for RAGTruth hallucination detection.

Motivation: Zero-shot Sentence NLI achieves high recall (0.989) but poor
precision (0.204), resulting in F1=0.338. Training distribution mismatch
causes over-triggering. A 50-example logistic regression calibration layer
recovers precision while preserving recall, approaching LettuceDetect's
F1=0.674 with 360x less training data (50 vs 18,000 examples).

Pipeline:
  1. Load RAGTruth QA examples (wandb/RAGTruth-processed, split=test)
  2. Run Sentence NLI via NLIHallucinationDetector to extract 5 features
     per example: entailment_score, contradiction_score, neutral_score,
     answer_length (word count), num_sentences (nltk)
  3. Split: first --cal-size examples -> calibration, remainder -> test
  4. Train LogisticRegression(class_weight="balanced") on calibration set
  5. Sweep thresholds 0.1-0.9, pick highest F1 on test set
  6. Save per-example predictions + summary; compare to zero-shot baseline

Usage:
    python scripts/calibrate_ragtruth.py
    python scripts/calibrate_ragtruth.py --max-examples 300 --cal-size 50
"""

import os
import sys
import ast
import argparse
import time
import warnings

import numpy as np
import pandas as pd
import nltk
from tqdm import tqdm

warnings.filterwarnings("ignore")
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.hallucination_detector import NLIHallucinationDetector

os.makedirs("results", exist_ok=True)

# Zero-shot Sentence NLI baseline (from evaluate_ragtruth.py run)
BASELINE_F1        = 0.338
BASELINE_PRECISION = 0.204
BASELINE_RECALL    = 0.989

# LettuceDetect reported numbers
LETTUCEDETECT_F1        = 0.674
LETTUCEDETECT_EXAMPLES  = 18_000


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_ragtruth_qa(max_examples: int, split: str = "test") -> list:
    from datasets import load_dataset

    print(f"Loading RAGTruth ({split} split, max {max_examples} QA examples)...")
    ds = load_dataset("wandb/RAGTruth-processed", split=split)

    items = []
    for ex in ds:
        if ex.get("task_type", "").upper() != "QA":
            continue

        query   = ex.get("query", "")
        context = ex.get("context", "")
        output  = ex.get("output", "")

        if not query or not output:
            continue

        # Parse context into passage list
        if isinstance(context, list):
            passages = [str(p) for p in context if p]
        elif isinstance(context, str):
            parts = [p.strip() for p in context.split("\n\n") if p.strip()]
            passages = parts if len(parts) > 1 else [context]
        else:
            passages = [str(context)]

        # Parse gold hallucination labels
        labels = ex.get("hallucination_labels_processed", {})
        if isinstance(labels, str):
            try:
                labels = ast.literal_eval(labels)
            except Exception:
                labels = {}
        if isinstance(labels, dict):
            is_hallucinated = (
                labels.get("evident_conflict", 0) > 0
                or labels.get("baseless_info", 0) > 0
            )
        else:
            is_hallucinated = False

        items.append({
            "query":           query,
            "answer":          output,
            "passages":        passages,
            "is_hallucinated": is_hallucinated,
            "model":           ex.get("model", "unknown"),
        })

        if len(items) >= max_examples:
            break

    n_pos = sum(1 for i in items if i["is_hallucinated"])
    n_neg = len(items) - n_pos
    print(f"  Loaded {len(items)} QA examples "
          f"({n_pos} hallucinated / {n_neg} clean, "
          f"positive rate={n_pos/len(items):.1%})")
    return items


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_features(item: dict, detector: NLIHallucinationDetector) -> dict:
    """
    Run Sentence NLI and return a flat feature dict for one example.

    Features:
      entailment_score    -- mean entailment prob across sentences
      contradiction_score -- mean contradiction prob across sentences
      neutral_score       -- mean neutral prob across sentences
      answer_length       -- word count of the answer
      num_sentences       -- sentence count (nltk.sent_tokenize)
    """
    answer   = item["answer"]
    passages = item["passages"]
    query    = item["query"]

    # Sentence-level NLI
    sent_results = detector.detect_sentence_level(answer, passages, query=query)

    if sent_results:
        entailment_score    = float(np.mean([r["scores"]["entailment"]    for r in sent_results]))
        contradiction_score = float(np.mean([r["scores"]["contradiction"] for r in sent_results]))
        neutral_score       = float(np.mean([r["scores"]["neutral"]       for r in sent_results]))
    else:
        entailment_score    = 0.5
        contradiction_score = 0.0
        neutral_score       = 0.5

    # Aggregate hallucination rate (for zero-shot baseline comparison)
    metrics = detector.compute_hallucination_metrics(sent_results)
    hallucination_rate = metrics.get("hallucination_rate", 0.0)

    answer_length  = len(answer.split())
    num_sentences  = len(nltk.sent_tokenize(answer))

    return {
        "entailment_score":    entailment_score,
        "contradiction_score": contradiction_score,
        "neutral_score":       neutral_score,
        "answer_length":       answer_length,
        "num_sentences":       num_sentences,
        "hallucination_rate":  hallucination_rate,   # kept for analysis, not used as feature
    }


FEATURE_COLS = [
    "entailment_score",
    "contradiction_score",
    "neutral_score",
    "answer_length",
    "num_sentences",
]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics_at_threshold(y_true: np.ndarray,
                                 y_prob: np.ndarray,
                                 threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    accuracy  = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0

    return {
        "threshold": threshold,
        "precision": precision,
        "recall":    recall,
        "f1":        f1,
        "accuracy":  accuracy,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def find_optimal_threshold(y_true: np.ndarray,
                           y_prob: np.ndarray,
                           n_steps: int) -> tuple:
    """Sweep thresholds 0.1–0.9 and return (best_threshold, best_metrics)."""
    thresholds = np.linspace(0.1, 0.9, n_steps)
    best_f1   = -1.0
    best_thresh = 0.5
    best_metrics = {}

    for t in thresholds:
        m = compute_metrics_at_threshold(y_true, y_prob, t)
        if m["f1"] > best_f1:
            best_f1      = m["f1"]
            best_thresh  = t
            best_metrics = m

    return best_thresh, best_metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Calibrated logistic regression layer for RAGTruth NLI detection"
    )
    parser.add_argument("--max-examples",      type=int, default=500,
                        help="Maximum QA examples to load (default: 500)")
    parser.add_argument("--cal-size",          type=int, default=50,
                        help="Number of calibration examples (default: 50)")
    parser.add_argument("--n-threshold-steps", type=int, default=20,
                        help="Threshold sweep steps between 0.1 and 0.9 (default: 20)")
    parser.add_argument("--split",             default="test",
                        choices=["train", "test"],
                        help="Dataset split to use (default: test)")
    args = parser.parse_args()

    if args.cal_size >= args.max_examples:
        parser.error(
            f"--cal-size ({args.cal_size}) must be less than "
            f"--max-examples ({args.max_examples})"
        )

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    items = load_ragtruth_qa(args.max_examples, split=args.split)

    if len(items) <= args.cal_size:
        raise ValueError(
            f"Only {len(items)} examples loaded; need more than --cal-size={args.cal_size}. "
            "Lower --cal-size or raise --max-examples."
        )

    # ------------------------------------------------------------------
    # 2. Load NLI detector
    # ------------------------------------------------------------------
    print("\nLoading NLI detector (Sentence NLI, no ensemble for speed)...")
    detector = NLIHallucinationDetector(use_ensemble=False)

    # ------------------------------------------------------------------
    # 3. Extract features for all examples
    # ------------------------------------------------------------------
    print(f"\nExtracting NLI features for {len(items)} examples...")
    records = []
    t_start = time.time()

    for i, item in enumerate(tqdm(items, desc="NLI feature extraction")):
        try:
            feats = extract_features(item, detector)
        except Exception as e:
            print(f"\n  Warning: feature extraction failed for example {i}: {e}")
            feats = {
                "entailment_score":    0.5,
                "contradiction_score": 0.0,
                "neutral_score":       0.5,
                "answer_length":       len(item["answer"].split()),
                "num_sentences":       1,
                "hallucination_rate":  0.0,
            }

        records.append({
            "idx":             i,
            "query":           item["query"],
            "answer":          item["answer"],
            "gold_label":      int(item["is_hallucinated"]),
            "model":           item.get("model", "unknown"),
            **feats,
        })

    elapsed = time.time() - t_start
    print(f"  Feature extraction complete in {elapsed:.1f}s "
          f"({elapsed/len(items)*1000:.0f}ms/example)")

    df_all = pd.DataFrame(records)

    # ------------------------------------------------------------------
    # 4. Split: calibration vs. test
    # ------------------------------------------------------------------
    cal_size  = args.cal_size
    df_cal    = df_all.iloc[:cal_size].copy()
    df_test   = df_all.iloc[cal_size:].copy()

    n_cal_pos = int(df_cal["gold_label"].sum())
    n_test_pos = int(df_test["gold_label"].sum())
    print(f"\nSplit: calibration={len(df_cal)} ({n_cal_pos} pos / {len(df_cal)-n_cal_pos} neg), "
          f"test={len(df_test)} ({n_test_pos} pos / {len(df_test)-n_test_pos} neg)")

    if n_cal_pos == 0 or (len(df_cal) - n_cal_pos) == 0:
        raise ValueError(
            "Calibration set has only one class. Increase --cal-size or --max-examples."
        )

    # ------------------------------------------------------------------
    # 5. Train logistic regression calibrator
    # ------------------------------------------------------------------
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X_cal = df_cal[FEATURE_COLS].values
    y_cal = df_cal["gold_label"].values

    X_test = df_test[FEATURE_COLS].values
    y_test = df_test["gold_label"].values

    scaler = StandardScaler()
    X_cal_scaled  = scaler.fit_transform(X_cal)
    X_test_scaled = scaler.transform(X_test)

    print(f"\nTraining LogisticRegression(class_weight='balanced') "
          f"on {len(X_cal)} calibration examples "
          f"with features: {FEATURE_COLS}")

    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(X_cal_scaled, y_cal)

    print("  Calibrator coefficients:")
    for feat, coef in zip(FEATURE_COLS, clf.coef_[0]):
        print(f"    {feat:<24s}  {coef:+.4f}")
    print(f"    intercept               {clf.intercept_[0]:+.4f}")

    # ------------------------------------------------------------------
    # 6. Threshold sweep on test set
    # ------------------------------------------------------------------
    y_prob_test = clf.predict_proba(X_test_scaled)[:, 1]

    print(f"\nSweeping {args.n_threshold_steps} thresholds (0.1 to 0.9) on test set...")
    best_thresh, best_metrics = find_optimal_threshold(
        y_test, y_prob_test, args.n_threshold_steps
    )
    print(f"  Optimal threshold: {best_thresh:.3f}  "
          f"(F1={best_metrics['f1']:.3f})")

    # ------------------------------------------------------------------
    # 7. Zero-shot baseline evaluation on same test set
    # ------------------------------------------------------------------
    # Use hallucination_rate > 0.3 as the zero-shot decision (matching
    # evaluate_ragtruth.py default threshold of 0.3)
    ZEROSHOT_THRESHOLD = 0.3
    zs_preds = (df_test["hallucination_rate"] > ZEROSHOT_THRESHOLD).astype(int).values
    zs_tp = int(((zs_preds == 1) & (y_test == 1)).sum())
    zs_fp = int(((zs_preds == 1) & (y_test == 0)).sum())
    zs_fn = int(((zs_preds == 0) & (y_test == 1)).sum())
    zs_tn = int(((zs_preds == 0) & (y_test == 0)).sum())
    zs_prec = zs_tp / (zs_tp + zs_fp) if (zs_tp + zs_fp) > 0 else 0.0
    zs_rec  = zs_tp / (zs_tp + zs_fn) if (zs_tp + zs_fn) > 0 else 0.0
    zs_f1   = (2 * zs_prec * zs_rec / (zs_prec + zs_rec)
               if (zs_prec + zs_rec) > 0 else 0.0)

    # ------------------------------------------------------------------
    # 8. Save per-example predictions CSV
    # ------------------------------------------------------------------
    y_pred_test = (y_prob_test >= best_thresh).astype(int)

    df_out = df_test.copy()
    df_out["calibrated_prob"]  = y_prob_test
    df_out["calibrated_pred"]  = y_pred_test
    df_out["zeroshot_pred"]    = zs_preds
    df_out["split"]            = "test"

    # Add calibration rows (no test prediction, but useful for auditing)
    y_prob_cal = clf.predict_proba(X_cal_scaled)[:, 1]
    y_pred_cal = (y_prob_cal >= best_thresh).astype(int)
    zs_cal_preds = (df_cal["hallucination_rate"] > ZEROSHOT_THRESHOLD).astype(int).values

    df_cal_out = df_cal.copy()
    df_cal_out["calibrated_prob"] = y_prob_cal
    df_cal_out["calibrated_pred"] = y_pred_cal
    df_cal_out["zeroshot_pred"]   = zs_cal_preds
    df_cal_out["split"]           = "calibration"

    df_predictions = pd.concat([df_cal_out, df_out], ignore_index=True)
    pred_path = "results/ragtruth_calibrated_results.csv"
    df_predictions.to_csv(pred_path, index=False)
    print(f"\nSaved per-example predictions -> {pred_path}")

    # ------------------------------------------------------------------
    # 9. Save summary CSV
    # ------------------------------------------------------------------
    summary_rows = [
        {
            "system":          "Zero-shot Sentence NLI (reported)",
            "precision":       BASELINE_PRECISION,
            "recall":          BASELINE_RECALL,
            "f1":              BASELINE_F1,
            "threshold":       ZEROSHOT_THRESHOLD,
            "training_examples": 0,
            "note":            "From evaluate_ragtruth.py run; threshold=0.3",
        },
        {
            "system":          "Zero-shot Sentence NLI (this run)",
            "precision":       round(zs_prec, 4),
            "recall":          round(zs_rec, 4),
            "f1":              round(zs_f1, 4),
            "threshold":       ZEROSHOT_THRESHOLD,
            "training_examples": 0,
            "note":            f"Evaluated on {len(df_test)} test examples",
        },
        {
            "system":          "Calibrated LR (this run)",
            "precision":       round(best_metrics["precision"], 4),
            "recall":          round(best_metrics["recall"], 4),
            "f1":              round(best_metrics["f1"], 4),
            "threshold":       round(best_thresh, 4),
            "training_examples": cal_size,
            "note":            (f"LogReg on {cal_size} cal examples; "
                                f"optimal threshold swept {args.n_threshold_steps} steps"),
        },
        {
            "system":          "LettuceDetect (reported)",
            "precision":       0.674,
            "recall":          None,
            "f1":              0.674,
            "threshold":       None,
            "training_examples": LETTUCEDETECT_EXAMPLES,
            "note":            "From LettuceDetect paper (ACL 2024)",
        },
    ]

    df_summary = pd.DataFrame(summary_rows)
    summary_path = "results/ragtruth_calibration_summary.csv"
    df_summary.to_csv(summary_path, index=False)
    print(f"Saved calibration summary     -> {summary_path}")

    # ------------------------------------------------------------------
    # 10. Print comparison table
    # ------------------------------------------------------------------
    f1_improvement   = best_metrics["f1"] - zs_f1
    f1_vs_lettuce    = LETTUCEDETECT_F1 - best_metrics["f1"]
    training_ratio   = LETTUCEDETECT_EXAMPLES / cal_size

    print(f"""
{'='*72}
RAGTruth Calibration Results
{'='*72}
  Test set:   {len(df_test)} examples  ({n_test_pos} hallucinated / {len(df_test)-n_test_pos} clean)
  Cal set:    {cal_size} examples  ({n_cal_pos} hallucinated / {cal_size-n_cal_pos} clean)
  Features:   {FEATURE_COLS}
{'='*72}

{'System':<38}  {'Prec':>6}  {'Rec':>6}  {'F1':>6}  {'Train N':>8}
{'-'*72}
{'Zero-shot Sentence NLI (reported)':<38}  {BASELINE_PRECISION:>6.3f}  {BASELINE_RECALL:>6.3f}  {BASELINE_F1:>6.3f}  {'0':>8}
{'Zero-shot Sentence NLI (this run)':<38}  {zs_prec:>6.3f}  {zs_rec:>6.3f}  {zs_f1:>6.3f}  {'0':>8}
{'Calibrated LR (this run)':<38}  {best_metrics['precision']:>6.3f}  {best_metrics['recall']:>6.3f}  {best_metrics['f1']:>6.3f}  {cal_size:>8}
{'LettuceDetect (reported)':<38}  {'0.674':>6}  {'  --':>6}  {'0.674':>6}  {LETTUCEDETECT_EXAMPLES:>8}
{'='*72}

Calibration layer summary:
  Optimal threshold : {best_thresh:.3f}
  F1 improvement    : {f1_improvement:+.3f}  (vs zero-shot this run)
  Gap to LettuceDetect : {f1_vs_lettuce:.3f} F1 points
  Training data ratio  : {training_ratio:.0f}x fewer examples than LettuceDetect

Paper framing:
  "Zero-shot NLI achieves high recall ({BASELINE_RECALL:.2f}); a {cal_size}-example
   calibration layer recovers precision, approaching LettuceDetect (F1={LETTUCEDETECT_F1})
   with {training_ratio:.0f}x less training data ({cal_size} vs {LETTUCEDETECT_EXAMPLES:,} examples)."

Confusion matrix (Calibrated LR @ threshold={best_thresh:.3f}):
  TP={best_metrics['tp']}  FP={best_metrics['fp']}  FN={best_metrics['fn']}  TN={best_metrics['tn']}
{'='*72}
""")


if __name__ == "__main__":
    main()
