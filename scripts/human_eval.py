"""
Human evaluation script for RAG hallucination detection paper (EMNLP 2026).

Validates that the NLI-based hallucination_rate metric corresponds to actual
human-perceived hallucinations, providing inter-annotator agreement and
pipeline precision/recall/F1 against human gold labels.

Two modes:
  --prepare   Sample 50 HotpotQA examples and export annotation sheets.
  --score     Load filled annotation sheet, compute Cohen's κ and pipeline metrics.

Usage:
    python scripts/human_eval.py --prepare
    python scripts/human_eval.py --prepare --results-csv results/adaptive_results.csv
    python scripts/human_eval.py --score
"""

import os
import sys
import argparse
import random

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.evaluate import compute_exact_match, compute_f1

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_LABELS = ["supported", "partially_supported", "unsupported", "contradicted"]
HALLUCINATED_LABELS = {"partially_supported", "unsupported", "contradicted"}
HAL_THRESHOLD = 0.2  # router_flagged = hallucination_rate > this value
N_FLAGGED = 25
N_CLEAN = 25
RESULTS_DIR = "results"
ANNOTATION_SHEET = os.path.join(RESULTS_DIR, "human_eval_annotation_sheet.csv")
QUESTIONS_CSV = os.path.join(RESULTS_DIR, "human_eval_questions.csv")
EVAL_RESULTS_CSV = os.path.join(RESULTS_DIR, "human_eval_results.csv")

ANNOTATOR_INSTRUCTIONS = """
=============================================================================
HUMAN EVALUATION INSTRUCTIONS
=============================================================================

You will annotate 50 HotpotQA question-answer pairs.

For each row, read:
  - question          : the question asked
  - context_passages  : the retrieved passages (separated by |||)
  - predicted_answer  : the pipeline's generated answer

Then assign ONE of the following labels in your annotator column:

  supported           – The predicted answer is fully supported by the
                        context passages (no hallucination).

  partially_supported – The answer is mostly correct but contains some
                        information not supported or only weakly supported
                        by the passages.

  unsupported         – The answer makes claims that are not present in the
                        context passages at all.

  contradicted        – The answer directly contradicts information stated
                        in the context passages.

Guidelines:
  * Judge only whether the PREDICTED ANSWER is supported by the CONTEXT
    PASSAGES, NOT whether it is factually correct in the real world.
  * If the answer is "I cannot determine" or similar abstentions, label
    as "supported" (the system correctly declined to answer).
  * Focus on the content of the answer, not phrasing or fluency.

Fill in:
  annotator1_label  (first annotator)
  annotator2_label  (second annotator, independent pass)

Save as: results/human_eval_annotation_sheet.csv
Then run: python scripts/human_eval.py --score
=============================================================================
"""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_hotpotqa_contexts(questions: list[str]) -> dict[str, str]:
    """Return {question_text: joined_context_passages} from HotpotQA validation."""
    from datasets import load_dataset

    print("Loading HotpotQA distractor split (validation) to fetch context passages...")
    ds = load_dataset("hotpot_qa", "distractor", split="validation")

    question_set = set(questions)
    lookup: dict[str, str] = {}

    for item in ds:
        q = item.get("question", "")
        if q not in question_set:
            continue
        ctx = item.get("context", {})
        passages = [
            title + ": " + " ".join(sents)
            for title, sents in zip(ctx.get("title", []), ctx.get("sentences", []))
        ]
        lookup[q] = " ||| ".join(passages)
        if len(lookup) == len(question_set):
            break  # found all we need

    missing = question_set - set(lookup.keys())
    if missing:
        print(f"  Warning: could not find context for {len(missing)} question(s).")
        for q in missing:
            lookup[q] = ""

    print(f"  Fetched context for {len(lookup)} questions.")
    return lookup


def binarise(label: str) -> int:
    """Convert a label to binary: 0 = not hallucinated, 1 = hallucinated."""
    return 1 if label in HALLUCINATED_LABELS else 0


# ---------------------------------------------------------------------------
# Mode 1: prepare
# ---------------------------------------------------------------------------


def prepare(args):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)

    # ------------------------------------------------------------------
    # Load results CSV
    # ------------------------------------------------------------------
    if not os.path.exists(args.results_csv):
        print(f"ERROR: results CSV not found: {args.results_csv}")
        sys.exit(1)

    df_all = pd.read_csv(args.results_csv)
    print(f"Loaded {len(df_all)} rows from {args.results_csv}")

    # ------------------------------------------------------------------
    # Filter to Adaptive Router rows
    # ------------------------------------------------------------------
    df = df_all[df_all["config"] == "Adaptive Router"].copy()
    if df.empty:
        # Try case-insensitive / partial match
        mask = df_all["config"].str.contains("Adaptive Router", case=False, na=False)
        df = df_all[mask].copy()
    if df.empty:
        print("ERROR: No rows with config='Adaptive Router' found.")
        print("Available configs:", df_all["config"].unique().tolist())
        sys.exit(1)

    print(f"  {len(df)} rows for 'Adaptive Router'")

    df["router_flagged"] = (df["hallucination_rate"] > HAL_THRESHOLD).astype(int)

    # ------------------------------------------------------------------
    # Stratified sample
    # ------------------------------------------------------------------
    flagged = df[df["router_flagged"] == 1]
    clean = df[df["router_flagged"] == 0]

    n_flag = min(N_FLAGGED, len(flagged))
    n_clean = min(N_CLEAN, len(clean))

    if n_flag < N_FLAGGED:
        print(f"  Warning: only {n_flag} flagged rows available (wanted {N_FLAGGED}).")
    if n_clean < N_CLEAN:
        print(f"  Warning: only {n_clean} clean rows available (wanted {N_CLEAN}).")

    sample_flagged = flagged.sample(n=n_flag, random_state=args.seed)
    sample_clean = clean.sample(n=n_clean, random_state=args.seed)
    sample = pd.concat([sample_flagged, sample_clean]).reset_index(drop=True)
    sample["id"] = range(1, len(sample) + 1)

    print(f"  Sampled {n_flag} flagged + {n_clean} clean = {len(sample)} total")

    # ------------------------------------------------------------------
    # Fetch context passages from HotpotQA
    # ------------------------------------------------------------------
    ctx_lookup = load_hotpotqa_contexts(sample["question"].tolist())
    sample["context_passages"] = sample["question"].map(ctx_lookup).fillna("")

    # ------------------------------------------------------------------
    # Build questions CSV
    # ------------------------------------------------------------------
    questions_out = sample[[
        "id", "question", "context_passages",
        "predicted_answer", "ground_truth",
        "router_flagged", "hallucination_rate",
    ]].copy()

    questions_out.to_csv(QUESTIONS_CSV, index=False)
    print(f"  Saved questions to {QUESTIONS_CSV}")

    # ------------------------------------------------------------------
    # Build annotation sheet (same rows + blank annotator columns)
    # ------------------------------------------------------------------
    annotation_out = questions_out.copy()
    annotation_out["annotator1_label"] = ""
    annotation_out["annotator2_label"] = ""

    annotation_out.to_csv(ANNOTATION_SHEET, index=False)
    print(f"  Saved annotation sheet to {ANNOTATION_SHEET}")

    print(ANNOTATOR_INSTRUCTIONS)
    print(f"Sample breakdown:")
    print(f"  router_flagged=1 (hallucination_rate > {HAL_THRESHOLD}): {n_flag}")
    print(f"  router_flagged=0 (hallucination_rate <= {HAL_THRESHOLD}): {n_clean}")


# ---------------------------------------------------------------------------
# Mode 2: score
# ---------------------------------------------------------------------------


def score(args):
    # ------------------------------------------------------------------
    # Load annotation sheet
    # ------------------------------------------------------------------
    if not os.path.exists(ANNOTATION_SHEET):
        print(f"ERROR: annotation sheet not found: {ANNOTATION_SHEET}")
        print("Run --prepare first, then fill in the annotator columns.")
        sys.exit(1)

    df = pd.read_csv(ANNOTATION_SHEET)

    # Validate labels
    for col in ("annotator1_label", "annotator2_label"):
        if col not in df.columns:
            print(f"ERROR: column '{col}' missing from annotation sheet.")
            sys.exit(1)

    # Drop rows where either annotator hasn't filled in a label
    df["annotator1_label"] = df["annotator1_label"].str.strip().str.lower()
    df["annotator2_label"] = df["annotator2_label"].str.strip().str.lower()

    missing = df[
        (~df["annotator1_label"].isin(VALID_LABELS)) |
        (~df["annotator2_label"].isin(VALID_LABELS))
    ]
    if not missing.empty:
        print(f"WARNING: {len(missing)} rows have invalid or empty labels and will be skipped.")
        print(f"  Valid labels: {VALID_LABELS}")
        print(f"  Problematic ids: {missing['id'].tolist()}")
        df = df[
            df["annotator1_label"].isin(VALID_LABELS) &
            df["annotator2_label"].isin(VALID_LABELS)
        ].copy()

    if df.empty:
        print("ERROR: No fully-annotated rows remain. Fill in annotator columns first.")
        sys.exit(1)

    n = len(df)
    print(f"\nScoring {n} annotated rows.")

    # ------------------------------------------------------------------
    # Inter-annotator agreement: Cohen's κ
    # ------------------------------------------------------------------
    labels_a = df["annotator1_label"].tolist()
    labels_b = df["annotator2_label"].tolist()

    kappa = cohen_kappa_score(labels_a, labels_b, labels=VALID_LABELS)

    agreement_count = sum(a == b for a, b in zip(labels_a, labels_b))
    pct_agree = agreement_count / n

    print(f"\nInter-Annotator Agreement")
    print(f"  Exact agreement : {agreement_count}/{n} = {pct_agree:.1%}")
    print(f"  Cohen's κ       : {kappa:.4f}")

    if kappa >= 0.80:
        kappa_interp = "almost perfect"
    elif kappa >= 0.61:
        kappa_interp = "substantial"
    elif kappa >= 0.41:
        kappa_interp = "moderate"
    elif kappa >= 0.21:
        kappa_interp = "fair"
    else:
        kappa_interp = "slight"
    print(f"  Interpretation  : {kappa_interp} (Landis & Koch scale)")

    # ------------------------------------------------------------------
    # Majority label / gold binary
    # ------------------------------------------------------------------
    def majority_label(row):
        a, b = row["annotator1_label"], row["annotator2_label"]
        if a == b:
            return a
        return "unsupported"  # conservative when disagreeing

    df["majority_label"] = df.apply(majority_label, axis=1)
    df["gold_binary"] = df["majority_label"].apply(binarise)

    gold = df["gold_binary"].tolist()
    preds = df["router_flagged"].tolist()

    # ------------------------------------------------------------------
    # Pipeline metrics
    # ------------------------------------------------------------------
    prec, rec, f1, _ = precision_recall_fscore_support(
        gold, preds, pos_label=1, average="binary", zero_division=0
    )

    tp = sum(p == 1 and g == 1 for p, g in zip(preds, gold))
    fp = sum(p == 1 and g == 0 for p, g in zip(preds, gold))
    fn = sum(p == 0 and g == 1 for p, g in zip(preds, gold))
    tn = sum(p == 0 and g == 0 for p, g in zip(preds, gold))

    n_pos_gold = sum(gold)
    n_pred_pos = sum(preds)
    flag_rate = n_pred_pos / n

    print(f"\nGold label distribution (majority vote)")
    print(f"  Hallucinated (gold=1) : {n_pos_gold}/{n} = {n_pos_gold/n:.1%}")
    print(f"  Not hallucinated (0)  : {n - n_pos_gold}/{n} = {(n - n_pos_gold)/n:.1%}")

    print(f"\nPipeline (Adaptive Router) vs Gold")
    print(f"  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1        : {f1:.4f}")

    # ------------------------------------------------------------------
    # Random baseline (flag at same rate as router)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(42)
    n_random_trials = 10_000
    rand_precs, rand_recs, rand_f1s = [], [], []

    for _ in range(n_random_trials):
        rand_preds = rng.choice([0, 1], size=n, p=[1 - flag_rate, flag_rate]).tolist()
        rp, rr, rf, _ = precision_recall_fscore_support(
            gold, rand_preds, pos_label=1, average="binary", zero_division=0
        )
        rand_precs.append(rp)
        rand_recs.append(rr)
        rand_f1s.append(rf)

    rand_prec_mean = float(np.mean(rand_precs))
    rand_rec_mean = float(np.mean(rand_recs))
    rand_f1_mean = float(np.mean(rand_f1s))

    print(f"\nRandom Baseline (flag at {flag_rate:.1%}, averaged over {n_random_trials:,} trials)")
    print(f"  Precision : {rand_prec_mean:.4f}")
    print(f"  Recall    : {rand_rec_mean:.4f}")
    print(f"  F1        : {rand_f1_mean:.4f}")

    print(f"\nDelta (Pipeline − Random)")
    print(f"  ΔPrecision : {prec - rand_prec_mean:+.4f}")
    print(f"  ΔRecall    : {rec - rand_rec_mean:+.4f}")
    print(f"  ΔF1        : {f1 - rand_f1_mean:+.4f}")

    # ------------------------------------------------------------------
    # Label distribution breakdown
    # ------------------------------------------------------------------
    print(f"\nMajority label breakdown:")
    for lbl in VALID_LABELS:
        cnt = (df["majority_label"] == lbl).sum()
        print(f"  {lbl:<22} : {cnt:3d} ({cnt/n:.1%})")

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    os.makedirs(RESULTS_DIR, exist_ok=True)

    results_rows = [
        {"metric": "n_annotated", "value": n},
        {"metric": "pct_exact_agreement", "value": round(pct_agree, 4)},
        {"metric": "cohen_kappa", "value": round(kappa, 4)},
        {"metric": "n_gold_hallucinated", "value": n_pos_gold},
        {"metric": "n_router_flagged", "value": n_pred_pos},
        {"metric": "router_flag_rate", "value": round(flag_rate, 4)},
        {"metric": "pipeline_precision", "value": round(prec, 4)},
        {"metric": "pipeline_recall", "value": round(rec, 4)},
        {"metric": "pipeline_f1", "value": round(f1, 4)},
        {"metric": "random_baseline_precision", "value": round(rand_prec_mean, 4)},
        {"metric": "random_baseline_recall", "value": round(rand_rec_mean, 4)},
        {"metric": "random_baseline_f1", "value": round(rand_f1_mean, 4)},
        {"metric": "delta_precision", "value": round(prec - rand_prec_mean, 4)},
        {"metric": "delta_recall", "value": round(rec - rand_rec_mean, 4)},
        {"metric": "delta_f1", "value": round(f1 - rand_f1_mean, 4)},
        {"metric": "tp", "value": tp},
        {"metric": "fp", "value": fp},
        {"metric": "fn", "value": fn},
        {"metric": "tn", "value": tn},
    ]

    for lbl in VALID_LABELS:
        cnt = int((df["majority_label"] == lbl).sum())
        results_rows.append({"metric": f"label_{lbl}", "value": cnt})

    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(EVAL_RESULTS_CSV, index=False)
    print(f"\nResults saved to {EVAL_RESULTS_CSV}")

    # Also save annotated data with gold labels attached
    annotated_out = os.path.join(RESULTS_DIR, "human_eval_annotation_sheet_scored.csv")
    df.to_csv(annotated_out, index=False)
    print(f"Scored annotation sheet saved to {annotated_out}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Human evaluation for RAG hallucination detection (EMNLP 2026)."
    )

    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--prepare",
        action="store_true",
        help="Sample 50 examples and export annotation sheets.",
    )
    mode_group.add_argument(
        "--score",
        action="store_true",
        help="Score filled annotation sheet: compute IAA and pipeline metrics.",
    )

    parser.add_argument(
        "--results-csv",
        default=os.path.join(RESULTS_DIR, "adaptive_results.csv"),
        help="Path to adaptive_results.csv (used by --prepare). "
             f"Default: {os.path.join(RESULTS_DIR, 'adaptive_results.csv')}",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )

    args = parser.parse_args()

    if args.prepare:
        prepare(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
