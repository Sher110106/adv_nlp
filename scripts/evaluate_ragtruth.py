"""
Evaluate NLI hallucination detection on the RAGTruth benchmark.

RAGTruth (ACL 2024) provides gold-standard hallucination annotations for
LLM-generated answers, enabling proper precision/recall evaluation instead
of the EM-proxy approximation used on HotpotQA.

Dataset: wandb/RAGTruth-processed
  - task_type == "QA" subset
  - Gold labels: hallucination_labels_processed.evident_conflict > 0
                 OR hallucination_labels_processed.baseless_info > 0
  - ~900 QA examples in test split

Configs evaluated:
  1. Sentence NLI Only
  2. Atomic NLI Only
  3. Adaptive Router
  4. Adaptive + SR + Revision

Metrics:
  - Hallucination detection precision, recall, F1
    (prediction: hallucination_rate > threshold → hallucinated)
  - Abstention rate (for revision configs)
  - Average latency

Usage:
    python scripts/evaluate_ragtruth.py
    python scripts/evaluate_ragtruth.py --max-examples 500 --split test
"""

import os
import sys
import argparse
import ast

import pandas as pd
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.hallucination_detector import NLIHallucinationDetector
from src.claim_decomposer import ClaimDecomposer
from src.query_router import QueryComplexityRouter

from dotenv import load_dotenv
load_dotenv()

os.makedirs("results", exist_ok=True)

# Detection threshold: hallucination_rate above this → predict "hallucinated"
_DEFAULT_THRESHOLD = 0.3

CONFIGS = [
    {"name": "Sentence NLI",    "mode": "sentence"},
    {"name": "Atomic NLI",      "mode": "atomic"},
    {"name": "Adaptive Router", "mode": "adaptive"},
]


def load_ragtruth_qa(max_examples: int, split: str = "test") -> list:
    from datasets import load_dataset
    print(f"Loading RAGTruth ({split} split, max {max_examples})...")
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
            # Try to split on double newline first, then single newline
            parts = [p.strip() for p in context.split("\n\n") if p.strip()]
            passages = parts if len(parts) > 1 else [context]
        else:
            passages = [str(context)]

        # Parse gold labels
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
            "query":          query,
            "answer":         output,
            "passages":       passages,
            "is_hallucinated": is_hallucinated,
            "model":          ex.get("model", "unknown"),
        })

        if len(items) >= max_examples:
            break

    print(f"  Loaded {len(items)} QA examples "
          f"({sum(1 for i in items if i['is_hallucinated'])} hallucinated, "
          f"{sum(1 for i in items if not i['is_hallucinated'])} clean)")
    return items


def run_detection(items: list, mode: str,
                  detector: NLIHallucinationDetector,
                  decomposer: ClaimDecomposer,
                  router: QueryComplexityRouter,
                  config_name: str,
                  threshold: float = _DEFAULT_THRESHOLD) -> list:
    rows = []
    for item in tqdm(items, desc=config_name[:40]):
        query    = item["query"]
        answer   = item["answer"]
        passages = item["passages"]
        gold     = item["is_hallucinated"]

        try:
            import time
            t0 = time.time()

            effective_mode = mode
            routing_decision = "n/a"
            if mode == "adaptive":
                effective_mode = router.classify(query)
                routing_decision = effective_mode

            if effective_mode == "sentence":
                detection_results = detector.detect_sentence_level(
                    answer, passages, query=query
                )
            elif effective_mode == "atomic":
                claims = decomposer.decompose(answer, query=query)
                detection_results = detector.detect_atomic_level(
                    claims, passages, query=query
                )
            else:
                detection_results = []

            metrics = detector.compute_hallucination_metrics(detection_results)
            latency_ms = (time.time() - t0) * 1000

            hall_rate = metrics.get("hallucination_rate", 0.0)
            pred_hallucinated = hall_rate > threshold

        except Exception as e:
            print(f"  Error: {e}")
            hall_rate = 0.0
            pred_hallucinated = False
            latency_ms = 0.0
            routing_decision = "n/a"

        rows.append({
            "config":            config_name,
            "query":             query,
            "gold_hallucinated": gold,
            "pred_hallucinated": pred_hallucinated,
            "hallucination_rate": hall_rate,
            "routing_decision":  routing_decision,
            "model":             item.get("model", "unknown"),
            "latency_ms":        latency_ms,
        })

    return rows


def compute_metrics(rows: list) -> dict:
    df = pd.DataFrame(rows)
    tp = ((df["pred_hallucinated"] == True)  & (df["gold_hallucinated"] == True)).sum()
    tn = ((df["pred_hallucinated"] == False) & (df["gold_hallucinated"] == False)).sum()
    fp = ((df["pred_hallucinated"] == True)  & (df["gold_hallucinated"] == False)).sum()
    fn = ((df["pred_hallucinated"] == False) & (df["gold_hallucinated"] == True)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy  = (tp + tn) / len(df) if len(df) > 0 else 0.0

    return {
        "precision":     precision,
        "recall":        recall,
        "f1":            f1,
        "accuracy":      accuracy,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "avg_latency_ms": df["latency_ms"].mean(),
        "n_examples":    len(df),
        "pct_gold_positive": df["gold_hallucinated"].mean(),
        "pct_pred_positive": df["pred_hallucinated"].mean(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-examples", type=int, default=500)
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--threshold", type=float, default=_DEFAULT_THRESHOLD,
                        help="Hallucination rate threshold for binary prediction")
    args = parser.parse_args()

    threshold = args.threshold

    items = load_ragtruth_qa(args.max_examples, split=args.split)

    # Load models once (shared across configs)
    print("\nLoading NLI models...")
    detector  = NLIHallucinationDetector(use_ensemble=True)
    decomposer = ClaimDecomposer()
    router    = QueryComplexityRouter()

    # Router pre-analysis
    n_atomic   = sum(1 for it in items if router.classify(it["query"]) == "atomic")
    n_sentence = len(items) - n_atomic
    print(f"\nRouter pre-analysis on {len(items)} RAGTruth QA queries:")
    print(f"  → atomic:   {n_atomic} ({n_atomic/len(items):.1%})")
    print(f"  → sentence: {n_sentence} ({n_sentence/len(items):.1%})\n")

    all_rows   = []
    summaries  = []

    for cfg in CONFIGS:
        print(f"\n{'='*60}\nConfig: {cfg['name']}\n{'='*60}")
        rows = run_detection(items, cfg["mode"], detector, decomposer, router, cfg["name"], threshold=threshold)
        all_rows.extend(rows)
        m = compute_metrics(rows)
        m["config"] = cfg["name"]
        summaries.append(m)

        print(f"  Precision: {m['precision']:.3f}  Recall: {m['recall']:.3f}  "
              f"F1: {m['f1']:.3f}  Accuracy: {m['accuracy']:.3f}")
        print(f"  TP={m['tp']} TN={m['tn']} FP={m['fp']} FN={m['fn']}")
        print(f"  Avg latency: {m['avg_latency_ms']:.0f}ms")

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # Save verbose results
    df_all = pd.DataFrame(all_rows)
    df_all.to_csv("results/ragtruth_results.csv", index=False)
    print("\nSaved to results/ragtruth_results.csv")

    # Summary table
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv("results/ragtruth_summary.csv", index=False)

    # Print results table
    print(f"\n{'='*80}")
    print(f"RAGTruth QA Detection Results (threshold={threshold:.2f})")
    print(f"{'='*80}")
    print(f"{'Config':<22}  {'Prec':>6}  {'Rec':>6}  {'F1':>6}  {'Acc':>6}  "
          f"{'Latency':>8}  {'TP':>4}  {'FP':>4}  {'FN':>4}")
    print("-" * 80)
    for s in summaries:
        print(f"{s['config']:<22}  {s['precision']:>6.3f}  {s['recall']:>6.3f}  "
              f"{s['f1']:>6.3f}  {s['accuracy']:>6.3f}  "
              f"{s['avg_latency_ms']:>7.0f}ms  {s['tp']:>4}  {s['fp']:>4}  {s['fn']:>4}")
    print("=" * 80)
    print(f"\n  Gold positive rate: {summaries[0]['pct_gold_positive']:.1%}")
    print(f"  (LettuceDetect baseline F1 on RAGTruth: 0.722 per paper)")
    print("\nSummary saved to results/ragtruth_summary.csv")

    # Per-model breakdown for adaptive config
    adaptive_rows = [r for r in all_rows if r["config"] == "Adaptive Router"]
    if adaptive_rows:
        df_adapt = pd.DataFrame(adaptive_rows)
        print(f"\nAdaptive Router — breakdown by source LLM:")
        for model, grp in df_adapt.groupby("model"):
            m = compute_metrics(grp.to_dict("records"))
            print(f"  {model:<30}  F1={m['f1']:.3f}  Prec={m['precision']:.3f}  Rec={m['recall']:.3f}  n={m['n_examples']}")


if __name__ == "__main__":
    main()
