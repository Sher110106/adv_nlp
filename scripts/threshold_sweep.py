"""
Threshold sensitivity analysis: sweep contradiction_threshold and unsupported_threshold
on HotpotQA to produce an abstention-rate vs F1 tradeoff curve.

Design:
  - Base config: sentence detection, contradiction_aware policy, no SR (fastest config)
  - Sweep contradiction_threshold:  [0.1, 0.2, 0.3, 0.4, 0.5]  (unsupported fixed at 0.5)
  - Sweep unsupported_threshold:    [0.3, 0.5, 0.7]             (contradiction fixed at 0.3)
  - Total: 7 unique configs (the default 0.3/0.5 appears in both sweeps — run once)
  - 200 HotpotQA questions per config

Results saved to:
  results/threshold_sweep.csv        (per-question)
  results/threshold_sweep_summary.csv (per-config summary + tradeoff table)

Usage:
    python scripts/threshold_sweep.py
    python scripts/threshold_sweep.py --max-questions 100   # faster test run
"""

import os
import sys
import argparse
from datetime import datetime

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.corrected_pipeline import CorrectedRAGPipeline
from src.evaluate import compute_exact_match, compute_f1

os.makedirs("results", exist_ok=True)
os.makedirs("logs", exist_ok=True)

# -----------------------------------------------------------------------
# Sweep configurations
# -----------------------------------------------------------------------

CONTRADICTION_VALUES = [0.1, 0.2, 0.3, 0.4, 0.5]
UNSUPPORTED_VALUES   = [0.3, 0.5, 0.7]
FIXED_UNSUPPORTED    = 0.5   # held fixed during contradiction sweep
FIXED_CONTRADICTION  = 0.3   # held fixed during unsupported sweep

# Build deduplicated config list
def build_sweep_configs():
    configs = []
    seen = set()

    # Sweep contradiction_threshold
    for ct in CONTRADICTION_VALUES:
        key = (ct, FIXED_UNSUPPORTED)
        if key not in seen:
            seen.add(key)
            configs.append({
                "name": f"CT={ct:.1f} / US=0.5",
                "contradiction_threshold": ct,
                "unsupported_threshold": FIXED_UNSUPPORTED,
                "sweep_axis": "contradiction",
            })

    # Sweep unsupported_threshold
    for ut in UNSUPPORTED_VALUES:
        key = (FIXED_CONTRADICTION, ut)
        if key not in seen:
            seen.add(key)
            configs.append({
                "name": f"CT=0.3 / US={ut:.1f}",
                "contradiction_threshold": FIXED_CONTRADICTION,
                "unsupported_threshold": ut,
                "sweep_axis": "unsupported",
            })

    return configs


# -----------------------------------------------------------------------
# Dataset loading
# -----------------------------------------------------------------------

def load_hotpotqa(max_questions: int) -> list:
    from datasets import load_dataset
    print(f"Loading HotpotQA (max {max_questions})...")
    ds = load_dataset("hotpot_qa", "distractor", split=f"validation[:{max_questions}]")
    items = []
    for item in ds:
        question = item.get("question", "")
        ground_truth = item.get("answer", "")
        context_passages = []
        ctx = item.get("context", {})
        for title, sents in zip(ctx.get("title", []), ctx.get("sentences", [])):
            context_passages.append(title + ": " + " ".join(sents))
        if question and ground_truth and context_passages:
            items.append({
                "question": question,
                "ground_truth_answer": ground_truth,
                "context_passages": context_passages,
            })
    print(f"  Loaded {len(items)} questions.")
    return items


# -----------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------

def evaluate_config(questions: list, pipeline: CorrectedRAGPipeline, config_name: str) -> list:
    rows = []
    for q in tqdm(questions, desc=config_name[:50]):
        question = q["question"]
        ground_truth = q["ground_truth_answer"]
        context_passages = q["context_passages"]

        try:
            result = pipeline.run(question, context_passages=context_passages)
        except Exception as e:
            print(f"  Error: {e}")
            result = {
                "answer": "", "hallucination_metrics": {},
                "was_abstained": False, "latency_ms": 0.0,
            }

        answer = result.get("answer", "")
        hm = result.get("hallucination_metrics", {})
        rows.append({
            "config": config_name,
            "question": question,
            "ground_truth": ground_truth,
            "predicted_answer": answer,
            "EM": compute_exact_match(answer, ground_truth),
            "F1": compute_f1(answer, ground_truth),
            "hallucination_rate": hm.get("hallucination_rate", 0.0),
            "contradiction_rate": hm.get("contradiction_rate", 0.0),
            "abstention_rate": float(result.get("was_abstained", False)),
            "latency_ms": result.get("latency_ms", 0.0),
        })
    return rows


def compute_summary(rows: list, cfg: dict) -> dict:
    df = pd.DataFrame(rows)
    return {
        "config": cfg["name"],
        "contradiction_threshold": cfg["contradiction_threshold"],
        "unsupported_threshold": cfg["unsupported_threshold"],
        "sweep_axis": cfg["sweep_axis"],
        "EM": df["EM"].mean(),
        "F1": df["F1"].mean(),
        "hallucination_rate": df["hallucination_rate"].mean(),
        "abstention_rate": df["abstention_rate"].mean(),
        "avg_latency_ms": df["latency_ms"].mean(),
        "n_questions": len(df),
    }


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-questions", type=int, default=200)
    args = parser.parse_args()

    questions = load_hotpotqa(args.max_questions)
    configs = build_sweep_configs()

    print(f"\nRunning {len(configs)} threshold configs × {len(questions)} questions")
    print("Base: sentence detection, contradiction_aware policy, no SR\n")

    all_rows = []
    summaries = []

    for cfg in configs:
        print(f"\n{'='*60}")
        print(f"Config: {cfg['name']}")
        print(f"  contradiction_threshold={cfg['contradiction_threshold']}, "
              f"unsupported_threshold={cfg['unsupported_threshold']}")
        print(f"{'='*60}")

        pipeline = CorrectedRAGPipeline(
            use_self_reflection=False,
            detection_mode="sentence",
            revision_policy="contradiction_aware",
            contradiction_threshold=cfg["contradiction_threshold"],
            unsupported_threshold=cfg["unsupported_threshold"],
        )

        rows = evaluate_config(questions, pipeline, cfg["name"])
        all_rows.extend(rows)
        summaries.append(compute_summary(rows, cfg))

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # Save per-question results
    pd.DataFrame(all_rows).to_csv("results/threshold_sweep.csv", index=False)
    print("\nSaved to results/threshold_sweep.csv")

    # Save summary
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv("results/threshold_sweep_summary.csv", index=False)
    print("Saved to results/threshold_sweep_summary.csv")

    # Print tradeoff tables
    print(f"\n{'='*75}")
    print("Contradiction Threshold Sweep (unsupported_threshold=0.5 fixed)")
    print(f"{'='*75}")
    print(f"{'Config':<22}  {'CT':>5}  {'US':>5}  {'F1':>6}  {'Abst%':>7}  {'Hall%':>7}")
    print("-" * 75)
    for s in summaries:
        if s["sweep_axis"] == "contradiction":
            print(
                f"{s['config']:<22}  {s['contradiction_threshold']:>5.1f}  "
                f"{s['unsupported_threshold']:>5.1f}  {s['F1']:>6.4f}  "
                f"{s['abstention_rate']:>7.4f}  {s['hallucination_rate']:>7.4f}"
            )

    print(f"\n{'='*75}")
    print("Unsupported Threshold Sweep (contradiction_threshold=0.3 fixed)")
    print(f"{'='*75}")
    print(f"{'Config':<22}  {'CT':>5}  {'US':>5}  {'F1':>6}  {'Abst%':>7}  {'Hall%':>7}")
    print("-" * 75)
    for s in summaries:
        if s["sweep_axis"] == "unsupported":
            print(
                f"{s['config']:<22}  {s['contradiction_threshold']:>5.1f}  "
                f"{s['unsupported_threshold']:>5.1f}  {s['F1']:>6.4f}  "
                f"{s['abstention_rate']:>7.4f}  {s['hallucination_rate']:>7.4f}"
            )

    # Highlight optimal: best F1 per abstention bracket
    print(f"\n{'='*75}")
    print("Best F1 at each abstention bracket")
    print(f"{'='*75}")
    brackets = [(0.0, 0.15), (0.15, 0.25), (0.25, 0.40), (0.40, 1.0)]
    for lo, hi in brackets:
        in_bracket = [s for s in summaries if lo <= s["abstention_rate"] < hi]
        if in_bracket:
            best = max(in_bracket, key=lambda s: s["F1"])
            print(f"  Abstain [{lo:.0%}–{hi:.0%}): best F1={best['F1']:.4f}  "
                  f"→  {best['config']}  (CT={best['contradiction_threshold']}, "
                  f"US={best['unsupported_threshold']})")


if __name__ == "__main__":
    main()
