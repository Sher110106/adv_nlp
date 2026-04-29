"""
Multi-model generator validation: run the same detection pipeline with a different
generator model to show the pipeline generalizes across LLM architectures.

Design:
  - Generator: configurable (default: meta-llama/llama-3.1-8b-instruct)
  - Detection pipeline: stays on frozen NLI models (DeBERTa + RoBERTa)
  - Self-reflection / decomposition / revision: stays on GPT-4o-mini
  - This isolates the variable: does detection work on outputs from different generators?

Runs 4 key configs on HotpotQA 200Q:
  1. Baseline RAG (no detection)
  2. Sentence NLI Only (detection without action)
  3. Atomic NLI Only (detection without action)
  4. SR + Atomic NLI + Revision (best full config)

Usage:
    python scripts/run_multimodel.py
    python scripts/run_multimodel.py --model "mistralai/mistral-7b-instruct"
    python scripts/run_multimodel.py --max-questions 50  # quick test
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


CONFIGS = [
    {
        "name": "Baseline RAG",
        "use_self_reflection": False,
        "detection_mode": "none",
        "revision_policy": "none",
    },
    {
        "name": "Sentence NLI Only",
        "use_self_reflection": False,
        "detection_mode": "sentence",
        "revision_policy": "none",
    },
    {
        "name": "Atomic NLI Only",
        "use_self_reflection": False,
        "detection_mode": "atomic",
        "revision_policy": "none",
    },
    {
        "name": "SR + Atomic NLI + Revision",
        "use_self_reflection": True,
        "detection_mode": "atomic",
        "revision_policy": "contradiction_aware",
    },
]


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


def evaluate_config(questions, pipeline, config_name):
    rows = []
    for q in tqdm(questions, desc=config_name[:45]):
        question = q["question"]
        ground_truth = q["ground_truth_answer"]
        try:
            result = pipeline.run(question, context_passages=q["context_passages"])
        except Exception as e:
            print(f"  Error: {e}")
            result = {"answer": "", "hallucination_metrics": {}, "was_abstained": False, "latency_ms": 0.0}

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="meta-llama/llama-3.1-8b-instruct",
                        help="OpenRouter model ID for the generator")
    parser.add_argument("--max-questions", type=int, default=200)
    args = parser.parse_args()

    model_short = args.model.split("/")[-1].replace("-instruct", "").replace("-", "_")
    print(f"\nMulti-model validation: generator={args.model}")
    print(f"Detection pipeline: NLI models + GPT-4o-mini (unchanged)\n")

    questions = load_hotpotqa(args.max_questions)
    all_rows = []
    summaries = []

    for cfg in CONFIGS:
        print(f"\n{'='*60}")
        print(f"Config: {cfg['name']} | Generator: {args.model}")
        print(f"{'='*60}")

        pipeline = CorrectedRAGPipeline(
            use_self_reflection=cfg["use_self_reflection"],
            detection_mode=cfg["detection_mode"],
            revision_policy=cfg["revision_policy"],
            generator_model=args.model,
        )

        rows = evaluate_config(questions, pipeline, cfg["name"])
        all_rows.extend(rows)

        df = pd.DataFrame(rows)
        summaries.append({
            "config": cfg["name"],
            "generator": args.model,
            "EM": df["EM"].mean(),
            "F1": df["F1"].mean(),
            "hallucination_rate": df["hallucination_rate"].mean(),
            "contradiction_rate": df["contradiction_rate"].mean(),
            "abstention_rate": df["abstention_rate"].mean(),
            "avg_latency_ms": df["latency_ms"].mean(),
            "n_questions": len(df),
        })

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # Save per-question results
    results_path = f"results/multimodel_{model_short}_results.csv"
    pd.DataFrame(all_rows).to_csv(results_path, index=False)
    print(f"\nSaved to {results_path}")

    # Save summary
    summary_path = f"results/multimodel_{model_short}_summary.csv"
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved summary to {summary_path}")

    # Print comparison
    print(f"\n{'='*75}")
    print(f"Multi-Model Results: {args.model}")
    print(f"{'='*75}")
    print(f"{'Config':<35}  {'EM':>6}  {'F1':>6}  {'Hall%':>7}  {'Abst%':>7}  {'Lat':>7}")
    print("-" * 75)
    for s in summaries:
        print(f"{s['config']:<35}  {s['EM']:>6.4f}  {s['F1']:>6.4f}  "
              f"{s['hallucination_rate']:>7.4f}  {s['abstention_rate']:>7.4f}  "
              f"{s['avg_latency_ms']:>6.0f}ms")


if __name__ == "__main__":
    main()
