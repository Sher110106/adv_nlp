"""
Evaluate the adaptive verification router against fixed-granularity baselines.

Runs 5 configs on HotpotQA 200Q and reports:
  - hallucination rate
  - latency
  - short-answer EM/F1
  - routing breakdown (% sent to atomic vs sentence for adaptive)

The key claim: adaptive routing achieves most of atomic's hallucination reduction
at close to sentence-level latency — a Pareto improvement over both fixed options.

Usage:
    python scripts/evaluate_adaptive.py
    python scripts/evaluate_adaptive.py --max-questions 100
"""

import os
import sys
import argparse

import pandas as pd
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.corrected_pipeline import CorrectedRAGPipeline
from src.query_router import QueryComplexityRouter
from src.evaluate import compute_exact_match, compute_f1

load_dotenv()
os.makedirs("results", exist_ok=True)

from openai import AzureOpenAI
client = AzureOpenAI(
    azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT", "https://sherpartap1101-5077-resource.cognitiveservices.azure.com/"),
    api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
    api_version="2025-01-01-preview",
)

CONFIGS = [
    {"name": "Sentence NLI Only",       "sr": False, "mode": "sentence",  "policy": "none"},
    {"name": "Atomic NLI Only",         "sr": False, "mode": "atomic",    "policy": "none"},
    {"name": "Adaptive Router",         "sr": False, "mode": "adaptive",  "policy": "none"},
    {"name": "Adaptive + SR + Revision","sr": True,  "mode": "adaptive",  "policy": "contradiction_aware"},
    # Reference: best full pipeline from prior experiments
    {"name": "SR + Atomic + Revision",  "sr": True,  "mode": "atomic",    "policy": "contradiction_aware"},
]

EXTRACT_PROMPT = """Extract the shortest answer (1-5 words max) from the text.
Return ONLY the short answer.

Question: {question}
Text: {answer}

Short answer:"""


def extract_short_answer(question: str, answer: str) -> str:
    if not answer or "cannot provide" in answer.lower():
        return answer
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": EXTRACT_PROMPT.format(
                question=question, answer=answer[:600])}],
            max_tokens=20, temperature=0.0,
        )
        return (resp.choices[0].message.content or answer).strip()
    except Exception:
        return answer


def load_hotpotqa(max_questions: int) -> list:
    from datasets import load_dataset
    print(f"Loading HotpotQA (max {max_questions})...")
    ds = load_dataset("hotpot_qa", "distractor", split=f"validation[:{max_questions}]")
    items = []
    for item in ds:
        ctx = item.get("context", {})
        passages = [t + ": " + " ".join(s)
                    for t, s in zip(ctx.get("title", []), ctx.get("sentences", []))]
        if item.get("question") and item.get("answer") and passages:
            items.append({
                "question": item["question"],
                "ground_truth_answer": item["answer"],
                "context_passages": passages,
            })
    print(f"  Loaded {len(items)} questions.")
    return items


def evaluate_config(questions, pipeline, config_name):
    rows = []
    router_decisions = []

    for q in tqdm(questions, desc=config_name[:40]):
        question = q["question"]
        ground_truth = q["ground_truth_answer"]
        try:
            result = pipeline.run(question, context_passages=q["context_passages"])
        except Exception as e:
            print(f"  Error: {e}")
            result = {"answer": "", "hallucination_metrics": {},
                      "was_abstained": False, "latency_ms": 0.0, "routing_decision": "n/a"}

        answer = result.get("answer", "")
        routing = result.get("routing_decision", "n/a")
        if routing != "n/a":
            router_decisions.append(routing)

        hm = result.get("hallucination_metrics", {})
        rows.append({
            "config": config_name,
            "question": question,
            "ground_truth": ground_truth,
            "predicted_answer": answer,
            "routing_decision": routing,
            "EM": compute_exact_match(answer, ground_truth),
            "F1": compute_f1(answer, ground_truth),
            "hallucination_rate": hm.get("hallucination_rate", 0.0),
            "contradiction_rate": hm.get("contradiction_rate", 0.0),
            "abstention_rate": float(result.get("was_abstained", False)),
            "latency_ms": result.get("latency_ms", 0.0),
        })

    return rows, router_decisions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-questions", type=int, default=200)
    parser.add_argument("--skip-atomic", action="store_true",
                        help="Skip pure Atomic NLI Only config (very slow at 26s/q)")
    parser.add_argument("--config-names", default=None,
                        help="Comma-separated list of config names to run. "
                             "E.g. --config-names 'Atomic NLI Only' to run just that one. "
                             "If not set, runs all (minus --skip-atomic exclusions).")
    parser.add_argument("--output-file", default=None,
                        help="Override output CSV path (default: results/adaptive_results.csv). "
                             "Use when running a single config to avoid overwriting full results.")
    args = parser.parse_args()

    questions = load_hotpotqa(args.max_questions)

    # Filter configs
    if args.config_names:
        wanted = {n.strip() for n in args.config_names.split(",")}
        active_configs = [c for c in CONFIGS if c["name"] in wanted]
        if not active_configs:
            print(f"ERROR: no configs matched {wanted}. Available: {[c['name'] for c in CONFIGS]}")
            return
    else:
        active_configs = [c for c in CONFIGS
                          if not (args.skip_atomic and c["name"] == "Atomic NLI Only")]

    # Show router breakdown on the question set before running
    router = QueryComplexityRouter()
    atomic_count = sum(1 for q in questions if router.classify(q["question"]) == "atomic")
    sentence_count = len(questions) - atomic_count
    print(f"\nRouter pre-analysis on {len(questions)} HotpotQA questions:")
    print(f"  → atomic:   {atomic_count} ({atomic_count/len(questions):.1%})")
    print(f"  → sentence: {sentence_count} ({sentence_count/len(questions):.1%})\n")

    all_rows = []
    summaries = []

    for cfg in active_configs:
        print(f"\n{'='*60}\nConfig: {cfg['name']}\n{'='*60}")
        pipeline = CorrectedRAGPipeline(
            use_self_reflection=cfg["sr"],
            detection_mode=cfg["mode"],
            revision_policy=cfg["policy"],
        )
        rows, decisions = evaluate_config(questions, pipeline, cfg["name"])
        all_rows.extend(rows)

        df = pd.DataFrame(rows)
        summary = {
            "config": cfg["name"],
            "EM": df["EM"].mean(),
            "F1": df["F1"].mean(),
            "hallucination_rate": df["hallucination_rate"].mean(),
            "contradiction_rate": df["contradiction_rate"].mean(),
            "abstention_rate": df["abstention_rate"].mean(),
            "avg_latency_ms": df["latency_ms"].mean(),
            "n_questions": len(df),
            "pct_routed_atomic": sum(1 for d in decisions if d == "atomic") / len(decisions) if decisions else 0.0,
        }
        summaries.append(summary)

        if decisions:
            n_at = sum(1 for d in decisions if d == "atomic")
            print(f"  Routing: {n_at}/{len(decisions)} → atomic ({n_at/len(decisions):.1%})")

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # Save verbose results
    df_all = pd.DataFrame(all_rows)
    out_path = args.output_file if args.output_file else "results/adaptive_results.csv"
    df_all.to_csv(out_path, index=False)
    print(f"\nSaved to {out_path}")

    # Extract short answers for adaptive and sentence/atomic baselines
    print("\nExtracting short answers...")
    short_answers = []
    for _, row in tqdm(df_all.iterrows(), total=len(df_all)):
        short_answers.append(extract_short_answer(row["question"], row["predicted_answer"]))
    df_all["short_answer"] = short_answers
    df_all["EM_short"] = df_all.apply(
        lambda r: compute_exact_match(r["short_answer"], r["ground_truth"]), axis=1)
    df_all["F1_short"] = df_all.apply(
        lambda r: compute_f1(r["short_answer"], r["ground_truth"]), axis=1)
    short_path = out_path.replace(".csv", "_short.csv")
    df_all.to_csv(short_path, index=False)

    # Recompute summaries with short EM
    for s in summaries:
        cfg_rows = df_all[df_all["config"] == s["config"]]
        s["EM_short"] = cfg_rows["EM_short"].mean()
        s["F1_short"] = cfg_rows["F1_short"].mean()

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv("results/adaptive_summary.csv", index=False)

    # Print Pareto table
    print(f"\n{'='*90}")
    print("PARETO ANALYSIS: Hallucination Rate vs Latency")
    print(f"{'='*90}")
    print(f"{'Config':<30}  {'Hall%':>7}  {'Latency':>8}  {'EM_s':>6}  {'F1_s':>6}  {'Abst%':>7}  {'Atomic%':>8}")
    print("-" * 90)
    for s in summaries:
        print(f"{s['config']:<30}  {s['hallucination_rate']:>7.1%}  "
              f"{s['avg_latency_ms']:>7.0f}ms  {s['EM_short']:>6.3f}  "
              f"{s['F1_short']:>6.3f}  {s['abstention_rate']:>7.1%}  "
              f"{s['pct_routed_atomic']:>7.1%}")
    print("=" * 90)

    print("\nResults summary saved to results/adaptive_summary.csv")


if __name__ == "__main__":
    main()
