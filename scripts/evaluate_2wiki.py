"""
Evaluate AdaptRAG on 2WikiMultiHopQA — Week 2 cross-dataset transfer experiment.

Key question: Does the router (trained on ZERO 2Wiki examples, weights unchanged
from HotpotQA tuning) transfer to 2WikiMultiHopQA?

2WikiMultiHopQA has explicit question type labels:
  - comparison, bridge_comparison, inference, compositional

The prediction: comparison and bridge_comparison should benefit from atomic NLI
(same logic as HotpotQA), and the router should route them correctly without retuning.

What this produces:
  1. Main Pareto table: Sentence vs Adaptive vs Atomic on 2Wiki 1K
  2. Router accuracy by question type (% correctly routed to atomic/sentence)
  3. Hallucination rate gap per question type (does the granularity effect replicate?)
  4. Results saved to: results/wiki2_results.csv, results/wiki2_summary.csv

Usage:
    python scripts/evaluate_2wiki.py
    python scripts/evaluate_2wiki.py --max-questions 1000
    python scripts/evaluate_2wiki.py --max-questions 200 --skip-atomic
"""

import os
import sys
import argparse
import time

import pandas as pd
import numpy as np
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

# Same configs as evaluate_adaptive.py for direct comparison
CONFIGS = [
    {"name": "Sentence NLI Only",  "sr": False, "mode": "sentence", "policy": "none"},
    {"name": "Atomic NLI Only",    "sr": False, "mode": "atomic",   "policy": "none"},
    {"name": "Adaptive Router",    "sr": False, "mode": "adaptive", "policy": "none"},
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


def load_2wikimultihopqa(max_questions: int) -> list:
    """Load 2WikiMultiHopQA dev split with context passages and question type labels."""
    from datasets import load_dataset

    print(f"Loading 2WikiMultiHopQA (max {max_questions})...")
    # scholarly-shadows-syndicate/2wikimultihopqa — context is a JSON string of
    # [[title, [sentences...]], ...] pairs
    ds = load_dataset(
        "scholarly-shadows-syndicate/2wikimultihopqa",
        split=f"validation[:{max_questions}]",
    )

    items = []
    type_counts = {}
    for ex in ds:
        q_type = ex.get("type", "unknown")
        type_counts[q_type] = type_counts.get(q_type, 0) + 1

        # Parse context: stored as JSON string "[[title, [sent1, sent2, ...]], ...]"
        context_raw = ex.get("context", "[]")
        passages = []
        if isinstance(context_raw, str):
            import json as _json
            try:
                parsed = _json.loads(context_raw)
            except Exception:
                parsed = []
        else:
            parsed = context_raw  # already a list in some versions

        for entry in parsed:
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                title, sents = entry
                if isinstance(sents, list):
                    passages.append(title + ": " + " ".join(sents))
                else:
                    passages.append(title + ": " + str(sents))
            elif isinstance(entry, str):
                passages.append(entry)

        if not passages:
            continue  # skip if no context

        answer = ex.get("answer", "")
        question = ex.get("question", "")
        if not question or not answer:
            continue

        items.append({
            "question": question,
            "ground_truth_answer": answer,
            "context_passages": passages,
            "question_type": q_type,
            "supporting_facts": ex.get("supporting_facts", {}),
        })

    print(f"  Loaded {len(items)} questions.")
    print(f"  Type distribution: {type_counts}")
    return items


def evaluate_config(questions: list, pipeline, config_name: str) -> tuple:
    rows = []
    router_decisions = []

    for q in tqdm(questions, desc=config_name[:40]):
        question = q["question"]
        ground_truth = q["ground_truth_answer"]
        q_type = q.get("question_type", "unknown")

        try:
            result = pipeline.run(question, context_passages=q["context_passages"])
        except Exception as e:
            print(f"  Error on '{question[:50]}': {e}")
            result = {
                "answer": "", "hallucination_metrics": {},
                "was_abstained": False, "latency_ms": 0.0, "routing_decision": "n/a",
            }

        answer = result.get("answer", "")
        routing = result.get("routing_decision", "n/a")
        if routing != "n/a":
            router_decisions.append(routing)

        hm = result.get("hallucination_metrics", {})
        rows.append({
            "config": config_name,
            "question": question,
            "question_type": q_type,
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


def analyze_router_transfer(df: pd.DataFrame) -> None:
    """Print router accuracy by question type — the core transfer analysis."""
    adaptive_df = df[df["config"] == "Adaptive Router"].copy()
    if len(adaptive_df) == 0:
        return

    print("\n" + "=" * 60)
    print("ROUTER TRANSFER ANALYSIS (same weights as HotpotQA, zero retuning)")
    print("=" * 60)
    print(f"\n{'Question Type':<25} {'N':>5} {'% → Atomic':>12} {'Hall (Sent)':>12} {'Hall (Atom)':>12} {'Gap':>8}")
    print("-" * 75)

    sentence_df = df[df["config"] == "Sentence NLI Only"]
    atomic_df = df[df["config"] == "Atomic NLI Only"]

    for q_type in sorted(adaptive_df["question_type"].unique()):
        subset = adaptive_df[adaptive_df["question_type"] == q_type]
        n = len(subset)
        pct_atomic = (subset["routing_decision"] == "atomic").mean()

        # hallucination rates for this type from fixed configs
        sent_type = sentence_df[sentence_df["question_type"] == q_type]
        atom_type = atomic_df[atomic_df["question_type"] == q_type]
        hall_sent = sent_type["hallucination_rate"].mean() if len(sent_type) > 0 else float("nan")
        hall_atom = atom_type["hallucination_rate"].mean() if len(atom_type) > 0 else float("nan")
        gap = hall_sent - hall_atom if not (np.isnan(hall_sent) or np.isnan(hall_atom)) else float("nan")

        print(f"  {q_type:<23} {n:>5} {pct_atomic:>11.1%} {hall_sent:>11.3f} {hall_atom:>11.3f} {gap:>+8.3f}")

    print()

    # Overall routing stats
    total = len(adaptive_df)
    n_atomic = (adaptive_df["routing_decision"] == "atomic").sum()
    print(f"Overall: {n_atomic}/{total} ({n_atomic/total:.1%}) routed to atomic")

    # Expected routing from HotpotQA for comparison
    print("\nHotpotQA reference: 64.7% comparison → atomic, 17.5% bridge → atomic")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-questions", type=int, default=1000,
                        help="Number of 2WikiMultiHopQA questions to evaluate")
    parser.add_argument("--skip-atomic", action="store_true",
                        help="Skip Atomic NLI Only (very slow, ~27s/q)")
    parser.add_argument("--output-prefix", default="wiki2",
                        help="Prefix for output files in results/")
    args = parser.parse_args()

    questions = load_2wikimultihopqa(args.max_questions)
    if not questions:
        print("ERROR: No questions loaded. Check dataset name/access.")
        return

    # Pre-analysis: show how router would distribute these questions
    router = QueryComplexityRouter()
    type_routing = {}
    for q in questions:
        decision = router.classify(q["question"])
        q_type = q["question_type"]
        if q_type not in type_routing:
            type_routing[q_type] = {"atomic": 0, "sentence": 0}
        type_routing[q_type][decision] += 1

    print("\n--- Router pre-analysis on 2WikiMultiHopQA (no retuning) ---")
    print(f"{'Type':<25} {'N':>5} {'% → Atomic':>12}")
    for q_type, counts in sorted(type_routing.items()):
        total = counts["atomic"] + counts["sentence"]
        pct = counts["atomic"] / total if total > 0 else 0
        print(f"  {q_type:<23} {total:>5} {pct:>11.1%}")
    print()

    active_configs = [c for c in CONFIGS
                      if not (args.skip_atomic and c["name"] == "Atomic NLI Only")]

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

        df_cfg = pd.DataFrame(rows)
        summary = {
            "config": cfg["name"],
            "n_questions": len(rows),
            "EM": df_cfg["EM"].mean(),
            "F1": df_cfg["F1"].mean(),
            "hallucination_rate": df_cfg["hallucination_rate"].mean(),
            "contradiction_rate": df_cfg["contradiction_rate"].mean(),
            "abstention_rate": df_cfg["abstention_rate"].mean(),
            "avg_latency_ms": df_cfg["latency_ms"].mean(),
        }
        if decisions:
            summary["pct_atomic"] = decisions.count("atomic") / len(decisions)
        summaries.append(summary)

        print(f"  EM={summary['EM']:.3f}  Hall={summary['hallucination_rate']:.3f}  "
              f"Lat={summary['avg_latency_ms']:.0f}ms")

    # Save raw results
    df_all = pd.DataFrame(all_rows)
    out_csv = f"results/{args.output_prefix}_results.csv"
    df_all.to_csv(out_csv, index=False)
    print(f"\nSaved all rows to {out_csv}")

    # Save summary
    summary_df = pd.DataFrame(summaries)
    out_sum = f"results/{args.output_prefix}_summary.csv"
    summary_df.to_csv(out_sum, index=False)

    # Print summary table
    print("\n" + "=" * 70)
    print("2WikiMultiHopQA SUMMARY")
    print("=" * 70)
    print(summary_df.to_string(index=False, float_format="{:.3f}".format))

    # Router transfer analysis
    analyze_router_transfer(df_all)

    # Extract short answers for EM_short (same as HotpotQA eval)
    print("\nExtracting short answers for EM_short...")
    df_all["short_answer"] = ""
    df_all["EM_short"] = 0.0
    df_all["F1_short"] = 0.0
    for idx, row in tqdm(df_all.iterrows(), total=len(df_all)):
        short = extract_short_answer(row["question"], row["predicted_answer"])
        df_all.at[idx, "short_answer"] = short
        df_all.at[idx, "EM_short"] = compute_exact_match(short, row["ground_truth"])
        df_all.at[idx, "F1_short"] = compute_f1(short, row["ground_truth"])

    out_short = f"results/{args.output_prefix}_results_short.csv"
    df_all.to_csv(out_short, index=False)
    print(f"Saved with short answers to {out_short}")

    # EM_short summary per config + question type
    print("\n--- EM_short by config and question type ---")
    pivot = df_all.pivot_table(
        values="EM_short",
        index="question_type",
        columns="config",
        aggfunc="mean",
    )
    print(pivot.to_string(float_format="{:.3f}".format))

    print("\nDone.")


if __name__ == "__main__":
    main()
