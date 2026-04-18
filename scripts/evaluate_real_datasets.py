import os
import sys
import argparse
import logging
import subprocess
from datetime import datetime
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.corrected_pipeline import CorrectedRAGPipeline
from src.evaluate import compute_exact_match, compute_f1

os.makedirs("logs", exist_ok=True)
os.makedirs("results", exist_ok=True)

log_path = f"logs/real_datasets_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_path),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


def log_system_state():
    log.info("=" * 60)
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader"], text=True
        ).strip()
        log.info(f"GPU: {gpu}")
    except Exception:
        log.info("GPU: nvidia-smi not available")
    try:
        import torch
        if torch.cuda.is_available():
            log.info(f"CUDA device: {torch.cuda.get_device_name(0)}")
            log.info(f"CUDA memory free: {torch.cuda.mem_get_info()[0] / 1e9:.1f} GB")
    except Exception:
        pass
    log.info("=" * 60)

# ------------------------------------------------------------------ #
# Dataset loading helpers
# ------------------------------------------------------------------ #

def load_nq(max_questions: int = 200) -> list:
    """Load Natural Questions validation subset with long-answer context."""
    import re
    from datasets import load_dataset

    print(f"Loading Natural Questions (max {max_questions}, streaming to avoid 42GB download)...")
    try:
        ds = load_dataset("natural_questions", split="validation", streaming=True)
    except Exception as e:
        print(f"Error loading NQ: {e}")
        return []

    items = []
    for item in ds:
        if len(items) >= max_questions:
            break
        try:
            question = item["question"]["text"]
        except (KeyError, TypeError):
            question = item.get("question", "")

        ground_truth = ""
        context_passages = None
        try:
            annotations = item.get("annotations", {})

            # Extract short answer (ground truth)
            short_answers_list = annotations.get("short_answers", [])
            for sa in short_answers_list:
                texts = sa.get("text", [])
                if texts:
                    ground_truth = texts[0]
                    break

            # Extract long answer as context passage
            # long_answer can be a list of dicts or a dict with lists (columnar)
            long_answer_field = annotations.get("long_answer", {})
            if isinstance(long_answer_field, list):
                start_tokens = [la.get("start_token", -1) for la in long_answer_field]
                end_tokens = [la.get("end_token", -1) for la in long_answer_field]
            else:
                start_tokens = long_answer_field.get("start_token", [])
                end_tokens = long_answer_field.get("end_token", [])
            doc_tokens = item.get("document", {}).get("tokens", {}).get("token", [])
            if start_tokens and end_tokens and doc_tokens:
                for st, et in zip(start_tokens, end_tokens):
                    if st >= 0 and et > st:
                        raw_text = " ".join(doc_tokens[st:et])
                        clean_text = re.sub(r'<[^>]+>', ' ', raw_text)
                        clean_text = re.sub(r'\s+', ' ', clean_text).strip()
                        if clean_text and len(clean_text) > 20:
                            context_passages = [clean_text]
                            break
        except (KeyError, IndexError, TypeError):
            pass

        if question and ground_truth and context_passages:
            items.append({
                "question": question,
                "ground_truth_answer": ground_truth,
                "context_passages": context_passages,
            })

    print(f"  Loaded {len(items)} NQ questions with short answers and context.")
    return items


def load_hotpotqa(max_questions: int = 200) -> list:
    """Load HotpotQA validation subset with context paragraphs."""
    from datasets import load_dataset

    print(f"Loading HotpotQA (max {max_questions})...")
    try:
        ds = load_dataset("hotpot_qa", "distractor", split=f"validation[:{max_questions}]")
    except Exception as e:
        print(f"Error loading HotpotQA: {e}")
        return []

    items = []
    for item in ds:
        question = item.get("question", "")
        ground_truth = item.get("answer", "")

        # Extract the 10 context paragraphs (2 gold + 8 distractor)
        context_passages = []
        ctx = item.get("context", {})
        titles = ctx.get("title", [])
        sentences_list = ctx.get("sentences", [])
        for title, sents in zip(titles, sentences_list):
            passage = title + ": " + " ".join(sents)
            context_passages.append(passage)

        if question and ground_truth and context_passages:
            items.append({
                "question": question,
                "ground_truth_answer": ground_truth,
                "context_passages": context_passages,
            })

    print(f"  Loaded {len(items)} HotpotQA questions with context.")
    return items


# ------------------------------------------------------------------ #
# Evaluation runner
# ------------------------------------------------------------------ #

def evaluate_dataset(
    questions: list,
    pipeline: CorrectedRAGPipeline,
    config_name: str,
) -> list:
    """Run pipeline on questions and return list of result dicts."""
    rows = []
    for q in tqdm(questions, desc=config_name):
        question = q["question"]
        ground_truth = q["ground_truth_answer"]
        context_passages = q.get("context_passages", None)

        try:
            result = pipeline.run(question, context_passages=context_passages)
        except Exception as e:
            print(f"  Pipeline error for '{question[:50]}': {e}")
            result = {
                "answer": "",
                "original_answer": "",
                "detection_results": [],
                "hallucination_metrics": {},
                "action_taken": "error",
                "was_abstained": False,
                "latency_ms": 0.0,
            }

        answer = result.get("answer", "")
        em = compute_exact_match(answer, ground_truth)
        f1 = compute_f1(answer, ground_truth)
        hm = result.get("hallucination_metrics", {})

        rows.append({
            "config": config_name,
            "question": question,
            "ground_truth": ground_truth,
            "predicted_answer": answer,
            "EM": em,
            "F1": f1,
            "hallucination_rate": hm.get("hallucination_rate", 0.0),
            "contradiction_rate": hm.get("contradiction_rate", 0.0),
            "abstention_rate": float(result.get("was_abstained", False)),
            "latency_ms": result.get("latency_ms", 0.0),
        })

    return rows


def print_comparison_table(summaries: list, title: str):
    """Print a formatted comparison table."""
    print(f"\n{'='*70}")
    print(title)
    print(f"{'='*70}")
    header = (
        f"{'Config':<45}  {'EM':>6}  {'F1':>6}  {'Hall%':>7}  {'Abst%':>7}"
    )
    print(header)
    print("-" * 70)
    for s in summaries:
        print(
            f"{s['config']:<45}  "
            f"{s['EM']:>6.4f}  "
            f"{s['F1']:>6.4f}  "
            f"{s['hallucination_rate']:>7.4f}  "
            f"{s['abstention_rate']:>7.4f}"
        )
    print("=" * 70)


def compute_summary(rows: list, config_name: str) -> dict:
    df = pd.DataFrame(rows)
    return {
        "config": config_name,
        "EM": df["EM"].mean(),
        "F1": df["F1"].mean(),
        "hallucination_rate": df["hallucination_rate"].mean(),
        "contradiction_rate": df["contradiction_rate"].mean(),
        "abstention_rate": df["abstention_rate"].mean(),
        "avg_latency_ms": df["latency_ms"].mean(),
        "n_questions": len(df),
    }


# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #

def run_nq(max_questions: int):
    questions = load_nq(max_questions)
    if not questions:
        print("No NQ questions loaded — skipping.")
        return

    baseline_pipeline = CorrectedRAGPipeline(
        use_self_reflection=False,
        detection_mode="none",
        revision_policy="none",
    )
    best_pipeline = CorrectedRAGPipeline(
        use_self_reflection=True,
        detection_mode="sentence",
        revision_policy="contradiction_aware",
    )

    baseline_rows = evaluate_dataset(questions, baseline_pipeline, "Baseline RAG")
    best_rows = evaluate_dataset(questions, best_pipeline, "Full Pipeline (contradiction-aware)")

    all_rows = baseline_rows + best_rows
    df = pd.DataFrame(all_rows)

    os.makedirs("results", exist_ok=True)
    df.to_csv("results/nq_results.csv", index=False)
    print("Saved to results/nq_results.csv")

    summaries = [
        compute_summary(baseline_rows, "Baseline RAG"),
        compute_summary(best_rows, "Full Pipeline (contradiction-aware)"),
    ]
    print_comparison_table(summaries, "Natural Questions Results")

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv("results/nq_summary.csv", index=False)
    print("Saved summary to results/nq_summary.csv")


HOTPOTQA_CONFIGS = [
    {"name": "Baseline RAG", "use_self_reflection": False, "detection_mode": "none", "revision_policy": "none"},
    {"name": "Self-Reflection Only", "use_self_reflection": True, "detection_mode": "none", "revision_policy": "none"},
    {"name": "Sentence NLI Only", "use_self_reflection": False, "detection_mode": "sentence", "revision_policy": "none"},
    {"name": "Atomic NLI Only", "use_self_reflection": False, "detection_mode": "atomic", "revision_policy": "none"},
    {"name": "Sentence NLI + Revision (no SR)", "use_self_reflection": False, "detection_mode": "sentence", "revision_policy": "contradiction_aware"},
    {"name": "SR + Atomic NLI + Revision", "use_self_reflection": True, "detection_mode": "atomic", "revision_policy": "contradiction_aware"},
    {"name": "Full Pipeline (always-revise)", "use_self_reflection": True, "detection_mode": "sentence", "revision_policy": "always_revise"},
    {"name": "Full Pipeline (threshold-abstain)", "use_self_reflection": True, "detection_mode": "sentence", "revision_policy": "threshold_abstain"},
    {"name": "Full Pipeline (contradiction-aware)", "use_self_reflection": True, "detection_mode": "sentence", "revision_policy": "contradiction_aware"},
]


def run_hotpotqa(max_questions: int):
    questions = load_hotpotqa(max_questions)
    if not questions:
        print("No HotpotQA questions loaded — skipping.")
        return

    all_rows = []
    summaries = []

    for config in HOTPOTQA_CONFIGS:
        print(f"\n{'='*60}")
        print(f"Config: {config['name']}")
        print(f"{'='*60}")

        pipeline = CorrectedRAGPipeline(
            use_self_reflection=config["use_self_reflection"],
            detection_mode=config["detection_mode"],
            revision_policy=config["revision_policy"],
        )

        rows = evaluate_dataset(questions, pipeline, config["name"])
        all_rows.extend(rows)
        summaries.append(compute_summary(rows, config["name"]))

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    df = pd.DataFrame(all_rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/hotpotqa_results.csv", index=False)
    print("Saved to results/hotpotqa_results.csv")

    print_comparison_table(summaries, "HotpotQA Full Ablation Results")

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv("results/hotpotqa_summary.csv", index=False)
    print("Saved summary to results/hotpotqa_summary.csv")

    # Sentence vs Atomic comparison (Novelty 2)
    sent_sum = next((s for s in summaries if s["config"] == "Sentence NLI Only"), None)
    atom_sum = next((s for s in summaries if s["config"] == "Atomic NLI Only"), None)
    if sent_sum and atom_sum:
        print("\nSentence vs Atomic Detection Comparison (HotpotQA):")
        print(f"  Sentence NLI — Hall: {sent_sum['hallucination_rate']:.4f}, Latency: {sent_sum['avg_latency_ms']:.1f} ms")
        print(f"  Atomic NLI   — Hall: {atom_sum['hallucination_rate']:.4f}, Latency: {atom_sum['avg_latency_ms']:.1f} ms")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate pipeline on Natural Questions and HotpotQA."
    )
    parser.add_argument(
        "--dataset",
        choices=["nq", "hotpotqa", "both"],
        default="both",
        help="Which dataset(s) to evaluate on.",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=200,
        help="Maximum number of questions per dataset (default: 200).",
    )
    args = parser.parse_args()

    log_system_state()
    log.info(f"Dataset: {args.dataset}, max questions: {args.max_questions}")

    if args.dataset in ("nq", "both"):
        run_nq(args.max_questions)
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    if args.dataset in ("hotpotqa", "both"):
        run_hotpotqa(args.max_questions)


if __name__ == "__main__":
    main()
