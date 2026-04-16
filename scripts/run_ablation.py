import os
import sys
import json
import argparse
import logging
import subprocess
from datetime import datetime
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.corrected_pipeline import CorrectedRAGPipeline
from src.evaluate import compute_exact_match, compute_f1

# ------------------------------------------------------------------ #
# Logging setup
# ------------------------------------------------------------------ #
os.makedirs("logs", exist_ok=True)
os.makedirs("results", exist_ok=True)

log_path = f"logs/ablation_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log"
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
    """Log GPU and memory state before starting."""
    log.info("=" * 60)
    log.info("SYSTEM STATE CHECK")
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
        log.info(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            log.info(f"CUDA device: {torch.cuda.get_device_name(0)}")
            log.info(f"CUDA memory free: {torch.cuda.mem_get_info()[0] / 1e9:.1f} GB")
    except Exception as e:
        log.info(f"Torch check: {e}")
    log.info("=" * 60)

CONFIGS = [
    {
        "name": "Baseline RAG",
        "use_self_reflection": False,
        "detection_mode": "none",
        "revision_policy": "none",
    },
    {
        "name": "Self-Reflection Only",
        "use_self_reflection": True,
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
        "name": "Sentence NLI + Revision (no SR)",
        "use_self_reflection": False,
        "detection_mode": "sentence",
        "revision_policy": "contradiction_aware",
    },
    {
        "name": "SR + Atomic NLI + Revision",
        "use_self_reflection": True,
        "detection_mode": "atomic",
        "revision_policy": "contradiction_aware",
    },
    {
        "name": "Full Pipeline (always-revise)",
        "use_self_reflection": True,
        "detection_mode": "sentence",
        "revision_policy": "always_revise",
    },
    {
        "name": "Full Pipeline (threshold-abstain)",
        "use_self_reflection": True,
        "detection_mode": "sentence",
        "revision_policy": "threshold_abstain",
    },
    {
        "name": "Full Pipeline (contradiction-aware)",
        "use_self_reflection": True,
        "detection_mode": "sentence",
        "revision_policy": "contradiction_aware",
    },
]


def sanitize_name(name: str) -> str:
    """Make config name safe for use as filename."""
    return name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus")


def run_config(config: dict, questions: list, max_questions: int) -> tuple:
    """
    Run a single ablation config and return (per_question_rows, summary_dict).
    """
    name = config["name"]
    log.info(f"\n{'='*60}")
    log.info(f"Config: {name}")
    log.info(f"{'='*60}")

    pipeline = CorrectedRAGPipeline(
        use_self_reflection=config["use_self_reflection"],
        detection_mode=config["detection_mode"],
        revision_policy=config["revision_policy"],
    )

    per_question = []
    qs = questions[:max_questions]

    for q in tqdm(qs, desc=name):
        question = q["question"]
        ground_truth = q["ground_truth_answer"]

        try:
            result = pipeline.run(question)
        except Exception as e:
            log.warning(f"Pipeline error for '{question[:50]}': {e}")
            result = {
                "answer": "",
                "original_answer": "",
                "retrieved_passages": [],
                "reflection_decision": "error",
                "detection_results": [],
                "hallucination_metrics": {},
                "action_taken": "error",
                "latency_ms": 0.0,
                "was_abstained": False,
            }

        answer = result.get("answer", "")
        em = compute_exact_match(answer, ground_truth)
        f1 = compute_f1(answer, ground_truth)
        hm = result.get("hallucination_metrics", {})

        per_question.append({
            "config": name,
            "question": question,
            "ground_truth": ground_truth,
            "predicted_answer": answer,
            "original_answer": result.get("original_answer", ""),
            "EM": em,
            "F1": f1,
            "hallucination_rate": hm.get("hallucination_rate", 0.0),
            "contradiction_rate": hm.get("contradiction_rate", 0.0),
            "was_abstained": result.get("was_abstained", False),
            "action_taken": result.get("action_taken", "skipped"),
            "reflection_decision": result.get("reflection_decision", "skipped"),
            "latency_ms": result.get("latency_ms", 0.0),
        })

    df = pd.DataFrame(per_question)

    summary = {
        "config": name,
        "EM": df["EM"].mean(),
        "F1": df["F1"].mean(),
        "hallucination_rate": df["hallucination_rate"].mean(),
        "contradiction_rate": df["contradiction_rate"].mean(),
        "abstention_rate": df["was_abstained"].mean(),
        "avg_latency_ms": df["latency_ms"].mean(),
        "n_questions": len(df),
    }

    return df, summary


def main():
    parser = argparse.ArgumentParser(description="Run ablation study on synthetic dataset.")
    parser.add_argument(
        "--max-questions",
        type=int,
        default=50,
        help="Maximum number of questions to evaluate (default: all 50).",
    )
    parser.add_argument(
        "--config-idx",
        type=int,
        default=None,
        help="Run only the config at this index (0-based). Default: run all.",
    )
    args = parser.parse_args()

    log_system_state()

    # Load questions
    questions_path = "data/questions.json"
    try:
        with open(questions_path, "r") as f:
            questions = json.load(f)
    except FileNotFoundError:
        log.error(f"{questions_path} not found. Run download_dataset.py first.")
        sys.exit(1)

    log.info(f"Loaded {len(questions)} questions from {questions_path}")

    # Determine which configs to run
    if args.config_idx is not None:
        if args.config_idx < 0 or args.config_idx >= len(CONFIGS):
            log.error(f"--config-idx must be between 0 and {len(CONFIGS)-1}.")
            sys.exit(1)
        configs_to_run = [CONFIGS[args.config_idx]]
    else:
        configs_to_run = CONFIGS

    log.info(f"Running {len(configs_to_run)} config(s), up to {args.max_questions} questions each.")

    all_summaries = []

    for config in configs_to_run:
        df, summary = run_config(config, questions, args.max_questions)

        # Save per-question results
        safe_name = sanitize_name(config["name"])
        csv_path = f"results/ablation_{safe_name}.csv"
        df.to_csv(csv_path, index=False)
        log.info(f"Saved per-question results to {csv_path}")

        # Free GPU cache between configs
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                log.info("GPU cache cleared.")
        except Exception:
            pass

        all_summaries.append(summary)

    # Print and save summary table
    summary_df = pd.DataFrame(all_summaries)

    print("\n" + "="*80)
    print("ABLATION SUMMARY")
    print("="*80)
    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    summary_df.to_csv("results/ablation_summary.csv", index=False)
    print("\nSaved summary to results/ablation_summary.csv")

    # Save pretty-printed text summary
    col_widths = {
        "config": 42,
        "EM": 6,
        "F1": 6,
        "hallucination_rate": 18,
        "contradiction_rate": 18,
        "abstention_rate": 16,
        "avg_latency_ms": 15,
    }

    header_parts = [
        f"{'Config':<42}",
        f"{'EM':>6}",
        f"{'F1':>6}",
        f"{'Hall.Rate':>10}",
        f"{'Contr.Rate':>11}",
        f"{'Abst.Rate':>10}",
        f"{'Latency(ms)':>12}",
    ]
    header = "  ".join(header_parts)
    separator = "-" * len(header)

    lines = ["ABLATION SUMMARY", separator, header, separator]
    for s in all_summaries:
        row = "  ".join([
            f"{s['config']:<42}",
            f"{s['EM']:>6.4f}",
            f"{s['F1']:>6.4f}",
            f"{s['hallucination_rate']:>10.4f}",
            f"{s['contradiction_rate']:>11.4f}",
            f"{s['abstention_rate']:>10.4f}",
            f"{s['avg_latency_ms']:>12.1f}",
        ])
        lines.append(row)
    lines.append(separator)

    summary_text = "\n".join(lines) + "\n"
    with open("results/ablation_summary.txt", "w") as f:
        f.write(summary_text)

    print(summary_text)
    print("Saved summary to results/ablation_summary.txt")


if __name__ == "__main__":
    main()
