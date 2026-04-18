"""
Post-process existing result CSVs to extract short answers from verbose LLM responses.

Instead of re-running the full pipeline (which takes hours), this script:
1. Loads an existing results CSV (hotpotqa_results.csv or nq_results.csv)
2. For each row, calls GPT to extract a <=5-word short answer from the verbose answer
3. Recomputes EM and F1 on the short answer
4. Saves a new CSV with EM_short, F1_short, and short_answer columns

Usage:
    python scripts/extract_short_answers.py --dataset hotpotqa
    python scripts/extract_short_answers.py --dataset nq
    python scripts/extract_short_answers.py --dataset both
"""

import os
import sys
import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.evaluate import compute_exact_match, compute_f1

load_dotenv()

from openai import AzureOpenAI
client = AzureOpenAI(
    azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT", "https://sherpartap1101-5077-resource.cognitiveservices.azure.com/"),
    api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
    api_version="2025-01-01-preview",
)

MODEL = "gpt-4o-mini"
ABSTAIN_MARKER = "cannot provide"


EXTRACT_PROMPT = """Extract the shortest possible answer (1-5 words maximum) from the text below.
Return ONLY the short answer, no punctuation, no explanation.

Question: {question}
Text: {answer}

Short answer:"""


def extract_short_answer(question: str, verbose_answer: str) -> str:
    """Call LLM to extract a short answer from a verbose response."""
    if not verbose_answer or ABSTAIN_MARKER in verbose_answer.lower():
        return verbose_answer  # keep abstentions as-is

    prompt = EXTRACT_PROMPT.format(question=question, answer=verbose_answer[:800])
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=20,
            temperature=0.0,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"  Extraction error: {e}")
        return verbose_answer


def process_dataset(input_csv: str, output_csv: str, workers: int = 8):
    """Load CSV, extract short answers in parallel, recompute metrics, save."""
    print(f"\nLoading {input_csv}...")
    df = pd.read_csv(input_csv)
    total = len(df)
    print(f"  {total} rows loaded.")

    short_answers = [""] * total
    indices = list(range(total))

    def _extract(idx):
        row = df.iloc[idx]
        answer = str(row.get("predicted_answer", "") or "")
        question = str(row.get("question", "") or "")
        return idx, extract_short_answer(question, answer)

    print(f"  Extracting short answers using {workers} parallel workers...")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_extract, i): i for i in indices}
        for future in tqdm(as_completed(futures), total=total):
            idx, short_ans = future.result()
            short_answers[idx] = short_ans
            time.sleep(0.02)  # light rate limiting

    df["short_answer"] = short_answers
    df["EM_short"] = df.apply(
        lambda r: compute_exact_match(r["short_answer"], str(r["ground_truth"])), axis=1
    )
    df["F1_short"] = df.apply(
        lambda r: compute_f1(r["short_answer"], str(r["ground_truth"])), axis=1
    )

    df.to_csv(output_csv, index=False)
    print(f"  Saved to {output_csv}")

    # Print summary comparison
    print(f"\n{'='*70}")
    print(f"Short-Answer Extraction Results: {os.path.basename(input_csv)}")
    print(f"{'='*70}")
    header = f"{'Config':<45}  {'EM':>6}  {'EM_s':>6}  {'F1':>6}  {'F1_s':>6}"
    print(header)
    print("-" * 70)
    for config, group in df.groupby("config"):
        orig_em = group["EM"].mean()
        short_em = group["EM_short"].mean()
        orig_f1 = group["F1"].mean()
        short_f1 = group["F1_short"].mean()
        print(
            f"{config:<45}  "
            f"{orig_em:>6.4f}  {short_em:>6.4f}  "
            f"{orig_f1:>6.4f}  {short_f1:>6.4f}"
        )
    print("=" * 70)

    # Save per-config summary
    summary_rows = []
    for config, group in df.groupby("config"):
        summary_rows.append({
            "config": config,
            "EM_verbose": group["EM"].mean(),
            "EM_short": group["EM_short"].mean(),
            "F1_verbose": group["F1"].mean(),
            "F1_short": group["F1_short"].mean(),
            "hallucination_rate": group["hallucination_rate"].mean(),
            "abstention_rate": group["abstention_rate"].mean(),
            "n_questions": len(group),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_path = output_csv.replace("_short.csv", "_short_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"  Summary saved to {summary_path}")
    return summary_df


def main():
    parser = argparse.ArgumentParser(description="Extract short answers from verbose pipeline outputs.")
    parser.add_argument("--dataset", choices=["hotpotqa", "nq", "both"], default="both")
    parser.add_argument("--workers", type=int, default=8, help="Parallel API workers")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)

    if args.dataset in ("hotpotqa", "both"):
        process_dataset(
            "results/hotpotqa_results.csv",
            "results/hotpotqa_results_short.csv",
            workers=args.workers,
        )

    if args.dataset in ("nq", "both"):
        process_dataset(
            "results/nq_results.csv",
            "results/nq_results_short.csv",
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
