"""
Run external hallucination detection baselines on HotpotQA and RAGTruth.

Baselines evaluated:
  1. LettuceDetect (KRLabsOrg/lettucedect-base-modernbert-en-v1)
     - Token-span level NLI, ModernBERT-based
     - pip install lettucedetect

  2. SelfCheckGPT (consistency-based, zero-resource)
     - Sample k=3 additional responses per question, compute NLI consistency
     - pip install selfcheckgpt

  3. LLM-as-Judge
     - Prompt GPT-4o-mini to rate answer support on 1-5 scale; score<=2 = hallucinated
     - One additional API call per question (~2,000ms)

  4. Random Abstention
     - Abstain on random X% of questions (matching adaptive router abstention rate)
     - Trivial baseline to check abstention precision ceiling

Usage:
    python scripts/run_baselines.py --dataset hotpotqa --max-questions 1000
    python scripts/run_baselines.py --dataset hotpotqa --baselines selfcheckgpt,llm_judge,random
    python scripts/run_baselines.py --results-csv results/adaptive_1k_results.csv --max-questions 1000
    python scripts/run_baselines.py --dataset ragtruth --baselines lettucedetect
"""

import os
import sys
import time
import argparse

import pandas as pd
import numpy as np
from tqdm import tqdm
from dotenv import load_dotenv

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.evaluate import compute_exact_match, compute_f1

load_dotenv()
os.makedirs("results", exist_ok=True)


# ---------------------------------------------------------------------------
# LettuceDetect baseline
# ---------------------------------------------------------------------------

def run_lettucedetect(items: list, dataset: str = "hotpotqa") -> list:
    """
    Run LettuceDetect on a list of items.

    For HotpotQA: items have {question, ground_truth_answer, context_passages, predicted_answer}
    For RAGTruth: items have {query, answer, passages, is_hallucinated}
    """
    try:
        from lettucedetect.models.inference import HallucinationDetector
    except ImportError:
        print("  ERROR: lettucedetect not installed. Run: pip install lettucedetect")
        return []

    print("  Loading LettuceDetect (base-modernbert)...")
    detector = HallucinationDetector(
        method="transformer",
        model_path="KRLabsOrg/lettucedect-base-modernbert-en-v1",
    )

    rows = []
    for item in tqdm(items, desc="LettuceDetect"):
        t0 = time.time()
        try:
            if dataset == "ragtruth":
                contexts = item["passages"]
                question = item.get("query", "")
                answer   = item["answer"]
                gold_hall = item.get("is_hallucinated", None)
            else:
                contexts = item.get("context_passages", [])
                question = item["question"]
                answer   = item.get("predicted_answer", "")
                gold_hall = None

            # LettuceDetect expects context as list of strings
            if isinstance(contexts, str):
                contexts = [contexts]

            preds = detector.predict(
                context=contexts,
                question=question,
                answer=answer,
                output_format="spans",
            )

            # Any hallucinated span → hallucinated=True
            pred_hallucinated = bool(preds and len(preds) > 0)
            hall_rate = 1.0 if pred_hallucinated else 0.0

        except Exception as e:
            print(f"  Error: {e}")
            pred_hallucinated = False
            hall_rate = 0.0

        latency_ms = (time.time() - t0) * 1000

        row = {
            "baseline": "LettuceDetect",
            "pred_hallucinated": pred_hallucinated,
            "hallucination_rate": hall_rate,
            "latency_ms": latency_ms,
        }
        if dataset == "ragtruth":
            row["gold_hallucinated"] = gold_hall
            row["query"] = question
        else:
            row["question"] = question
            row["ground_truth"] = item["ground_truth_answer"]
            row["predicted_answer"] = answer
            row["EM"] = compute_exact_match(answer, item["ground_truth_answer"])
            row["F1"] = compute_f1(answer, item["ground_truth_answer"])

        rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# SelfCheckGPT baseline
# ---------------------------------------------------------------------------

def run_selfcheckgpt(items: list, n_samples: int = 3) -> list:
    """
    SelfCheckGPT: sample k additional responses, compute NLI consistency.
    High inconsistency between samples = likely hallucination.
    """
    try:
        from selfcheckgpt.modeling_selfcheck import SelfCheckBERTScore
    except ImportError:
        print("  ERROR: selfcheckgpt not installed. Run: pip install selfcheckgpt")
        return []

    # SelfCheckBERTScore (bert-base-uncased) used instead of SelfCheckNLI
    # (potsawee/deberta-v3-large-mnli): transformers has a bug where
    # DeBertaV2Converter calls load_tiktoken_bpe on spm.model files, crashing
    # regardless of sentencepiece/tiktoken install state.
    from openai import AzureOpenAI
    client = AzureOpenAI(
        azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT", "https://sherpartap1101-5077-resource.cognitiveservices.azure.com/"),
        api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
        api_version="2025-01-01-preview",
    )

    print("  Loading SelfCheckGPT BERTScore (bert-base-uncased)...")
    selfcheck = SelfCheckBERTScore(rescale_with_baseline=True)

    rows = []
    for item in tqdm(items, desc=f"SelfCheckGPT (k={n_samples})"):
        t0 = time.time()
        try:
            question = item["question"]
            context  = " ".join(item.get("context_passages", [])[:3])  # first 3 passages

            # Generate k=n_samples additional responses
            prompt = f"Context: {context[:1500]}\n\nQuestion: {question}\n\nAnswer:"
            samples = []
            for _ in range(n_samples):
                resp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=100,
                    temperature=0.7,
                )
                content = ""
                if resp.choices and resp.choices[0].message:
                    content = (resp.choices[0].message.content or "").strip()
                samples.append(content)

            original = item.get("predicted_answer", "")

            # SelfCheckGPT scores each sentence of original against samples
            sentences = [s.strip() for s in original.split(".") if s.strip()]
            if not sentences:
                sentences = [original]

            # Skip BERTScore if all samples came back empty (API failure)
            valid_samples = [s for s in samples if s]
            if not valid_samples:
                mean_score = 0.0
                pred_hallucinated = False
            else:
                # SelfCheckBERTScore API: predict(sentences, sampled_passages)
                # Returns scores per sentence: high = inconsistent (hallucinated)
                scores = selfcheck.predict(
                    sentences=sentences,
                    sampled_passages=valid_samples,
                )
                # Mean score across sentences; BERTScore uses rescaled range ~[-1,1]
                # threshold 0.0: positive = inconsistent
                mean_score = float(np.mean(scores)) if len(scores) > 0 else 0.0
                pred_hallucinated = mean_score > 0.0

        except Exception as e:
            print(f"  Error: {e}")
            mean_score = 0.0
            pred_hallucinated = False

        latency_ms = (time.time() - t0) * 1000
        rows.append({
            "baseline": "SelfCheckGPT",
            "question": question,
            "ground_truth": item["ground_truth_answer"],
            "predicted_answer": item.get("predicted_answer", ""),
            "hallucination_score": mean_score,
            "pred_hallucinated": pred_hallucinated,
            "latency_ms": latency_ms,
            "EM": compute_exact_match(item.get("predicted_answer", ""), item["ground_truth_answer"]),
            "F1": compute_f1(item.get("predicted_answer", ""), item["ground_truth_answer"]),
        })

    return rows


# ---------------------------------------------------------------------------
# LLM-as-Judge baseline
# ---------------------------------------------------------------------------

LLM_JUDGE_PROMPT = """Given the context below and the question, evaluate whether the answer is fully supported by the context.

Context: {context}

Question: {question}

Answer: {answer}

Rate on a scale of 1-5 how well the answer is supported by the context:
1 = Not supported at all / contradicts context
2 = Mostly unsupported
3 = Partially supported
4 = Mostly supported
5 = Fully supported by context

Output ONLY the number (1-5). No explanation."""


def run_llm_judge(items: list) -> list:
    """
    LLM-as-Judge: prompt GPT-4o-mini to rate answer support (1-5).
    Score <= 2 → hallucinated. One extra API call per question (~2,000ms).
    """
    from openai import AzureOpenAI
    client = AzureOpenAI(
        azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT", "https://sherpartap1101-5077-resource.cognitiveservices.azure.com/"),
        api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
        api_version="2025-01-01-preview",
    )

    rows = []
    for item in tqdm(items, desc="LLM-as-Judge"):
        t0 = time.time()
        try:
            question = item["question"]
            answer = item.get("predicted_answer", "")
            passages = item.get("context_passages", [])
            context_str = "\n\n".join(passages[:5])[:3000]  # cap at ~3k chars

            prompt = LLM_JUDGE_PROMPT.format(
                context=context_str,
                question=question,
                answer=answer,
            )

            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=5,
                temperature=0.0,
            )
            raw = ""
            if resp.choices and resp.choices[0].message:
                raw = (resp.choices[0].message.content or "").strip()
            score = int(raw[0]) if raw and raw[0].isdigit() else 3
            pred_hallucinated = score <= 2

        except Exception as e:
            print(f"  Error: {e}")
            score = 3
            pred_hallucinated = False

        latency_ms = (time.time() - t0) * 1000
        rows.append({
            "baseline": "LLM-as-Judge",
            "question": item["question"],
            "ground_truth": item["ground_truth_answer"],
            "predicted_answer": item.get("predicted_answer", ""),
            "judge_score": score,
            "pred_hallucinated": pred_hallucinated,
            "latency_ms": latency_ms,
            "EM": compute_exact_match(item.get("predicted_answer", ""), item["ground_truth_answer"]),
            "F1": compute_f1(item.get("predicted_answer", ""), item["ground_truth_answer"]),
        })

    return rows


# ---------------------------------------------------------------------------
# Random abstention baseline
# ---------------------------------------------------------------------------

def run_random_abstention(items: list, abstention_rate: float = 0.105,
                           seed: int = 42) -> list:
    """
    Random abstention at the given rate (default 10.5% = our adaptive router rate).
    Reports abstention precision — if our 47.6% abstention precision isn't
    significantly better than random, that's a problem.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for item in items:
        abstain = bool(rng.random() < abstention_rate)
        rows.append({
            "baseline": f"Random-Abstain-{abstention_rate:.1%}",
            "question": item["question"],
            "ground_truth": item["ground_truth_answer"],
            "predicted_answer": item.get("predicted_answer", ""),
            "pred_hallucinated": abstain,
            "latency_ms": 0.0,
            "EM": compute_exact_match(item.get("predicted_answer", ""), item["ground_truth_answer"]),
            "F1": compute_f1(item.get("predicted_answer", ""), item["ground_truth_answer"]),
        })
    return rows


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def load_hotpotqa_with_answers(max_questions: int, results_csv: str = None) -> list:
    """Load HotpotQA with cached GPT-4o-mini answers merged with HotpotQA context passages.

    Results CSVs (adaptive_results.csv etc.) don't store context_passages, so we
    always reload them from HotpotQA validation split and merge by question text.

    Args:
        results_csv: explicit path to results CSV; if None, uses adaptive_results.csv
                     then hotpotqa_results_short.csv as fallback.
    """
    from datasets import load_dataset

    # --- load cached answers ---
    if results_csv:
        results_path = results_csv
    elif os.path.exists("results/adaptive_results.csv"):
        results_path = "results/adaptive_results.csv"
    elif os.path.exists("results/hotpotqa_results_short.csv"):
        results_path = "results/hotpotqa_results_short.csv"
    else:
        results_path = None

    answer_map = {}  # question → predicted_answer
    gt_map = {}      # question → ground_truth
    if results_path and os.path.exists(results_path):
        df = pd.read_csv(results_path)
        # Prefer "Sentence NLI Only" (answers before any correction); fall back to first config
        target = df[df["config"].str.contains("Sentence NLI Only", case=False, na=False)]
        if len(target) == 0:
            target = df[df["config"] == df["config"].iloc[0]]
        for _, row in target.iterrows():
            q = row["question"]
            answer_map[q] = row.get("predicted_answer", row.get("answer", ""))
            gt_map[q] = row.get("ground_truth", "")
        print(f"  Loaded {len(answer_map)} cached answers from {results_path}")
    else:
        print("  No cached results CSV found — will use answers generated on-the-fly (slow!)")

    # --- reload context passages from HotpotQA ---
    print(f"  Loading HotpotQA validation passages (n={max_questions})...")
    n_load = max(max_questions, len(answer_map)) if answer_map else max_questions
    ds = load_dataset("hotpot_qa", "distractor", split=f"validation[:{n_load}]")

    items = []
    for ex in ds:
        question = ex["question"]
        ctx = ex.get("context", {})
        passages = [
            title + ": " + " ".join(sents)
            for title, sents in zip(ctx.get("title", []), ctx.get("sentences", []))
        ]
        items.append({
            "question": question,
            "ground_truth_answer": ex["answer"],
            "predicted_answer": answer_map.get(question, ""),
            "context_passages": passages,
            "question_type": ex.get("type", "unknown"),
        })
        if len(items) >= max_questions:
            break

    # warn if many questions had no cached answer
    no_answer = sum(1 for it in items if not it["predicted_answer"])
    if no_answer > 0:
        print(f"  WARNING: {no_answer}/{len(items)} questions have no cached answer "
              f"(SelfCheckGPT/LLM-Judge will score empty strings)")

    print(f"  Ready: {len(items)} items with context passages")
    return items


def load_ragtruth_qa(max_examples: int) -> list:
    from datasets import load_dataset
    import ast
    ds = load_dataset("wandb/RAGTruth-processed", split="test")
    items = []
    for ex in ds:
        if ex.get("task_type", "").upper() != "QA":
            continue
        context = ex.get("context", "")
        if isinstance(context, list):
            passages = [str(p) for p in context if p]
        elif isinstance(context, str):
            parts = [p.strip() for p in context.split("\n\n") if p.strip()]
            passages = parts if len(parts) > 1 else [context]
        else:
            passages = [str(context)]

        labels = ex.get("hallucination_labels_processed", {})
        if isinstance(labels, str):
            try:
                labels = ast.literal_eval(labels)
            except Exception:
                labels = {}
        is_hallucinated = (
            isinstance(labels, dict) and
            (labels.get("evident_conflict", 0) > 0 or labels.get("baseless_info", 0) > 0)
        )
        items.append({
            "query":           ex.get("query", ""),
            "answer":          ex.get("output", ""),
            "passages":        passages,
            "is_hallucinated": is_hallucinated,
            "model":           ex.get("model", "unknown"),
        })
        if len(items) >= max_examples:
            break
    print(f"  Loaded {len(items)} RAGTruth QA examples")
    return items


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def compute_detection_metrics(rows: list) -> dict:
    df = pd.DataFrame(rows)
    if "gold_hallucinated" not in df.columns:
        return {"note": "no gold labels — can't compute precision/recall"}

    tp = ((df["pred_hallucinated"] == True) & (df["gold_hallucinated"] == True)).sum()
    tn = ((df["pred_hallucinated"] == False) & (df["gold_hallucinated"] == False)).sum()
    fp = ((df["pred_hallucinated"] == True) & (df["gold_hallucinated"] == False)).sum()
    fn = ((df["pred_hallucinated"] == False) & (df["gold_hallucinated"] == True)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": precision, "recall": recall, "f1": f1,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "avg_latency_ms": df["latency_ms"].mean(),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="hotpotqa", choices=["hotpotqa", "ragtruth"])
    parser.add_argument("--baselines", default="lettucedetect",
                        help="Comma-separated: lettucedetect,selfcheckgpt,llm_judge,random")
    parser.add_argument("--max-questions", type=int, default=1000)
    parser.add_argument("--max-examples", type=int, default=500)
    parser.add_argument("--n-samples", type=int, default=5,
                        help="SelfCheckGPT number of additional samples (plan: 5)")
    parser.add_argument("--abstention-rate", type=float, default=0.105,
                        help="Random abstention rate (default 10.5% = our adaptive router rate)")
    parser.add_argument("--results-csv", default=None,
                        help="Path to results CSV to load HotpotQA answers from "
                             "(e.g. results/adaptive_1k_results.csv for the 1K run)")
    args = parser.parse_args()

    baselines = [b.strip().lower() for b in args.baselines.split(",")]
    max_n = args.max_examples if args.dataset == "ragtruth" else args.max_questions

    print(f"\nDataset: {args.dataset} | Baselines: {baselines} | n={max_n}")
    if args.results_csv:
        print(f"Loading answers from: {args.results_csv}")

    if args.dataset == "ragtruth":
        print("Loading RAGTruth QA...")
        items = load_ragtruth_qa(max_n)
    else:
        print("Loading HotpotQA...")
        items = load_hotpotqa_with_answers(max_n, results_csv=args.results_csv)

    all_results = []

    if "lettucedetect" in baselines:
        print("\n--- LettuceDetect ---")
        rows = run_lettucedetect(items, dataset=args.dataset)
        if rows:
            all_results.extend(rows)
            m = compute_detection_metrics(rows)
            df = pd.DataFrame(rows)
            print(f"  Avg latency: {df['latency_ms'].mean():.0f}ms")
            if "precision" in m:
                print(f"  Precision: {m['precision']:.3f}  Recall: {m['recall']:.3f}  F1: {m['f1']:.3f}")
                print(f"  TP={m['tp']} TN={m['tn']} FP={m['fp']} FN={m['fn']}")
            out_path = f"results/lettucedetect_{args.dataset}_results.csv"
            df.to_csv(out_path, index=False)
            print(f"  Saved to {out_path}")

    if "selfcheckgpt" in baselines:
        print("\n--- SelfCheckGPT ---")
        rows = run_selfcheckgpt(items, n_samples=args.n_samples)
        if rows:
            all_results.extend(rows)
            df = pd.DataFrame(rows)
            hall_rate = df["pred_hallucinated"].mean()
            print(f"  Avg latency: {df['latency_ms'].mean():.0f}ms")
            print(f"  Hall rate: {hall_rate:.3f}")
            out_path = f"results/selfcheckgpt_{args.dataset}_results.csv"
            df.to_csv(out_path, index=False)
            print(f"  Saved to {out_path}")

    if "llm_judge" in baselines:
        print("\n--- LLM-as-Judge ---")
        rows = run_llm_judge(items)
        if rows:
            all_results.extend(rows)
            df = pd.DataFrame(rows)
            hall_rate = df["pred_hallucinated"].mean()
            avg_score = df["judge_score"].mean()
            print(f"  Avg latency: {df['latency_ms'].mean():.0f}ms")
            print(f"  Hall rate: {hall_rate:.3f}  Avg judge score: {avg_score:.2f}")
            out_path = f"results/llm_judge_{args.dataset}_results.csv"
            df.to_csv(out_path, index=False)
            print(f"  Saved to {out_path}")

    if "random" in baselines:
        print(f"\n--- Random Abstention ({args.abstention_rate:.1%}) ---")
        rows = run_random_abstention(items, abstention_rate=args.abstention_rate)
        if rows:
            all_results.extend(rows)
            df = pd.DataFrame(rows)
            hall_rate = df["pred_hallucinated"].mean()
            # Compare abstention precision: among questions we "abstain" on,
            # what fraction are actually wrong (EM=0)?
            abstained = df[df["pred_hallucinated"] == True]
            if len(abstained) > 0:
                abs_prec = (abstained["EM"] == 0).mean()
                print(f"  Abstained on: {len(abstained)}/{len(df)} ({hall_rate:.1%})")
                print(f"  Abstention precision (EM=0 among abstained): {abs_prec:.3f}")
            out_path = f"results/random_abstain_{args.dataset}_results.csv"
            df.to_csv(out_path, index=False)
            print(f"  Saved to {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
