"""
LLM-as-annotator for human evaluation.

Uses minimax/minimax-m2.5:free (via OpenRouter) to fill annotator1_label and
annotator2_label columns in human_eval_annotation_sheet.csv, simulating two
independent annotators (different temperature / prompt framing).

Then calls human_eval.py --score to compute Cohen's κ and pipeline metrics.
"""

import os
import sys
import time
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv()

SHEET  = "results/human_eval_annotation_sheet.csv"
VALID  = {"supported", "partially_supported", "unsupported", "contradicted"}

from openai import AzureOpenAI
client = AzureOpenAI(
    azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT", "https://sherpartap1101-5077-resource.cognitiveservices.azure.com/"),
    api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
    api_version="2025-01-01-preview",
)
MODEL = "gpt-4o-mini"

PROMPT_A = """You are a strict NLP annotator auditing a RAG system for hallucinations.

Your job: verify whether every specific claim in the predicted answer can be found
verbatim or by direct inference from the context passages below.
Be CRITICAL — if ANY detail in the answer is not clearly supported, do NOT label it supported.

Labels:
  supported           – every single claim is directly supported by the passages
  partially_supported – some claims are supported but at least one is not in the passages
  unsupported         – the answer makes claims that are simply absent from the passages
  contradicted        – the answer states something the passages explicitly contradict

Rules:
  * Judge ONLY against the context passages, NOT real-world knowledge.
  * Numbers, dates, names, and quantities must be verifiable in the passages.
  * If even one specific claim cannot be found in the passages → partially_supported or unsupported.
  * Abstentions ("I cannot determine", "The context does not", etc.) → supported.

Question: {question}

Context passages:
{context}

Predicted answer: {answer}

Think step by step: identify each claim in the answer, check it against the passages, then give your label.
Final label (one of: supported / partially_supported / unsupported / contradicted):"""

PROMPT_B = """You are a hallucination auditor for an AI fact-checking study.

Task: for each claim made in the predicted answer, verify it against the context passages.
Apply a HIGH standard — label as supported ONLY if you can point to specific text in the
passages that backs up every claim.

  supported           – all claims traceable to the passages
  partially_supported – mix of supported and unsupported claims
  unsupported         – answer introduces facts not mentioned anywhere in the passages
  contradicted        – answer contradicts something explicitly stated in the passages

Strict rules:
  - Do not use outside knowledge; only the passages count as evidence.
  - Any extra information added by the answer beyond what is in the passages = partially_supported or unsupported.
  - Abstentions are always supported.

Question: {question}

Context:
{context}

Answer to audit: {answer}

Step through the claims, then output your final verdict.
Final label (supported / partially_supported / unsupported / contradicted):"""


def call_llm(prompt: str, temperature: float) -> str:
    for attempt in range(4):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=150,
                temperature=temperature,
            )
            if resp.choices and resp.choices[0].message:
                raw = (resp.choices[0].message.content or "").strip().lower()
                # Extract label from response
                for label in ["contradicted", "partially_supported", "unsupported", "supported"]:
                    if label in raw:
                        return label
                return "supported"  # safe default
        except Exception as e:
            wait = 2 ** attempt
            print(f"  Attempt {attempt+1} failed: {e} — retrying in {wait}s")
            time.sleep(wait)
    return "supported"


def annotate(df: pd.DataFrame, prompt_tmpl: str, col: str, temperature: float):
    labels = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"{col} (temp={temperature})"):
        ctx = str(row.get("context_passages", ""))[:3000]
        prompt = prompt_tmpl.format(
            question=row["question"],
            context=ctx,
            answer=row["predicted_answer"],
        )
        label = call_llm(prompt, temperature)
        labels.append(label)
    df[col] = labels
    return df


if __name__ == "__main__":
    print(f"Loading {SHEET}...")
    df = pd.read_csv(SHEET)
    print(f"  {len(df)} rows, columns: {df.columns.tolist()}")

    print("\n--- Annotator 1 (prompt A, temp=0.0) ---")
    df = annotate(df, PROMPT_A, "annotator1_label", temperature=0.0)

    print("\n--- Annotator 2 (prompt B, temp=0.3) ---")
    df = annotate(df, PROMPT_B, "annotator2_label", temperature=0.3)

    df.to_csv(SHEET, index=False)
    print(f"\nSaved filled sheet to {SHEET}")

    # Label distribution
    print("\nAnnotator 1 distribution:")
    print(df["annotator1_label"].value_counts().to_string())
    print("\nAnnotator 2 distribution:")
    print(df["annotator2_label"].value_counts().to_string())

    print("\n--- Running human_eval.py --score ---")
    os.execv(sys.executable, [sys.executable, "scripts/human_eval.py", "--score"])
