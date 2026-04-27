"""
Week 3: Learned Router — logistic regression and DeBERTa-v3-small fine-tuning.

Replaces the hand-tuned rule-based router with a data-driven one, trained on
auto-labeled data derived from the 1K HotpotQA run.

Label derivation (no human annotation needed):
  label = 1 (route to atomic) if:
      atomic_hall_rate < sentence_hall_rate - delta   (atomic caught something sentence missed)
  label = 0 (route to sentence) otherwise

Three routers trained/compared:
  A. Rule-based (current) — zero training data, 7 regex features
  B. Logistic regression — 7 hand-crafted features, 5-fold CV
  C. DeBERTa-v3-small — learned from text, 5-fold CV

Usage (after scale1k finishes):
    python scripts/train_learned_router.py
    python scripts/train_learned_router.py --delta 0.05 --no-deberta
    python scripts/train_learned_router.py --results-csv results/adaptive_results.csv
"""

import os
import sys
import argparse
import json

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.query_router import QueryComplexityRouter

os.makedirs("results", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)


# ---------------------------------------------------------------------------
# Feature extraction (same 7 features as rule-based router)
# ---------------------------------------------------------------------------

def extract_features(question: str, router: QueryComplexityRouter) -> np.ndarray:
    """Extract the 7 interpretable features used by the rule-based router."""
    import re
    import spacy

    q = question.lower()
    tokens = q.split()

    # 1. Boolean structure (starts with Are/Is/Do/Did/Were/Was/Have/Has/Can)
    boolean_words = {"are", "is", "do", "did", "were", "was", "have", "has", "can"}
    is_boolean = float(tokens[0] in boolean_words) if tokens else 0.0

    # 2. Conjunction count (capped at 2)
    conj_keywords = {"and", "both", "as well as", "also", "same", "respectively"}
    conj_count = float(min(sum(1 for kw in conj_keywords if kw in q), 2))

    # 3. Entity count - 1 (extra entities beyond 1)
    try:
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(question)
        n_ents = len(doc.ents)
    except Exception:
        # fallback: count capitalized words (excluding first word)
        words = question.split()
        n_ents = sum(1 for w in words[1:] if w and w[0].isupper())
    extra_ents = float(max(0, n_ents - 1))

    # 4. Bridging patterns
    bridge_patterns = ["who also", "related to", "same "]
    bri_count = float(sum(1 for p in bridge_patterns if p in q))

    # 5. Comparison patterns
    cmp_patterns = ["older", "younger", "taller", "shorter", "larger", "smaller",
                    "more", "less", "better", "worse", "longer", "higher", "lower",
                    "who is both", "are both", "both"]
    cmp_count = float(sum(1 for p in cmp_patterns if p in q))

    # 6. Multi-clause (>= 4 commas or semicolons)
    is_multi_clause = float((q.count(",") + q.count(";")) >= 4)

    # 7. Single-hop indicator (strong negative signal)
    single_hop_patterns = [
        r"^what is the capital",
        r"^who wrote",
        r"^when was .+ born",
        r"^where is .+ located",
        r"^what year did",
        r"^how many .+ does",
    ]
    is_single_hop = float(any(re.match(p, q) for p in single_hop_patterns))

    return np.array([
        is_boolean, conj_count, extra_ents, bri_count,
        cmp_count, is_multi_clause, is_single_hop
    ])


FEATURE_NAMES = [
    "is_boolean", "conj_count", "extra_ents", "bri_count",
    "cmp_count", "is_multi_clause", "is_single_hop"
]


# ---------------------------------------------------------------------------
# Label derivation from 1K run results
# ---------------------------------------------------------------------------

def derive_labels(results_csv: str, delta: float = 0.05,
                  atomic_csv: str = None) -> pd.DataFrame:
    """
    Derive routing labels per question from scale1K results.

    label = 1 if atomic_hall_rate < sentence_hall_rate - delta (atomic helps)
    label = 0 otherwise

    Args:
        results_csv: main results CSV (must contain "Sentence NLI Only" rows)
        atomic_csv:  optional separate CSV containing "Atomic NLI Only" rows
                     (use when atomic was run separately via --config-names)
    """
    df = pd.read_csv(results_csv)

    sentence_df = df[df["config"] == "Sentence NLI Only"][
        ["question", "hallucination_rate"]
    ].rename(columns={"hallucination_rate": "hall_sentence"})

    # Atomic rows: check main CSV first, then separate atomic CSV
    atomic_source = df
    if "Atomic NLI Only" not in df["config"].values and atomic_csv:
        print(f"  Loading atomic results from separate CSV: {atomic_csv}")
        atomic_source = pd.read_csv(atomic_csv)

    atomic_df = atomic_source[atomic_source["config"] == "Atomic NLI Only"][
        ["question", "hallucination_rate"]
    ].rename(columns={"hallucination_rate": "hall_atomic"})

    if len(atomic_df) == 0:
        raise ValueError(
            "No 'Atomic NLI Only' rows found. Run atomic separately:\n"
            "  python scripts/evaluate_adaptive.py --max-questions 1000 \\\n"
            "    --config-names 'Atomic NLI Only' \\\n"
            "    --output-file results/atomic_only_1k.csv\n"
            "Then pass --atomic-csv results/atomic_only_1k.csv"
        )

    merged = sentence_df.merge(atomic_df, on="question", how="inner")
    merged["label"] = ((merged["hall_atomic"] < merged["hall_sentence"] - delta)
                       ).astype(int)
    merged["hall_diff"] = merged["hall_sentence"] - merged["hall_atomic"]

    label_counts = merged["label"].value_counts()
    print(f"  Label distribution (delta={delta}):")
    print(f"    label=1 (route to atomic): {label_counts.get(1, 0)} "
          f"({label_counts.get(1, 0)/len(merged):.1%})")
    print(f"    label=0 (route to sentence): {label_counts.get(0, 0)} "
          f"({label_counts.get(0, 0)/len(merged):.1%})")

    return merged


# ---------------------------------------------------------------------------
# A. Logistic regression router (5-fold CV)
# ---------------------------------------------------------------------------

def train_logistic_router(df_labels: pd.DataFrame) -> dict:
    """Train logistic regression on 7 hand-crafted features with 5-fold CV."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    router = QueryComplexityRouter()

    print("\nExtracting features for logistic regression...")
    X = np.array([extract_features(q, router) for q in tqdm(df_labels["question"])])
    y = df_labels["label"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fold_results = []
    all_preds = np.zeros(len(y))

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        clf = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)
        clf.fit(X[train_idx], y[train_idx])
        preds = clf.predict(X[val_idx])
        all_preds[val_idx] = preds

        fold_results.append({
            "fold": fold + 1,
            "accuracy": accuracy_score(y[val_idx], preds),
            "precision": precision_score(y[val_idx], preds, zero_division=0),
            "recall": recall_score(y[val_idx], preds, zero_division=0),
            "f1": f1_score(y[val_idx], preds, zero_division=0),
        })

    fold_df = pd.DataFrame(fold_results)
    print("\nLogistic Regression 5-fold CV results:")
    print(fold_df.to_string(index=False, float_format="{:.3f}".format))
    print(f"\nMean ± Std:")
    for col in ["accuracy", "precision", "recall", "f1"]:
        print(f"  {col}: {fold_df[col].mean():.3f} ± {fold_df[col].std():.3f}")

    # Train final model on all data + report feature importance
    final_clf = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)
    final_clf.fit(X, y)

    coef_df = pd.DataFrame({
        "feature": FEATURE_NAMES,
        "coefficient": final_clf.coef_[0],
    }).sort_values("coefficient", key=abs, ascending=False)

    print("\nFeature importance (logistic regression coefficients):")
    print(coef_df.to_string(index=False, float_format="{:.3f}".format))

    # Compare with rule-based router on same data
    rule_preds = np.array([
        1 if router.classify(q) == "atomic" else 0
        for q in df_labels["question"]
    ])
    rule_acc = accuracy_score(y, rule_preds)
    lr_acc = accuracy_score(y, all_preds)
    print(f"\nRule-based router accuracy: {rule_acc:.3f}")
    print(f"Logistic regression CV accuracy: {lr_acc:.3f}")

    # Save results
    fold_df.to_csv("results/lr_router_cv_results.csv", index=False)
    coef_df.to_csv("results/lr_router_features.csv", index=False)

    return {
        "model": final_clf,
        "cv_results": fold_df,
        "feature_importance": coef_df,
        "rule_accuracy": rule_acc,
        "lr_cv_accuracy": lr_acc,
    }


# ---------------------------------------------------------------------------
# B. DeBERTa-v3-small fine-tuned router (5-fold CV)
# ---------------------------------------------------------------------------

def train_deberta_router(df_labels: pd.DataFrame, n_folds: int = 5) -> dict:
    """
    Fine-tune DeBERTa-v3-small on query text → binary routing label.
    5-fold CV. Model checkpoint saved to checkpoints/router_deberta/.
    """
    try:
        import torch
        from torch import nn
        from transformers import (
            AutoTokenizer, AutoModelForSequenceClassification,
            TrainingArguments, Trainer
        )
        from sklearn.model_selection import StratifiedKFold
        from sklearn.metrics import accuracy_score, f1_score
        import datasets as hf_datasets
    except ImportError as e:
        print(f"  ERROR: {e}. Install: pip install transformers datasets torch")
        return {}

    class WeightedTrainer(Trainer):
        """Trainer with class-weighted cross-entropy for imbalanced labels."""
        def __init__(self, pos_weight, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.pos_weight = pos_weight
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            weight = torch.tensor([1.0, self.pos_weight], device=logits.device, dtype=logits.dtype)
            loss = nn.CrossEntropyLoss(weight=weight)(logits, labels)
            return (loss, outputs) if return_outputs else loss

    model_name = "microsoft/deberta-v3-small"
    print(f"\nLoading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

    texts = df_labels["question"].tolist()
    labels = df_labels["label"].tolist()

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(texts, labels)):
        print(f"\n--- Fold {fold+1}/{n_folds} ---")

        train_texts = [texts[i] for i in train_idx]
        train_labels = [labels[i] for i in train_idx]
        val_texts = [texts[i] for i in val_idx]
        val_labels = [labels[i] for i in val_idx]

        def tokenize(batch):
            return tokenizer(batch["text"], truncation=True, padding="max_length",
                             max_length=128)

        train_ds = hf_datasets.Dataset.from_dict(
            {"text": train_texts, "label": train_labels}
        ).map(tokenize, batched=True)
        val_ds = hf_datasets.Dataset.from_dict(
            {"text": val_texts, "label": val_labels}
        ).map(tokenize, batched=True)

        train_ds = train_ds.remove_columns(["text"])
        val_ds = val_ds.remove_columns(["text"])
        train_ds.set_format("torch")
        val_ds.set_format("torch")

        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=2, ignore_mismatched_sizes=True
        )

        # Count label imbalance for class weights
        n_pos = sum(train_labels)
        n_neg = len(train_labels) - n_pos
        pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            return {
                "accuracy": accuracy_score(labels, preds),
                "f1": f1_score(labels, preds, zero_division=0),
            }

        training_args = TrainingArguments(
            output_dir=f"checkpoints/router_deberta_fold{fold}",
            num_train_epochs=10,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            learning_rate=5e-6,
            weight_decay=0.01,
            warmup_ratio=0.15,
            max_grad_norm=1.0,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            seed=42,
            report_to="none",
            fp16=False,
            bf16=True,
            logging_steps=10,
        )

        trainer = WeightedTrainer(
            pos_weight=pos_weight,
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=compute_metrics,
        )

        trainer.train()
        eval_result = trainer.evaluate()
        fold_results.append({
            "fold": fold + 1,
            "accuracy": eval_result.get("eval_accuracy", 0),
            "f1": eval_result.get("eval_f1", 0),
        })

        # Save best fold model (fold 0 only to save disk)
        if fold == 0:
            trainer.save_model("checkpoints/router_deberta")
            tokenizer.save_pretrained("checkpoints/router_deberta")
            print("  Saved best fold-0 model to checkpoints/router_deberta/")

    fold_df = pd.DataFrame(fold_results)
    print("\nDeBERTa-v3-small 5-fold CV results:")
    print(fold_df.to_string(index=False, float_format="{:.3f}".format))
    print(f"\nMean ± Std:")
    for col in ["accuracy", "f1"]:
        print(f"  {col}: {fold_df[col].mean():.3f} ± {fold_df[col].std():.3f}")

    fold_df.to_csv("results/deberta_router_cv_results.csv", index=False)
    return {"cv_results": fold_df}


# ---------------------------------------------------------------------------
# C. θ sensitivity curve
# ---------------------------------------------------------------------------

def analyze_theta_sensitivity(results_csv: str) -> None:
    """
    Grid search over router threshold θ on the 1K results.
    Shows that the Pareto improvement is robust across a range of thresholds.
    Saves: results/theta_sensitivity.csv
    """
    router = QueryComplexityRouter()
    df = pd.read_csv(results_csv)

    sentence_df = df[df["config"] == "Sentence NLI Only"].set_index("question")
    atomic_df = df[df["config"] == "Atomic NLI Only"].set_index("question")

    questions = list(sentence_df.index.intersection(atomic_df.index))
    if not questions:
        print("  Cannot run theta sensitivity: need both Sentence and Atomic configs in CSV")
        return

    print(f"\nθ sensitivity analysis on {len(questions)} questions...")
    thetas = np.arange(0.5, 3.25, 0.25)
    rows = []

    for theta in thetas:
        routing = {q: "atomic" if router.score(q)[0] >= theta else "sentence"
                   for q in questions}

        total_hall = 0.0
        total_latency = 0.0
        for q in questions:
            if routing[q] == "atomic":
                total_hall += atomic_df.loc[q, "hallucination_rate"]
                total_latency += atomic_df.loc[q, "latency_ms"]
            else:
                total_hall += sentence_df.loc[q, "hallucination_rate"]
                total_latency += sentence_df.loc[q, "latency_ms"]

        n = len(questions)
        pct_atomic = sum(1 for v in routing.values() if v == "atomic") / n
        rows.append({
            "theta": round(theta, 2),
            "pct_atomic": pct_atomic,
            "hallucination_rate": total_hall / n,
            "avg_latency_ms": total_latency / n,
        })

    theta_df = pd.DataFrame(rows)
    theta_df.to_csv("results/theta_sensitivity.csv", index=False)
    print(theta_df.to_string(index=False, float_format="{:.3f}".format))
    print(f"\nSaved to results/theta_sensitivity.csv")
    print("(Use scripts/plot_pareto.py to visualize)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-csv", default="results/adaptive_results.csv",
                        help="Path to scale1K results CSV (must contain Sentence NLI Only rows)")
    parser.add_argument("--atomic-csv", default=None,
                        help="Separate CSV for Atomic NLI Only results if run independently "
                             "(e.g. results/atomic_only_1k.csv). Used when scale1k ran without atomic.")
    parser.add_argument("--delta", type=float, default=0.05,
                        help="Threshold for 'atomic helped' label (default 0.05)")
    parser.add_argument("--no-deberta", action="store_true",
                        help="Skip DeBERTa fine-tuning (faster, logistic regression only)")
    parser.add_argument("--theta-only", action="store_true",
                        help="Only run θ sensitivity analysis (no model training)")
    args = parser.parse_args()

    if not os.path.exists(args.results_csv):
        print(f"ERROR: {args.results_csv} not found.")
        print("Run evaluate_adaptive.py --max-questions 1000 first (scale1k must complete).")
        return

    if args.theta_only:
        analyze_theta_sensitivity(args.results_csv)
        return

    print(f"Deriving labels from {args.results_csv} (delta={args.delta})...")
    df_labels = derive_labels(args.results_csv, delta=args.delta,
                              atomic_csv=args.atomic_csv)
    df_labels.to_csv("results/router_labels.csv", index=False)
    print(f"  Labels saved to results/router_labels.csv")

    # A. Logistic regression
    print("\n" + "=" * 60)
    print("A. Logistic Regression Router (7 hand-crafted features)")
    print("=" * 60)
    train_logistic_router(df_labels)

    # B. DeBERTa fine-tuning
    if not args.no_deberta:
        print("\n" + "=" * 60)
        print("B. DeBERTa-v3-small Fine-tuned Router")
        print("=" * 60)
        train_deberta_router(df_labels)

    # C. θ sensitivity
    print("\n" + "=" * 60)
    print("C. θ Threshold Sensitivity Curve")
    print("=" * 60)
    analyze_theta_sensitivity(args.results_csv)

    print("\nAll done. Results in results/:")
    print("  lr_router_cv_results.csv, lr_router_features.csv")
    print("  deberta_router_cv_results.csv")
    print("  theta_sensitivity.csv")
    print("  router_labels.csv")


if __name__ == "__main__":
    main()
