import json
import pandas as pd
from tqdm import tqdm
import os
import sys

# Add src to python path to import modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.rag_pipeline import run_rag
from src.evaluate import compute_exact_match, compute_f1

def run_experiment():
    print("Loading test questions...")
    try:
        with open("data/questions.json", "r") as f:
            questions = json.load(f)
    except FileNotFoundError:
        print("Error: data/questions.json not found. Run download script first.")
        return

    results = []
    
    print(f"Running baseline RAG evaluation on {len(questions)} questions...")
    for q in tqdm(questions):
        question = q["question"]
        ground_truth = q["ground_truth_answer"]
        
        predicted_answer, retrieved_contexts = run_rag(question)
        
        em = compute_exact_match(predicted_answer, ground_truth)
        f1 = compute_f1(predicted_answer, ground_truth)
        
        results.append({
            "question": question,
            "ground_truth": ground_truth,
            "predicted_answer": predicted_answer,
            "EM": em,
            "F1": f1
        })
        
    df = pd.DataFrame(results)
    
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/results.csv", index=False)
    print("Saved detailed results to results/results.csv")
    
    avg_em = df["EM"].mean()
    avg_f1 = df["F1"].mean()
    
    summary = (
        "Baseline RAG Results\n"
        f"EM: {avg_em:.2f}\n"
        f"F1: {avg_f1:.2f}\n\n"
        "| System       | EM    | F1    |\n"
        "| ------------ | ----- | ----- |\n"
        f"| Baseline RAG | {avg_em:.2f}  | {avg_f1:.2f}  |\n"
    )
    
    with open("results/summary.txt", "w") as f:
        f.write(summary)
        
    print("\n" + summary)
    print("Saved summary to results/summary.txt")

if __name__ == "__main__":
    run_experiment()
