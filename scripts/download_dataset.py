import json
import os

def create_synthetic_datasets():
    print("Creating synthetic QA dataset and Wiki passages to unblock pipeline testing...")
    os.makedirs("data", exist_ok=True)
    
    questions = [
        {"question": "Who invented the telephone?", "ground_truth_answer": "Alexander Graham Bell"},
        {"question": "What is the capital of France?", "ground_truth_answer": "Paris"},
        {"question": "Who painted the Mona Lisa?", "ground_truth_answer": "Leonardo da Vinci"},
        {"question": "What planet is known as the Red Planet?", "ground_truth_answer": "Mars"},
        {"question": "What is the largest mammal?", "ground_truth_answer": "Blue Whale"}
    ]
    
    for i in range(5, 50):
        questions.append({
            "question": f"Synthetic Question {i}?",
            "ground_truth_answer": f"Synthetic Answer {i}"
        })
        
    with open("data/questions.json", "w") as f:
        json.dump(questions, f, indent=2)
    print(f"Saved {len(questions)} questions to data/questions.json")
    
    passages = []
    
    for i, q in enumerate(questions):
        passages.append({
            "id": f"doc_{i}",
            "text": f"This document contains information regarding the question '{q['question']}'. The answer is known to be {q['ground_truth_answer']} according to modern historical documents and wikipedia entries."
        })
        
    for i in range(len(questions), 1000):
        passages.append({
            "id": f"doc_{i}",
            "text": f"This is a synthetic noise document {i} that does not contain the answer to any specific question, but serves as a distractor for the FAISS index."
        })
        
    with open("data/wiki_passages.json", "w") as f:
        json.dump(passages, f, indent=2)
    print(f"Saved {len(passages)} passages to data/wiki_passages.json")

if __name__ == "__main__":
    create_synthetic_datasets()
