import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import os

def build_vector_db():
    print("Loading embedding model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    print("Loading passages...")
    with open("data/wiki_passages.json", "r") as f:
        passages = json.load(f)
        
    texts = [p["text"] for p in passages]
    ids = [p["id"] for p in passages]
    
    print(f"Encoding {len(texts)} passages...")
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    
    print("Building FAISS index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    
    faiss.write_index(index, "data/faiss_index.bin")
    print("Saved FAISS index to data/faiss_index.bin")
    
    mapping = {i: {"id": ids[i], "text": texts[i]} for i in range(len(passages))}
    with open("data/passage_mapping.json", "w") as f:
        json.dump(mapping, f, indent=2)
    print("Saved mapping to data/passage_mapping.json")

if __name__ == "__main__":
    build_vector_db()
