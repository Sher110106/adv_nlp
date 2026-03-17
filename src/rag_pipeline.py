import os
from openai import AzureOpenAI
from sentence_transformers import SentenceTransformer
import faiss
import json
from dotenv import load_dotenv

load_dotenv()

client = AzureOpenAI(
    azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT", "https://sherpartap1101-5077-resource.cognitiveservices.azure.com/"),
    api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
    api_version="2025-01-01-preview",
)

class RAGPipeline:
    def __init__(self, generator_model: str = "gpt-4o-mini"):
        self.generator_model = generator_model
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = faiss.read_index("data/faiss_index.bin")
        with open("data/passage_mapping.json", "r") as f:
            self.mapping = json.load(f)
            
    def retrieve(self, query, top_k=5):
        q_emb = self.embedder.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(q_emb, top_k)
        
        passages = []
        for idx in indices[0]:
            if str(idx) in self.mapping:
                passages.append(self.mapping[str(idx)]['text'])
        return passages
        
    def generate(self, query, passages):
        context = "\n".join(passages)
        prompt = f"Answer the following question using the provided context.\n\nContext:\n{context}\n\nQuestion:\n{query}\n\nAnswer:\n"
        

        try:
            response = client.chat.completions.create(
                model=self.generator_model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                max_tokens=150,
                temperature=0.0
            )
            
            if not response.choices or response.choices[0].message.content is None:
                return "Error: Empty response from model"
                
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Exception calling OpenRouter: {e}")
            return f"Error: {e}"
            
    def run_rag(self, query):
        passages = self.retrieve(query)
        answer = self.generate(query, passages)
        return answer, passages

# Singleton instance
rag = None

def run_rag(query):
    global rag
    if rag is None:
        rag = RAGPipeline()
    return rag.run_rag(query)
