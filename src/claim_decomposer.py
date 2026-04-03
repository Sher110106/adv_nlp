import os
import json
import re
import nltk
from openai import AzureOpenAI
from dotenv import load_dotenv

nltk.download('punkt_tab', quiet=True)
nltk.download('punkt', quiet=True)

load_dotenv()

MODEL_NAME = "gpt-4o-mini"

client = AzureOpenAI(
    azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT", "https://sherpartap1101-5077-resource.cognitiveservices.azure.com/"),
    api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
    api_version="2025-01-01-preview",
)

DECOMPOSE_PROMPT = """Break the following answer into atomic, self-contained factual claims.
Each claim should assert exactly one fact and be independently verifiable.

Question: {query}
Answer: {answer}

Rules:
- Each claim must be a complete standalone statement
- Do not add information not present in the answer
- Resolve pronouns (replace "it", "they", "he", "she" with actual subjects)
- If the answer is very short (1-2 sentences), return it as a single claim

Return ONLY a JSON array of strings, no explanation:
["claim 1", "claim 2", ...]"""


class ClaimDecomposer:
    def __init__(self, model: str = MODEL_NAME):
        self.model = model

    def decompose(self, answer: str, query: str = "") -> list:
        """
        Breaks an answer into atomic, self-contained factual claims using an LLM.

        Falls back to nltk sentence tokenization if JSON parsing fails.

        Returns:
            list of atomic claim strings
        """
        if not answer or not answer.strip():
            return []

        prompt = DECOMPOSE_PROMPT.format(query=query, answer=answer)

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
                temperature=0.0,
            )

            if not response.choices or response.choices[0].message.content is None:
                return nltk.sent_tokenize(answer)

            raw = response.choices[0].message.content.strip()

            # Try direct JSON parse
            try:
                claims = json.loads(raw)
                if isinstance(claims, list) and all(isinstance(c, str) for c in claims):
                    return [c.strip() for c in claims if c.strip()]
            except json.JSONDecodeError:
                pass

            # Try to extract JSON array from text
            json_match = re.search(r'\[.*?\]', raw, re.DOTALL)
            if json_match:
                try:
                    claims = json.loads(json_match.group())
                    if isinstance(claims, list) and all(isinstance(c, str) for c in claims):
                        return [c.strip() for c in claims if c.strip()]
                except json.JSONDecodeError:
                    pass

            # Fallback to sentence tokenization
            return nltk.sent_tokenize(answer)

        except Exception as e:
            print(f"ClaimDecomposer.decompose error: {e}")
            return nltk.sent_tokenize(answer)
