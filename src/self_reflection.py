import os
import json
from openai import AzureOpenAI
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = "gpt-4o-mini"

client = AzureOpenAI(
    azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT", "https://sherpartap1101-5077-resource.cognitiveservices.azure.com/"),
    api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
    api_version="2025-01-01-preview",
)

EVIDENCE_CHECK_PROMPT = """You are evaluating whether retrieved context is sufficient to answer a question.

Question: {query}

Retrieved Context:
{context}

Assessment instructions:
- PROCEED: Context directly contains evidence to answer the question
- RETRIEVE_MORE: Context is partially relevant but incomplete
- ABSTAIN: Context does not contain relevant evidence

Reply in this exact JSON format:
{{"decision": "PROCEED|RETRIEVE_MORE|ABSTAIN", "confidence": "high|medium|low", "reason": "brief explanation"}}"""


class SelfReflector:
    def __init__(self, model: str = MODEL_NAME):
        self.model = model

    def assess(self, query: str, context_chunks: list) -> dict:
        """
        Assess whether retrieved context is sufficient to answer the query.

        Returns:
            dict with keys:
                "decision": "PROCEED" | "RETRIEVE_MORE" | "ABSTAIN"
                "confidence": "high" | "medium" | "low"
                "reason": str
        """
        default_result = {
            "decision": "PROCEED",
            "confidence": "medium",
            "reason": "Defaulting to PROCEED due to assessment error.",
        }

        context = "\n\n".join(context_chunks) if context_chunks else "(no context retrieved)"
        prompt = EVIDENCE_CHECK_PROMPT.format(query=query, context=context)

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
                temperature=0.0,
            )

            if not response.choices or response.choices[0].message.content is None:
                return default_result

            raw = response.choices[0].message.content.strip()

            # Try to extract JSON from the response
            try:
                result = json.loads(raw)
            except json.JSONDecodeError:
                # Try to find JSON block within the text
                import re
                json_match = re.search(r'\{.*?\}', raw, re.DOTALL)
                if json_match:
                    try:
                        result = json.loads(json_match.group())
                    except json.JSONDecodeError:
                        return default_result
                else:
                    return default_result

            # Validate and normalize fields
            decision = result.get("decision", "PROCEED").upper()
            if decision not in ("PROCEED", "RETRIEVE_MORE", "ABSTAIN"):
                decision = "PROCEED"

            confidence = result.get("confidence", "medium").lower()
            if confidence not in ("high", "medium", "low"):
                confidence = "medium"

            reason = str(result.get("reason", ""))

            return {
                "decision": decision,
                "confidence": confidence,
                "reason": reason,
            }

        except Exception as e:
            print(f"SelfReflector.assess error: {e}")
            return default_result
