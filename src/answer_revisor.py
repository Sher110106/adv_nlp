import os
from openai import AzureOpenAI
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = "gpt-4o-mini"

client = AzureOpenAI(
    azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT", "https://sherpartap1101-5077-resource.cognitiveservices.azure.com/"),
    api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
    api_version="2025-01-01-preview",
)

ABSTAIN_MSG = (
    "Based on the available evidence, I cannot provide a fully supported answer to this question."
)

REGENERATE_PROMPT = """You must answer the following question using ONLY the provided context.
Do not include any information not explicitly stated in the context.

Context:
{context}

Question: {query}

Note: The following claims from a previous answer were flagged as unsupported or contradicted:
{flagged_claims}

Please provide a revised answer that avoids these unsupported claims and relies strictly on the context.

Answer:"""


class AnswerRevisor:
    def __init__(
        self,
        model: str = MODEL_NAME,
        contradiction_threshold: float = 0.3,
        unsupported_threshold: float = 0.5,
    ):
        self.model = model
        self.contradiction_threshold = contradiction_threshold
        self.unsupported_threshold = unsupported_threshold

    def decide_action(self, detection_results: list, policy: str = "contradiction_aware") -> str:
        """
        Decide what action to take based on detection results.

        Policies:
          - "always_revise": REVISE if any flagged, else PASS
          - "threshold_abstain": ABSTAIN if >50% flagged, REVISE if any flagged, PASS otherwise
          - "contradiction_aware": novel policy based on contradiction rate and flagged rate

        Returns: "PASS" | "REVISE" | "ABSTAIN"
        """
        if not detection_results:
            return "PASS"

        n_total = len(detection_results)
        n_flagged = sum(
            1 for r in detection_results
            if r.get("label") in ("unsupported", "contradicted")
        )
        n_contradicted = sum(
            1 for r in detection_results
            if r.get("label") == "contradicted"
        )

        flagged_rate = n_flagged / n_total
        contradiction_rate = n_contradicted / n_total

        if policy == "always_revise":
            return "REVISE" if n_flagged > 0 else "PASS"

        elif policy == "threshold_abstain":
            if flagged_rate > 0.5:
                return "ABSTAIN"
            elif n_flagged > 0:
                return "REVISE"
            else:
                return "PASS"

        elif policy == "contradiction_aware":
            if contradiction_rate > self.contradiction_threshold or flagged_rate > self.unsupported_threshold:
                return "ABSTAIN"
            elif 0 < flagged_rate <= self.unsupported_threshold and contradiction_rate <= self.contradiction_threshold:
                return "REVISE"
            else:
                return "PASS"

        else:
            # Unknown policy — default to always_revise logic
            return "REVISE" if n_flagged > 0 else "PASS"

    def revise_remove(self, answer: str, detection_results: list) -> str:
        """
        Remove all "contradicted" and "unsupported" sentences from the answer.

        If nothing remains after removal, returns ABSTAIN_MSG.
        If any sentences were removed, appends a note.
        """
        if not detection_results:
            return answer

        flagged_texts = {
            r["text"]
            for r in detection_results
            if r.get("label") in ("contradicted", "unsupported")
        }

        kept = [
            r["text"]
            for r in detection_results
            if r.get("label") == "supported"
        ]

        if not kept:
            return ABSTAIN_MSG

        revised = " ".join(kept)

        if flagged_texts:
            revised += " (Note: some claims were removed due to insufficient evidence.)"

        return revised

    def revise_regenerate(self, query: str, context_chunks: list, flagged_claims: list) -> str:
        """
        Re-prompt the LLM with the original context but note the flagged claims,
        asking it to produce a revised answer that avoids unsupported content.
        """
        context = "\n\n".join(context_chunks) if context_chunks else "(no context)"
        flagged_str = "\n".join(f"- {c}" for c in flagged_claims) if flagged_claims else "(none)"

        prompt = REGENERATE_PROMPT.format(
            context=context,
            query=query,
            flagged_claims=flagged_str,
        )

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
                temperature=0.0,
            )

            if not response.choices or response.choices[0].message.content is None:
                return ABSTAIN_MSG

            return response.choices[0].message.content.strip()

        except Exception as e:
            print(f"AnswerRevisor.revise_regenerate error: {e}")
            return ABSTAIN_MSG
