"""
QueryComplexityRouter: routes each query to sentence-level or atomic-level NLI
based on predicted complexity.

Design rationale
----------------
Empirical finding from ablation study (HotpotQA, 200Q):
  - Sentence NLI: 22.9% hallucination rate, 2,176ms
  - Atomic NLI:   12.4% hallucination rate, 4,509ms

The gap (10.5pp) is specific to multi-hop questions where a single answer sentence
contains claims that span multiple evidence passages. Sentence-level NLI cannot
verify compound claims from a single passage; atomic decomposition breaks them into
individually verifiable claims.

The router predicts which regime a query falls into and routes accordingly:
  - Simple / single-hop → sentence NLI  (fast, adequate)
  - Complex / multi-hop → atomic NLI    (slower, but needed)

Rule-based features (no training data required):
  1. Multi-hop conjunction keywords
  2. Named entity density
  3. Bridging / comparison patterns
  4. Boolean yes/no questions (nearly always multi-hop on HotpotQA)
  5. Number of distinct question clauses (comma/semicolon splits)

Each feature contributes a score; total > threshold → route to atomic.
"""

import re
from typing import Tuple


# ---------------------------------------------------------------------------
# Keyword lists
# ---------------------------------------------------------------------------

# Strong indicators of compound / multi-hop reasoning
CONJUNCTION_KEYWORDS = {
    "both", "and", "as well as", "along with", "together with",
    "in addition to", "not only", "but also", "either", "neither",
    "each", "respectively", "compared to", "versus", "vs",
}

# Bridging patterns — "who also", "that same", "in the same X"
BRIDGING_PATTERNS = [
    r"\bwho also\b",
    r"\bthat same\b",
    r"\bin the same\b",
    r"\bof the same\b",
    r"\bboth of\b",
    r"\beach of\b",
    r"\ball of\b",
    r"\bwhat (?:film|movie|show|book|song|album|game) (?:also|both|same)\b",
    r"\bwho (?:also|both|same)\b",
]

# Comparison patterns — two entities being compared
COMPARISON_PATTERNS = [
    r"\b(?:older|younger|taller|shorter|larger|smaller|bigger|faster|slower)\b",
    r"\bmore .{1,20} than\b",
    r"\bless .{1,20} than\b",
    r"\bwhich (?:of|one|is|was|were|are|has|have)\b",
    r"\bwhat do .+ have in common\b",
    r"\bwhat (?:is|are|was|were) (?:the )?(?:common|shared|same|similar)\b",
    r"\bhave in common\b",
    r"\bwhat (?:type|kind|sort) of .{1,30} (?:do|does|did) .{1,30} have in common\b",
    r"\bwho is (?:older|younger|taller|shorter|bigger|smaller)\b",
    r"\bwho (?:is|was|were) (?:born|died) (?:first|last|earlier|later)\b",
]

# Simple single-hop patterns — routing away from atomic is safe
SINGLE_HOP_PATTERNS = [
    r"^(?:who|what|when|where|which) (?:is|was|were|has|have|did|does) [^,]+\?$",
    r"^(?:what year|what date|when) (?:did|was|were|is)\b",
    r"^(?:who (?:invented|founded|created|wrote|directed|starred in|played))\b",
]


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

class QueryComplexityRouter:
    """
    Routes a query to 'sentence' or 'atomic' verification granularity.

    Parameters
    ----------
    threshold : float
        Complexity score threshold above which we route to atomic.
        Default 2.0 — empirically chosen; lower = more queries go atomic.
    """

    def __init__(self, threshold: float = 1.5):
        self.threshold = threshold
        self._bridging_re  = [re.compile(p, re.IGNORECASE) for p in BRIDGING_PATTERNS]
        self._compare_re   = [re.compile(p, re.IGNORECASE) for p in COMPARISON_PATTERNS]
        self._single_hop_re = [re.compile(p, re.IGNORECASE) for p in SINGLE_HOP_PATTERNS]

    # ------------------------------------------------------------------
    def classify(self, query: str) -> str:
        """Return 'sentence' or 'atomic'."""
        score, _ = self.score(query)
        return "atomic" if score >= self.threshold else "sentence"

    def score(self, query: str) -> Tuple[float, dict]:
        """Return (total_score, feature_breakdown_dict)."""
        q = query.strip()
        q_lower = q.lower()
        features = {}

        # ------------------------------------------------------------------
        # Feature 1: Boolean yes/no question (+1.5)
        # Nearly all HotpotQA boolean questions are multi-hop.
        # ------------------------------------------------------------------
        is_boolean = bool(re.match(r"^(?:are|is|was|were|do|does|did|has|have|can|could|would|will)\b", q_lower))
        features["boolean"] = 1.5 if is_boolean else 0.0

        # ------------------------------------------------------------------
        # Feature 2: Multi-hop conjunction keywords (+0.5 each, max 2.0)
        # ------------------------------------------------------------------
        tokens = set(re.findall(r"\b\w+\b", q_lower))
        kw_hits = sum(
            1 for kw in CONJUNCTION_KEYWORDS
            if kw in q_lower  # substring check for multi-word phrases
        )
        features["conjunction_keywords"] = min(kw_hits * 0.5, 2.0)

        # ------------------------------------------------------------------
        # Feature 3: Named entity count (+0.4 per entity beyond 1, max 1.6)
        # Proxy via capitalized-word count (avoids spaCy dependency on GPU)
        # ------------------------------------------------------------------
        cap_words = re.findall(r'\b[A-Z][a-z]{1,}(?:\s[A-Z][a-z]{1,})*\b', q)
        # Filter out common question-starting words
        cap_words = [w for w in cap_words if w.lower() not in
                     {"what", "who", "when", "where", "which", "how", "why", "are", "is",
                      "the", "a", "an", "did", "does", "was", "were"}]
        entity_count = len(cap_words)
        features["entity_density"] = min((entity_count - 1) * 0.4, 1.6) if entity_count > 1 else 0.0

        # ------------------------------------------------------------------
        # Feature 4: Bridging patterns (+1.0 each, max 2.0)
        # ------------------------------------------------------------------
        bridge_hits = sum(1 for r in self._bridging_re if r.search(q))
        features["bridging"] = min(bridge_hits * 1.0, 2.0)

        # ------------------------------------------------------------------
        # Feature 5: Comparison patterns (+0.8 each, max 1.6)
        # ------------------------------------------------------------------
        compare_hits = sum(1 for r in self._compare_re if r.search(q_lower))
        features["comparison"] = min(compare_hits * 0.8, 1.6)

        # ------------------------------------------------------------------
        # Feature 6: Multiple clauses / compound sentence (-0.5 if single)
        # Long queries with multiple commas suggest multi-hop chains.
        # ------------------------------------------------------------------
        comma_count = q.count(",")
        features["multi_clause"] = 0.5 if comma_count >= 2 else 0.0

        # ------------------------------------------------------------------
        # Feature 7: Single-hop override (-3.0 if matches simple pattern)
        # Catch definite single-hop questions to avoid wasting atomic budget.
        # ------------------------------------------------------------------
        single_hop_match = any(r.match(q) for r in self._single_hop_re)
        features["single_hop_penalty"] = -3.0 if single_hop_match else 0.0

        total = sum(features.values())
        return total, features

    def explain(self, query: str) -> str:
        """Return a human-readable explanation of the routing decision."""
        score, features = self.score(query)
        decision = "atomic" if score >= self.threshold else "sentence"
        lines = [
            f"Query:    {query}",
            f"Decision: {decision}  (score={score:.2f}, threshold={self.threshold})",
            "Features:",
        ]
        for k, v in features.items():
            if v != 0:
                lines.append(f"  {k:25s} {v:+.2f}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    router = QueryComplexityRouter()

    test_cases = [
        # Expected: atomic (multi-hop)
        ("Were Scott Derrickson and Ed Wood of the same nationality?", "atomic"),
        ("Are both Cypress and Ajuga genera?", "atomic"),
        ("Do The Importance of Being Icelandic and The Five Obstructions belong to different film genres?", "atomic"),
        ("What type of activity does Owner earnings and Warren Buffett have in common?", "atomic"),
        ("Who is older, Annie Morton or Terry Richardson?", "atomic"),
        ("Are Local H and For Against both from the United States?", "atomic"),
        # Expected: sentence (single-hop)
        ("Who invented the telephone?", "sentence"),
        ("What year did World War II end?", "sentence"),
        ("Where is the Eiffel Tower located?", "sentence"),
        ("What is the capital of France?", "sentence"),
    ]

    correct = 0
    for query, expected in test_cases:
        score, _ = router.score(query)
        pred = "atomic" if score >= router.threshold else "sentence"
        ok = "✓" if pred == expected else "✗"
        correct += (pred == expected)
        print(f"{ok} [{pred:8s}] score={score:.1f}  {query[:65]}")

    print(f"\nAccuracy: {correct}/{len(test_cases)} = {correct/len(test_cases):.0%}")
    print()

    # Detailed breakdown on one example
    print(router.explain("Were Scott Derrickson and Ed Wood of the same nationality?"))
