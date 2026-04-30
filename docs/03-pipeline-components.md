# 03 - Pipeline Components Deep Dive

This document provides detailed explanations of each component in the AdaptRAG pipeline.

---

## Pipeline Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         ADAPTRAG PIPELINE                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────┐   ┌──────────────┐   ┌─────────────┐   ┌──────────────┐   │
│  │ 1. Retrieve │──▶│ 2. Reflect   │──▶│ 3. Generate │──▶│ 4. Route/NLI │   │
│  └─────────────┘   └──────────────┘   └─────────────┘   └──────────────┘   │
│                                                                             │
│  ┌─────────────┐   ┌─────────────┐                                        │
│  │ 5. Revise   │──▶│ 6. Output   │                                        │
│  └─────────────┘   └─────────────┘                                        │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Component 1: Base RAG Pipeline (`src/rag_pipeline.py`)

### Purpose
Foundation retrieval and generation system used by all other components.

### Architecture

```python
class RAGPipeline:
    def __init__(self, generator_model: str = "gpt-4o-mini"):
        self.generator_model = generator_model
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = faiss.read_index("data/faiss_index.bin")
        self.mapping = json.load("data/passage_mapping.json")
```

### Key Methods

#### `retrieve(query, top_k=5)`
```python
def retrieve(self, query, top_k=5):
    # 1. Encode query
    q_emb = self.embedder.encode([query])
    
    # 2. Search FAISS index
    distances, indices = self.index.search(q_emb, top_k)
    
    # 3. Map indices to passage texts
    passages = [self.mapping[str(idx)]['text'] for idx in indices[0]]
    return passages
```

**Latency**: <100ms for top-5 retrieval

#### `generate(query, passages)`
```python
def generate(self, query, passages):
    context = "\n".join(passages)
    prompt = f"""Answer the following question using the provided context.

Context:
{context}

Question:
{query}

Answer:"""
    
    response = client.chat.completions.create(
        model=self.generator_model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=150,
        temperature=0.0
    )
    return response.choices[0].message.content.strip()
```

**Latency**: ~928ms (GPT-4o-mini)

### Data Files

| File | Purpose | Format |
|------|---------|--------|
| `data/faiss_index.bin` | FAISS index for fast similarity search | Binary |
| `data/passage_mapping.json` | Maps FAISS indices to passage texts | JSON |
| `data/wiki_passages.json` | Source passages | JSON |

---

## Component 2: Self-Reflection (`src/self_reflection.py`)

### Purpose
Assess whether retrieved context is sufficient to answer the query before generation.

### Architecture

```python
class SelfReflector:
    def __init__(self, model: str = "gpt-4o-mini")
    
    def assess(self, query: str, context_chunks: list) -> dict:
        # Returns: {"decision": "PROCEED|RETRIEVE_MORE|ABSTAIN", 
        #           "confidence": "high|medium|low",
        #           "reason": str}
```

### Prompt Design

```python
EVIDENCE_CHECK_PROMPT = """You are evaluating whether retrieved context is sufficient to answer a question.

Question: {query}

Retrieved Context:
{context}

Assessment instructions:
- PROCEED: Context directly contains evidence to answer the question
- RETRIEVE_MORE: Context is partially relevant but incomplete
- ABSTAIN: Context does not contain relevant evidence

Reply in this exact JSON format:
{"decision": "PROCEED|RETRIEVE_MORE|ABSTAIN", "confidence": "high|medium|low", "reason": "brief explanation"}"""
```

### Decision Logic

| Decision | Action | Use Case |
|----------|--------|----------|
| **PROCEED** | Generate answer | Context is sufficient |
| **RETRIEVE_MORE** | Get 3 more passages | Context is partial |
| **ABSTAIN** | Return ABSTAIN_MSG | Context is irrelevant |

### Latency
- ~4ms mean (single GPT-4o-mini call)
- Adds minimal overhead when enabled

### When It Helps
- Detects retrieval failures (returned passages don't match query)
- Prevents hallucinations from garbage context
- On HotpotQA: triggers on 4.5% of questions (PROCEED on 95.5%)

---

## Component 3: Query Complexity Router (`src/query_router.py`)

### Purpose
The core innovation — route queries to appropriate verification granularity.

### Architecture

```python
class QueryComplexityRouter:
    def __init__(self, threshold: float = 1.5)
    
    def classify(self, query: str) -> str:
        # Returns: "sentence" or "atomic"
    
    def score(self, query: str) -> Tuple[float, dict]:
        # Returns: (total_score, feature_breakdown)
    
    def explain(self, query: str) -> str:
        # Returns: Human-readable explanation
```

### Feature Detection Patterns

#### 1. Boolean Indicator (+1.5)
```python
is_boolean = bool(re.match(
    r"^(?:are|is|was|were|do|does|did|has|have|can|could|would|will)\b", 
    q_lower
))
```

Examples: "Are both X and Y...?", "Is Z a director?"

#### 2. Conjunction Keywords (+0.5 each, max 2.0)
```python
CONJUNCTION_KEYWORDS = {
    "both", "and", "as well as", "along with", "together with",
    "in addition to", "not only", "but also", "either", "neither",
    "each", "respectively", "compared to", "versus", "vs",
}
```

#### 3. Entity Density (+0.4 per entity beyond 1st, max 1.6)
```python
cap_words = re.findall(r'\b[A-Z][a-z]{1,}(?:\s[A-Z][a-z]{1,})*\b', q)
cap_words = [w for w in cap_words if w.lower() not in {
    "what", "who", "when", "where", "which", "how", "are", "is", "the"
}]
entity_count = len(cap_words)
```

Uses capitalized words as proxy for named entities (avoids heavy spaCy dependency).

#### 4. Bridging Patterns (+1.0 each, max 2.0)
```python
BRIDGING_PATTERNS = [
    r"\bwho also\b",
    r"\bthat same\b", 
    r"\bin the same\b",
    r"\bof the same\b",
    r"\bwhat (?:film|movie|show) (?:also|both|same)\b",
]
```

Examples: "What film starring X also won an Oscar?"

#### 5. Comparison Patterns (+0.8 each, max 1.6)
```python
COMPARISON_PATTERNS = [
    r"\b(?:older|younger|taller|shorter|larger|smaller)\b",
    r"\bmore .{1,20} than\b",
    r"\bless .{1,20} than\b",
    r"\bwho is (?:older|younger)\b",
    r"\bhave in common\b",
]
```

Examples: "Who is older, X or Y?", "What do X and Y have in common?"

#### 6. Multi-Clause (+0.5)
```python
comma_count = q.count(",")
multi_clause = 0.5 if comma_count >= 2 else 0.0
```

Complex queries with many sub-clauses suggest multi-hop reasoning.

#### 7. Single-Hop Penalty (-3.0)
```python
SINGLE_HOP_PATTERNS = [
    r"^(?:who|what|when|where|which) (?:is|was|were|has|have|did|does) [^,]+\?$",
    r"^(?:what year|what date|when) (?:did|was|were|is)\b",
    r"^(?:who (?:invented|founded|created|wrote|directed))\b",
]
```

Examples: "What is the capital of France?", "Who invented the telephone?"

### Scoring Formula

```python
score = 1.5 * boolean + 0.5 * min(conjunctions, 2) + 0.4 * max(0, entities - 1) 
      + 1.0 * bridging + 0.8 * comparisons + 0.5 * multi_clause - 3.0 * single_hop

route = "atomic" if score >= 1.5 else "sentence"
```

### Example Routing

```python
router = QueryComplexityRouter()

# Example 1: Comparison question
query = "Were Scott Derrickson and Ed Wood of the same nationality?"
score, features = router.score(query)
# score = 4.5 (boolean:1.5 + conjunction:0.5 + entity:0.8 + bridging:1.0 + comparison:0.8)
# route → "atomic" ✓

# Example 2: Simple question
query = "Who invented the telephone?"
score, features = router.score(query)
# score = -3.0 (single-hop penalty only)
# route → "sentence" ✓
```

### Self-Test Results

```
✓ [atomic  ] score=4.5  Were Scott Derrickson and Ed Wood of the same nationality?
✓ [atomic  ] score=3.3  Are both Cypress and Ajuga genera?
✓ [atomic  ] score=4.5  Do The Importance of Being Icelandic and The Five Obstructions belong...
✓ [atomic  ] score=3.3  Who is older, Annie Morton or Terry Richardson?
✓ [atomic  ] score=4.5  Are Local H and For Against both from the United States?
✓ [sentence] score=-3.0 Who invented the telephone?
✓ [sentence] score=-3.0 What year did World War II end?
✓ [sentence] score=-3.0 Where is the Eiffel Tower located?
✓ [sentence] score=-3.0 What is the capital of France?

Accuracy: 9/9 = 100%
```

---

## Component 4: Hallucination Detector (`src/hallucination_detector.py`)

### Purpose
NLI-based verification at sentence or atomic level.

### Architecture

```python
class NLIHallucinationDetector:
    def __init__(self, device=None, use_ensemble=True)
    
    def detect_sentence_level(self, answer, context_chunks, query="") -> list
    def detect_atomic_level(self, claims, context_chunks, query="") -> list
    def compute_hallucination_metrics(self, detection_results) -> dict
```

### Model Loading

```python
# Primary: Cross-encoder DeBERTa
self.cross_encoder = CrossEncoder(
    "cross-encoder/nli-deberta-v3-base",
    num_labels=3,
    device=device
)

# Secondary: RoBERTa-large-MNLI (for ensemble)
self.roberta_tokenizer = AutoTokenizer.from_pretrained("roberta-large-mnli")
self.roberta_model = AutoModelForSequenceClassification.from_pretrained(
    "roberta-large-mnli"
).to(device)
```

### NLI Inference

#### Cross-Encoder Scoring
```python
def _run_cross_encoder(self, premise: str, hypothesis: str) -> dict:
    raw = self.cross_encoder.predict([(premise, hypothesis)])
    scores = softmax(raw[0])
    
    # Label order: 0=contradiction, 1=entailment, 2=neutral
    return {
        "contradiction": scores[0],
        "entailment": scores[1], 
        "neutral": scores[2]
    }
```

#### RoBERTa Scoring
```python
def _run_roberta(self, premise: str, hypothesis: str) -> dict:
    inputs = self.roberta_tokenizer(
        premise, hypothesis,
        truncation=True, max_length=512,
        return_tensors="pt"
    ).to(device)
    
    with torch.no_grad():
        logits = self.roberta_model(**inputs).logits[0].cpu().numpy()
    
    scores = softmax(logits)
    
    # Label order: 0=CONTRADICTION, 1=NEUTRAL, 2=ENTAILMENT
    return {
        "contradiction": scores[0],
        "neutral": scores[1],
        "entailment": scores[2]
    }
```

#### Ensemble Scoring
```python
def _ensemble_scores(self, premise, hypothesis):
    cross_scores = self._run_cross_encoder(premise, hypothesis)
    roberta_scores = self._run_roberta(premise, hypothesis)
    
    return {
        "entailment": (cross_scores["entailment"] + roberta_scores["entailment"]) / 2,
        "contradiction": (cross_scores["contradiction"] + roberta_scores["contradiction"]) / 2,
        "neutral": (cross_scores["neutral"] + roberta_scores["neutral"]) / 2,
    }
```

### Sentence-Level Detection

```python
def detect_sentence_level(self, answer, context_chunks, query=""):
    sentences = nltk.sent_tokenize(answer)
    use_per_passage = len(context_chunks) > 3
    
    results = []
    for sent in sentences:
        # Ensure it's a verifiable proposition
        hypothesis = self._make_proposition(sent, query)
        
        if use_per_passage:
            # Check against each passage individually
            scores = self._best_scores_across_passages(
                context_chunks, hypothesis, query
            )
        else:
            premise = self._build_premise(query, context_chunks)
            scores = self._ensemble_scores(premise, hypothesis)
        
        label = self._classify(scores)
        results.append({
            "text": sent,
            "label": label,
            "scores": scores,
            "granularity": "sentence"
        })
    
    return results
```

### Per-Passage Scoring (Critical for Multi-Hop)

```python
def _best_scores_across_passages(self, context_chunks, hypothesis, query=""):
    """
    Score hypothesis against each passage individually.
    Returns best (most entailed) scores across all passages.
    """
    best_entailment = -1.0
    best_scores = {"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0}
    
    for chunk in context_chunks:
        premise = f"Question: {query}\nContext: {chunk}"
        scores = self._ensemble_scores(premise, hypothesis)
        
        if scores["entailment"] > best_entailment:
            best_entailment = scores["entailment"]
            best_scores = scores
    
    return best_scores
```

**Why this matters**: HotpotQA has 10 passages (~2000 tokens). NLI models truncate at 512 tokens. Per-passage scoring ensures gold paragraphs aren't lost in truncation.

### Classification Thresholds

```python
def _classify(self, scores: dict) -> str:
    if scores["contradiction"] >= 0.5:
        return "contradicted"
    if scores["entailment"] >= 0.5:
        return "supported"
    return "unsupported"
```

### Proposition Wrapping

Short answers like "Alexander Graham Bell" aren't propositions and confuse NLI models:

```python
def _make_proposition(self, text: str, query: str) -> str:
    words = text.split()
    
    # Check for verb-like words
    has_verb = any(w.lower() in ("is", "are", "was", "were", "invented", "founded")
                   for w in words)
    
    # If short (<5 tokens) and no verb, wrap it
    if len(words) < 5 and not has_verb:
        return f"The answer to the question is: {text}"
    
    return text
```

### Metrics Computation

```python
def compute_hallucination_metrics(self, detection_results):
    n_claims = len(detection_results)
    n_supported = sum(1 for r in detection_results if r["label"] == "supported")
    n_contradicted = sum(1 for r in detection_results if r["label"] == "contradicted")
    n_unsupported = sum(1 for r in detection_results if r["label"] == "unsupported")
    
    return {
        "hallucination_rate": (n_contradicted + n_unsupported) / n_claims,
        "support_rate": n_supported / n_claims,
        "contradiction_rate": n_contradicted / n_claims,
        "unsupported_rate": n_unsupported / n_claims,
        "n_claims": n_claims,
        "n_supported": n_supported,
        "n_contradicted": n_contradicted,
        "n_unsupported": n_unsupported,
    }
```

---

## Component 5: Claim Decomposer (`src/claim_decomposer.py`)

### Purpose
Break answers into atomic, self-contained factual claims.

### Architecture

```python
class ClaimDecomposer:
    def __init__(self, model: str = "gpt-4o-mini")
    
    def decompose(self, answer: str, query: str = "") -> list:
        # Returns: List of atomic claim strings
```

### Prompt Design

```python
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
```

### Decomposition Logic

```python
def decompose(self, answer, query=""):
    if not answer or not answer.strip():
        return []
    
    prompt = DECOMPOSE_PROMPT.format(query=query, answer=answer)
    
    try:
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=500,
            temperature=0.0
        )
        
        raw = response.choices[0].message.content.strip()
        
        # Try JSON parse
        try:
            claims = json.loads(raw)
            if isinstance(claims, list) and all(isinstance(c, str) for c in claims):
                return [c.strip() for c in claims if c.strip()]
        except json.JSONDecodeError:
            pass
        
        # Try extract JSON from text
        json_match = re.search(r'\[.*?\]', raw, re.DOTALL)
        if json_match:
            try:
                claims = json.loads(json_match.group())
                if isinstance(claims, list):
                    return [c.strip() for c in claims if c.strip()]
            except json.JSONDecodeError:
                pass
        
        # Fallback: sentence tokenization
        return nltk.sent_tokenize(answer)
        
    except Exception as e:
        return nltk.sent_tokenize(answer)
```

### Example Decomposition

**Input**: "Yes, both Scott Derrickson and Ed Wood are American directors."

**Output**: 
```json
[
  "Scott Derrickson is an American director.",
  "Ed Wood is an American director."
]
```

**Latency**: ~24ms median (lightweight GPT-4o-mini call)

---

## Component 6: Answer Revisor (`src/answer_revisor.py`)

### Purpose
Decide and execute revision actions based on detection results.

### Architecture

```python
class AnswerRevisor:
    def __init__(
        self, 
        model: str = "gpt-4o-mini",
        contradiction_threshold: float = 0.3,
        unsupported_threshold: float = 0.5
    )
    
    def decide_action(self, detection_results, policy="contradiction_aware") -> str
    def revise_remove(self, answer, detection_results) -> str
    def revise_regenerate(self, query, context_chunks, flagged_claims) -> str
```

### Revision Policies

#### Policy 1: Always-Revise
```python
if policy == "always_revise":
    return "REVISE" if n_flagged > 0 else "PASS"
```

#### Policy 2: Threshold-Abstain
```python
if policy == "threshold_abstain":
    if flagged_rate > 0.5:
        return "ABSTAIN"
    elif n_flagged > 0:
        return "REVISE"
    else:
        return "PASS"
```

#### Policy 3: Contradiction-Aware (Novel)
```python
if policy == "contradiction_aware":
    if contradiction_rate > 0.3 or flagged_rate > 0.5:
        return "ABSTAIN"
    elif 0 < flagged_rate <= 0.5 and contradiction_rate <= 0.3:
        return "REVISE"
    else:
        return "PASS"
```

### Revision Methods

#### Remove Flagged Claims
```python
def revise_remove(self, answer, detection_results):
    # Keep only supported claims
    kept = [
        r["text"] for r in detection_results 
        if r.get("label") == "supported"
    ]
    
    if not kept:
        return ABSTAIN_MSG
    
    revised = " ".join(kept)
    revised += " (Note: some claims were removed due to insufficient evidence.)"
    
    return revised
```

#### Regenerate with Guidance
```python
def revise_regenerate(self, query, context_chunks, flagged_claims):
    context = "\n\n".join(context_chunks)
    flagged_str = "\n".join(f"- {c}" for c in flagged_claims)
    
    prompt = f"""You must answer using ONLY the provided context.
Do not include any information not explicitly stated.

Context:
{context}

Question: {query}

Note: These claims were flagged as unsupported:
{flagged_str}

Please provide a revised answer avoiding these claims.

Answer:"""
    
    response = client.chat.completions.create(
        model=self.model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300,
        temperature=0.0
    )
    
    return response.choices[0].message.content.strip()
```

---

## Component 7: Corrected Pipeline (`src/corrected_pipeline.py`)

### Purpose
Orchestrate all 6 stages into a complete self-correcting RAG system.

### Architecture

```python
class CorrectedRAGPipeline:
    def __init__(
        self,
        use_self_reflection: bool = True,
        detection_mode: str = "sentence",  # "sentence" | "atomic" | "adaptive" | "none"
        revision_policy: str = "contradiction_aware",
        use_ensemble: bool = True,
        contradiction_threshold: float = 0.3,
        unsupported_threshold: float = 0.5,
        generator_model: str = "gpt-4o-mini"
    )
    
    def run(self, query: str, context_passages: list = None) -> dict
```

### Initialization Logic

```python
def __init__(...):
    # Core RAG
    self.rag = RAGPipeline(generator_model=generator_model)
    
    # Self-reflection (optional)
    if use_self_reflection:
        self.reflector = SelfReflector()
    
    # NLI detector (if detection enabled)
    if detection_mode != "none":
        self.detector = NLIHallucinationDetector(use_ensemble=use_ensemble)
    
    # Query router (only for adaptive mode)
    if detection_mode == "adaptive":
        self.router = QueryComplexityRouter()
    
    # Claim decomposer (for atomic and adaptive)
    if detection_mode in ("atomic", "adaptive"):
        self.decomposer = ClaimDecomposer()
    
    # Answer revisor (if revision enabled)
    if revision_policy != "none":
        self.revisor = AnswerRevisor(...)
```

### Main Execution Flow

```python
def run(self, query, context_passages=None):
    start_time = time.time()
    
    # Stage 1: Retrieve (or use provided context)
    passages = context_passages or self.rag.retrieve(query)
    
    # Stage 2: Self-reflection
    if self.use_self_reflection:
        reflection = self.reflector.assess(query, passages)
        if reflection["decision"] == "ABSTAIN":
            return self._make_abstain_result()
        elif reflection["decision"] == "RETRIEVE_MORE":
            passages += self.rag.retrieve(query, top_k=3)
    
    # Stage 3: Generate
    answer = self.rag.generate(query, passages)
    
    # Stage 4: Detect (with routing if adaptive)
    if self.detection_mode == "adaptive":
        effective_mode = self.router.classify(query)
    else:
        effective_mode = self.detection_mode
    
    if effective_mode == "sentence":
        detection_results = self.detector.detect_sentence_level(answer, passages, query)
    elif effective_mode == "atomic":
        claims = self.decomposer.decompose(answer, query)
        detection_results = self.detector.detect_atomic_level(claims, passages, query)
    
    metrics = self.detector.compute_hallucination_metrics(detection_results)
    
    # Stage 5: Revise
    if self.revision_policy != "none":
        action = self.revisor.decide_action(detection_results, self.revision_policy)
        if action == "ABSTAIN":
            answer = ABSTAIN_MSG
        elif action == "REVISE":
            answer = self.revisor.revise_remove(answer, detection_results)
    
    # Stage 6: Return with metadata
    return {
        "query": query,
        "answer": answer,
        "original_answer": original_answer,
        "retrieved_passages": passages,
        "reflection_decision": reflection.get("decision", "skipped"),
        "routing_decision": effective_mode if self.detection_mode == "adaptive" else "n/a",
        "detection_results": detection_results,
        "hallucination_metrics": metrics,
        "action_taken": action,
        "latency_ms": (time.time() - start_time) * 1000,
        "was_abstained": answer == ABSTAIN_MSG
    }
```

---

## Inter-Component Latency Breakdown

| Component | Type | P50 | P95 |
|-----------|------|-----|-----|
| Router (regex + spaCy) | Local CPU | 0.21ms | 0.31ms |
| NLI inference (sentence) | Local GPU | <1ms | <1ms |
| NLI inference (atomic) | Local GPU | <1ms | <1ms |
| Answer generation | API | 928ms | 2,535ms |
| Atomic decomposition | API | 24ms | 34ms |
| Self-reflection | API | ~4ms | — |

**Key insight**: NLI inference is negligible. Bottleneck is LLM API calls.

---

## Next

Read [04-experiments.md](./04-experiments.md) for details on what experiments were run and how.
