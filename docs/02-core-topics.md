# 02 - Core Topics Explained

This document explains the key concepts behind AdaptRAG in depth.

---

## 1. Hallucination in RAG Systems

### What is Hallucination?

In the context of RAG, hallucination occurs when the generated answer:
- **Contradicts** the retrieved context (active error)
- **Exceeds** the retrieved context (unsupported claim)
- **Fabricates** information not present in any source

### Types of Hallucinations

| Type | Example | Detection |
|------|---------|-----------|
| **Contradiction** | Context says "X was born in 1970"; Answer says "X was born in 1965" | Easy — explicit mismatch |
| **Unsupported** | Context mentions "X is a director"; Answer adds "X won an Oscar in 2020" (no evidence) | Hard — no explicit contradiction |
| **Fabrication** | Answer mentions entity or fact not in any source | Hard — requires external knowledge |

### Why Hallucinations Happen in RAG

1. **LLM priors override context**: The LLM "knows" something from pretraining and uses it instead of the provided context
2. **Reasoning over multiple passages**: Multi-hop questions require combining facts from different passages — LLMs may combine them incorrectly
3. **Verbalization mismatch**: The answer is factually correct but phrased differently than the source, triggering false positives

---

## 2. Natural Language Inference (NLI)

### What is NLI?

Natural Language Inference is the task of determining the logical relationship between two texts:
- **Premise**: The evidence/context
- **Hypothesis**: The claim to verify

### NLI Labels

| Label | Definition | Example |
|-------|-----------|---------|
| **Entailment** | Premise implies hypothesis | Premise: "Paris is the capital of France." Hypothesis: "Paris is in France." |
| **Contradiction** | Premise contradicts hypothesis | Premise: "Paris is in France." Hypothesis: "Paris is in Germany." |
| **Neutral** | No relationship | Premise: "Paris is in France." Hypothesis: "Paris has 2 million people." |

### NLI for Hallucination Detection

```
Premise: Retrieved passages
         ↓
    ┌─────────┐
    │  NLI    │ ──▶ Entailment     → SUPPORTED
    │  Model  │ ──▶ Contradiction  → CONTRADICTED (hallucination)
    └─────────┘ ──▶ Neutral        → UNSUPPORTED (hallucination)
         ↑
Hypothesis: Generated answer (sentence or claim)
```

### NLI Models Used

| Model | Size | Label Order | Purpose |
|-------|------|-------------|---------|
| `cross-encoder/nli-deberta-v3-base` | ~300M | [contradiction, entailment, neutral] | Primary scorer |
| `roberta-large-mnli` | ~350M | [contradiction, neutral, entailment] | Ensemble member |

**Ensemble method**: Average scores before thresholding

---

## 3. Verification Granularity

### The Granularity Spectrum

```
Token-level ◄────────────────────────────────────► Document-level
   │                                                    │
   ▼                                                    ▼
LettuceDetect      Sentence-level        Atomic-level        Full doc
(ModernBERT)       (Our baseline)       (Our precise)       (coarse)
```

### Sentence-Level NLI

**Process**:
1. Split answer into sentences (nltk.sent_tokenize)
2. For each sentence, check against context passages
3. Flag sentences with contradiction or lack of entailment

**Pros**:
- Fast (~2-3s per query)
- Simple implementation
- Good for single-hop questions

**Cons**:
- Cannot verify compound claims spanning multiple passages
- Over-flags on comparison questions

**Example of Failure**:
- Query: "Are both X and Y American?"
- Answer: "Yes, both are American."
- Context: Passage 1 says "X is American"; Passage 2 says "Y is American"
- Problem: No single passage says "both are American" → sentence NLI flags as unsupported

### Atomic-Level NLI

**Process**:
1. Use LLM to decompose answer into atomic claims
2. Each atomic claim = one verifiable fact
3. Check each claim independently against context
4. Flag unsupported claims

**Pros**:
- Precise — catches fine-grained issues
- Can verify multi-hop compound claims
- Better on comparison questions

**Cons**:
- Slower (~4-7s per query)
- Requires LLM decomposition step
- May over-decompose simple answers

**Example of Success**:
- Query: "Are both X and Y American?"
- Answer: "Yes, both are American."
- Decomposition: ["X is American", "Y is American"]
- Verification: Passage 1 supports claim 1, Passage 2 supports claim 2
- Result: Both claims supported → answer validated

### Per-Passage Scoring

When multiple passages are provided (e.g., HotpotQA with 10 passages), we avoid concatenating them (which would exceed 512-token NLI limit). Instead:

```python
for claim in claims:
    best_entailment = 0
    for passage in passages:
        score = NLI(claim, passage)
        best_entailment = max(best_entailment, score.entailment)
    claim.is_supported = best_entailment > threshold
```

This ensures gold passages buried in long context are not lost to truncation.

---

## 4. Query Complexity Routing

### Why Routing is Needed

Different queries need different verification depth:

| Query Type | Example | Needs Atomic? |
|------------|---------|---------------|
| Simple fact | "Who invented the telephone?" | No |
| Comparison | "Who is older, X or Y?" | Yes |
| Boolean | "Are both X and Y directors?" | Yes |
| Bridging | "What film by the director of X won an Oscar?" | Yes |
| Single-hop | "What is the capital of France?" | No |

### Router Features (7 Hand-Crafted)

```python
score(q) = 1.5 × boolean 
         + 0.5 × min(conjunction_count, 2)
         + 0.4 × max(0, entity_count - 1)
         + 1.0 × bridging_patterns
         + 0.8 × comparison_patterns
         + 0.5 × multi_clause
         - 3.0 × single_hop
```

| Feature | Detects | Weight | Rationale |
|---------|---------|--------|-----------|
| **Boolean** | Questions starting with Are/Is/Do... | +1.5 | Yes/no questions usually verify multiple facts |
| **Conjunction** | "and", "both", "as well as" | +0.5 | Compound claims need decomposition |
| **Entity density** | Multiple capitalized entities | +0.4 | More entities → more passages likely needed |
| **Bridging** | "who also", "same X" | +1.0 | Cross-document inference patterns |
| **Comparison** | "older", "larger", "who is" | +0.8 | Attribute comparison across entities |
| **Multi-clause** | 4+ commas/semicolons | +0.5 | Complex structure suggests multi-hop |
| **Single-hop** | "what is the capital of" | -3.0 | Simple lookup — no benefit from atomic |

### Threshold Selection

Default threshold: **θ = 1.5**

Selected via 5-fold cross-validation on HotpotQA 1K. At this threshold:
- 25.5% of HotpotQA queries route to atomic
- 0% of RAGTruth queries route to atomic (correct — all factoid)

**Threshold sensitivity**:
- θ ∈ [1.0, 2.0]: Robust region — hallucination 19-21% (vs 24.8% baseline)
- θ < 1.0: Too many routed to atomic → higher latency, no further gain
- θ > 2.5: Too few routed → approaches sentence baseline

---

## 5. Learned Routers

Beyond the rule-based router, we trained two learned alternatives to validate that query complexity is a learnable signal.

### Label Derivation (Auto-Labeled, No Human Annotation)

```python
y_q = 1 if hall_sentence(q) - hall_atomic(q) > 0.05 else 0
```

- 256 positive labels (25.6%: atomic helps)
- 744 negative labels
- Binary classification: should this query go to atomic?

### Logistic Regression Router

**Features**: Same 7 features as rule-based router
**Training**: 5-fold stratified CV on HotpotQA 1K
**Results**:
- Accuracy: **79.2% ± 6.5%**
- F1: 0.50
- vs. rule-based: 70.6% → 79.2% improvement

**LR Feature Coefficients**:

| Feature | LR Coefficient | Rule Weight | Agreement? |
|---------|---------------|-------------|------------|
| Boolean | +2.87 | +1.5 | ✓ (strongest signal) |
| Comparison | +1.36 | +0.8 | ✓ |
| Single-hop | -1.69 | -3.0 | ✓ |
| Bridging | +0.41 | +1.0 | ✓ |
| Multi-clause | -0.49 | +0.5 | ✗ (LR: not predictive) |
| Conjunction | -0.43 | +0.5 | ✗ (LR: noise) |
| Entity density | -0.04 | +0.4 | ✗ (LR: noise) |

**Implication**: Boolean, comparison, and single-hop are the real signal. Conjunction/entity/multi-clause add noise. A **pruned 3-feature router** would be simpler and comparably accurate.

### DeBERTa-v3-small Router

**Architecture**: Fine-tuned DeBERTa-v3-small (44M parameters)
**Input**: Raw query text (no hand-crafted features)
**Training**: Weighted cross-entropy (pos_weight ≈ 2.9×)

**Results**:
- Accuracy: **68.5% ± 24.4%**
- F1: **0.36 ± 0.25** (range: 0.00–0.70 across folds)

**Interpretation**:
- Substantially worse than LR (79.2% accuracy, F1 0.50)
- High variance indicates 1K examples insufficient for 44M-param model
- **Key insight**: The routing signal is structural (boolean/comparison patterns), not semantic. 7 hand-crafted features capture it better than a text encoder on limited data.

---

## 6. Revision Policies

When hallucination is detected, three policies determine the response:

### Policy 1: None (Detection-Only)
- Detect and report hallucination metrics
- Return original answer unchanged
- Use case: Auditing, monitoring

### Policy 2: Always-Revise
- If any claims flagged → REVISE
- Removes flagged claims from answer
- Use case: Conservative correction

### Policy 3: Threshold-Abstain
- If >50% of claims flagged → ABSTAIN
- Else if any flagged → REVISE
- Else → PASS
- Use case: Balanced coverage

### Policy 4: Contradiction-Aware (Novel)

Our novel policy distinguishes between:
- **Contradicted claims**: Active misinformation → ABSTAIN
- **Unsupported claims**: Missing evidence → REVISE

```python
if contradiction_rate > 0.3 or flagged_rate > 0.5:
    action = ABSTAIN
elif 0 < flagged_rate <= 0.5 and contradiction_rate <= 0.3:
    action = REVISE
else:
    action = PASS
```

**Rationale**:
- Contradictions are dangerous (active misinformation) → withhold answer
- Unsupported claims might be fixable with stricter prompting → try to revise
- This policy achieved the best calibration in our experiments

---

## 7. Self-Reflection

Before generating an answer, the system can assess whether the retrieved context is sufficient.

### Self-Reflection Prompt

```
You are evaluating whether retrieved context is sufficient to answer a question.

Question: {query}
Retrieved Context: {context}

Assessment instructions:
- PROCEED: Context directly contains evidence
- RETRIEVE_MORE: Context is partially relevant but incomplete
- ABSTAIN: Context does not contain relevant evidence

Reply in JSON: {"decision": "...", "confidence": "...", "reason": "..."}
```

### When Self-Reflection Helps

- Detects when retrieval returns irrelevant passages
- Prevents generation from garbage context
- Adds ~4ms latency (single LLM call)

### Limitations

- On well-constructed datasets (HotpotQA), most assessments return PROCEED
- More useful for real-world RAG with noisy retrieval
- Can be disabled for faster processing

---

## 8. Evaluation Metrics

### Hallucination Detection Metrics

| Metric | Definition | Target |
|--------|-----------|--------|
| **Hallucination Rate** | % of answers with ≥1 unsupported/contradicted claim | Lower is better |
| **Contradiction Rate** | % of answers with ≥1 contradicted claim | Lower is better |
| **Unsupported Rate** | % of answers with ≥1 unsupported claim | Lower is better |

### Answer Quality Metrics

| Metric | Definition | How Computed |
|--------|-----------|--------------|
| **EM (Exact Match)** | Answer matches gold exactly | String comparison after normalization |
| **F1** | Token overlap between answer and gold | 2 × (precision × recall) / (precision + recall) |
| **EM_short / F1_short** | Metrics after extracting short answer | LLM extracts ≤5 words from verbose answer |

### Why Short-Answer Extraction?

GPT-4o-mini generates full sentences (e.g., "The film that won the Oscar was...") while gold answers are short phrases (e.g., "Parasite"). Raw EM = 0.0 on most questions.

Solution: Post-process with GPT-4o-mini to extract concise answer (≤5 words).

### Abstention Metrics

| Metric | Definition |
|--------|-----------|
| **Abstention Rate** | % of questions where system returns ABSTAIN |
| **Abstention Precision** | Of abstained answers, % that were actually wrong |
| **Abstention Recall** | Of wrong answers, % that were abstained |

### Statistical Tests

| Test | Purpose | Result |
|------|---------|--------|
| **Bootstrap** | Confidence intervals on metrics | 95% CI on hallucination rate |
| **McNemar** | Per-question accuracy comparison | Tests if two methods have different per-question correctness |
| **Cohen's h** | Effect size | Standardized difference in proportions |

---

## 9. Datasets

### HotpotQA
- **Type**: Multi-hop QA
- **Size**: 1,000 questions (dev set)
- **Context**: 10 passages per question (2 gold + 8 distractor)
- **Question types**: Bridge, Comparison
- **Use case**: Primary evaluation dataset

### 2WikiMultiHopQA
- **Type**: Multi-hop QA
- **Size**: 1,000 questions
- **Context**: 10 passages per question
- **Question types**: Comparison, Bridge-comparison, Compositional, Inference
- **Use case**: Cross-dataset transfer validation

### Natural Questions (NQ)
- **Type**: Single-hop QA
- **Size**: 200 questions
- **Context**: 1 long passage per question
- **Use case**: Single-hop validation

### RAGTruth
- **Type**: Mixed, gold-labeled
- **Size**: 500 questions
- **Context**: Varies
- **Labels**: Human-annotated hallucination labels
- **Use case**: Gold-standard detection validation
- **Hallucination rate**: 18.4% of examples

---

## 10. Baselines Compared

| Method | Approach | Key Limitation |
|--------|----------|----------------|
| **Sentence NLI** | Our baseline | Over-flags comparison questions |
| **Atomic NLI** | Always decompose | Slow on all queries |
| **SelfCheckGPT** | Cross-sample consistency | 99.5% hallucination — degenerates on multi-hop |
| **LLM-as-Judge** | GPT self-evaluation | 36.9% hallucination — over-flags verbose answers |
| **LettuceDetect** | ModernBERT span classifier | Detection-only, no abstention/revision |

---

## Next

Read [03-pipeline-components.md](./03-pipeline-components.md) for implementation details of each module.
