# 06 - Usage Guide

This document provides practical guidance on using the AdaptRAG system.

---

## Installation

### Requirements

```bash
# Python 3.8+
pip install -r requirements.txt
```

### Core Dependencies

```txt
torch>=2.0.0
transformers>=4.30.0
sentence-transformers>=2.2.0
datasets>=2.12.0
openai>=1.0.0
faiss-cpu>=1.7.4  # or faiss-gpu for CUDA
spacy>=3.6.0
nltk>=3.8.0
scikit-learn>=1.3.0
numpy>=1.24.0
pandas>=2.0.0
tqdm>=4.65.0
python-dotenv>=1.0.0
```

### Environment Setup

Create a `.env` file:

```env
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your-api-key-here
```

Or set as environment variables:

```bash
export AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com/"
export AZURE_OPENAI_API_KEY="your-api-key-here"
```

---

## Quick Start

### 1. Basic RAG Pipeline

```python
from src.rag_pipeline import RAGPipeline

# Initialize pipeline
rag = RAGPipeline(generator_model="gpt-4o-mini")

# Run a query
query = "Who invented the telephone?"
answer, passages = rag.run_rag(query)

print(f"Answer: {answer}")
print(f"Retrieved {len(passages)} passages")
```

### 2. Full Corrected Pipeline (Sentence NLI)

```python
from src.corrected_pipeline import CorrectedRAGPipeline

# Initialize with sentence-level detection
pipeline = CorrectedRAGPipeline(
    use_self_reflection=True,
    detection_mode="sentence",  # "sentence" | "atomic" | "adaptive" | "none"
    revision_policy="contradiction_aware",  # "none" | "always_revise" | "threshold_abstain" | "contradiction_aware"
    use_ensemble=True,
    contradiction_threshold=0.3,
    unsupported_threshold=0.5,
    generator_model="gpt-4o-mini"
)

# Run query
query = "Who invented the telephone?"
result = pipeline.run(query)

print(f"Answer: {result['answer']}")
print(f"Hallucination rate: {result['hallucination_metrics']['hallucination_rate']:.2%}")
print(f"Latency: {result['latency_ms']:.0f}ms")
```

### 3. Adaptive Routing (Recommended)

```python
from src.corrected_pipeline import CorrectedRAGPipeline

# Initialize with adaptive routing
pipeline = CorrectedRAGPipeline(
    use_self_reflection=False,  # Optional for speed
    detection_mode="adaptive",  # Automatically routes to sentence or atomic
    revision_policy="none",     # Detection-only for monitoring
    generator_model="gpt-4o-mini"
)

# Run queries
queries = [
    "Who invented the telephone?",  # Will route to sentence
    "Are both X and Y directors?",  # Will route to atomic
    "Who is older, A or B?",         # Will route to atomic
]

for query in queries:
    result = pipeline.run(query)
    print(f"\nQuery: {query}")
    print(f"Routed to: {result['routing_decision']}")
    print(f"Hallucination rate: {result['hallucination_metrics']['hallucination_rate']:.2%}")
```

---

## Configuration Options

### Detection Modes

| Mode | Description | Use Case |
|------|-------------|----------|
| `"none"` | No hallucination detection | Baseline RAG, fastest |
| `"sentence"` | Sentence-level NLI | Single-hop, latency-critical |
| `"atomic"` | Atomic-level NLI | Multi-hop, high-reliability |
| `"adaptive"` | Router chooses per-query | **Recommended default** |

### Revision Policies

| Policy | Behavior | Use Case |
|--------|----------|----------|
| `"none"` | Detection only, no changes | Monitoring, auditing |
| `"always_revise"` | Revise if any flagged | Conservative correction |
| `"threshold_abstain"` | Abstain if >50% flagged | Balanced coverage |
| `"contradiction_aware"` | Abstain on contradiction, revise on unsupported | **Recommended** |

### Thresholds

```python
# Contradiction-aware policy thresholds
contradiction_threshold=0.3  # ABSTAIN if contradiction_rate > 0.3
unsupported_threshold=0.5      # ABSTAIN if flagged_rate > 0.5
```

**Tuning guidance**:
- Lower thresholds → more abstentions, higher precision, lower coverage
- Higher thresholds → fewer abstentions, lower precision, higher coverage
- Default (0.3, 0.5) is conservative; (0.5, 0.7) is more permissive

### Router Threshold

```python
from src.query_router import QueryComplexityRouter

# Default θ=1.5
router = QueryComplexityRouter(threshold=1.5)

# Lower threshold → more queries go to atomic
router_low = QueryComplexityRouter(threshold=1.0)   # Aggressive atomic
router_high = QueryComplexityRouter(threshold=2.5)  # Conservative atomic
```

---

## Using Dataset-Provided Context

For benchmark evaluation (following HALT-RAG, PAVE, RAGTruth):

```python
from src.corrected_pipeline import CorrectedRAGPipeline

pipeline = CorrectedRAGPipeline(
    use_self_reflection=True,
    detection_mode="adaptive",
    revision_policy="contradiction_aware"
)

# Load HotpotQA with provided context
from datasets import load_dataset
data = load_dataset("hotpot_qa", "distractor", split="validation[:1000]")

for item in data:
    query = item['question']
    
    # Extract all 10 context paragraphs (2 gold + 8 distractor)
    context = item['context']
    passages = [para for title, paras in context for para in paras]
    
    # Pass context directly (bypasses FAISS retrieval)
    result = pipeline.run(query, context_passages=passages)
    
    print(f"Q: {query}")
    print(f"A: {result['answer']}")
    print(f"Hall: {result['hallucination_metrics']['hallucination_rate']:.2%}")
    print(f"Routed: {result['routing_decision']}")
```

---

## Individual Components

### Query Router Only

```python
from src.query_router import QueryComplexityRouter

router = QueryComplexityRouter(threshold=1.5)

# Classify a query
query = "Were Scott Derrickson and Ed Wood of the same nationality?"
route = router.classify(query)
print(f"Route: {route}")  # "atomic"

# Get detailed explanation
explanation = router.explain(query)
print(explanation)
# Output:
# Query:    Were Scott Derrickson and Ed Wood of the same nationality?
# Decision: atomic  (score=4.50, threshold=1.5)
# Features:
#   boolean                    +1.50
#   conjunction_keywords       +0.50
#   entity_density             +0.80
#   bridging                   +1.00
#   comparison                 +0.80
```

### Hallucination Detector Only

```python
from src.hallucination_detector import NLIHallucinationDetector
from src.claim_decomposer import ClaimDecomposer

# Initialize detector
detector = NLIHallucinationDetector(use_ensemble=True)

# Sentence-level detection
answer = "Yes, both are American."
context = [
    "Scott Derrickson is an American director.",
    "Ed Wood was an American filmmaker."
]

results = detector.detect_sentence_level(answer, context, query="...")
for r in results:
    print(f"{r['label']:12s} {r['text']}")

# Atomic-level detection
decomposer = ClaimDecomposer()
claims = decomposer.decompose(answer, query="...")
results = detector.detect_atomic_level(claims, context, query="...")

# Compute metrics
metrics = detector.compute_hallucination_metrics(results)
print(f"Hallucination rate: {metrics['hallucination_rate']:.2%}")
```

### Self-Reflection Only

```python
from src.self_reflection import SelfReflector

reflector = SelfReflector()

query = "Who invented the telephone?"
context = ["Alexander Graham Bell invented the telephone in 1876."]

assessment = reflector.assess(query, context)
print(f"Decision: {assessment['decision']}")  # "PROCEED"
print(f"Confidence: {assessment['confidence']}")  # "high"
print(f"Reason: {assessment['reason']}")
```

---

## Evaluation Scripts

### Run Adaptive Evaluation

```bash
python scripts/evaluate_adaptive.py \
    --dataset hotpotqa \
    --n_questions 1000 \
    --threshold 1.5 \
    --output results/adaptive_results.csv
```

### Run Ablation Study

```bash
python scripts/run_ablation.py \
    --dataset synthetic \
    --n_questions 50 \
    --output results/ablation_results.csv
```

### Evaluate on Real Datasets

```bash
python scripts/evaluate_real_datasets.py \
    --datasets hotpotqa nq \
    --n_questions 200 \
    --output_dir results/
```

### Statistical Tests

```bash
python scripts/statistical_tests.py \
    --results_file results/adaptive_results.csv \
    --baseline_file results/sentence_results.csv \
    --output results/bootstrap_ci.csv
```

---

## Performance Optimization

### GPU Acceleration

```python
# NLI models automatically use GPU if available
detector = NLIHallucinationDetector(device="cuda")  # Force GPU

# Or let it auto-detect
detector = NLIHallucinationDetector()  # Uses CUDA > MPS > CPU
```

### Batch Processing

```python
# Process multiple queries efficiently
queries = [q1, q2, q3, q4, q5]

# For detection-only (no revision), answers don't depend on each other
# Run generation in parallel if using async API client

# For sequential processing
results = []
for query in queries:
    result = pipeline.run(query)
    results.append(result)
```

### Caching

```python
# Cache router decisions for repeated queries
from functools import lru_cache

@lru_cache(maxsize=1000)
def get_route(query):
    return router.classify(query)

# Cache NLI results (same claim + context)
# (Built-in per-passage scoring already optimizes this)
```

---

## Common Patterns

### Pattern 1: Detection-Only Monitoring

```python
# Monitor hallucination rates without changing answers
pipeline = CorrectedRAGPipeline(
    detection_mode="adaptive",
    revision_policy="none"  # Don't change answers
)

# Log metrics for analysis
for query in queries:
    result = pipeline.run(query)
    log_metric("hallucination_rate", result['hallucination_metrics']['hallucination_rate'])
    log_metric("routing_decision", result['routing_decision'])
```

### Pattern 2: Conservative Deployment

```python
# High-reliability, lower coverage
pipeline = CorrectedRAGPipeline(
    detection_mode="atomic",  # Always use precise detection
    revision_policy="contradiction_aware",
    contradiction_threshold=0.2,  # More aggressive abstention
    unsupported_threshold=0.4,
    use_self_reflection=True
)

# Expect: ~10% abstention, ~11% hallucination on HotpotQA
```

### Pattern 3: Latency-Sensitive

```python
# Fast, acceptable quality
pipeline = CorrectedRAGPipeline(
    detection_mode="sentence",  # Fast sentence NLI
    revision_policy="none",     # No revision overhead
    use_self_reflection=False,  # Skip reflection
    use_ensemble=False          # Single NLI model (faster)
)

# Expect: ~2s latency, ~23% hallucination on HotpotQA
```

### Pattern 4: Mixed Query Stream

```python
# Default recommended configuration
pipeline = CorrectedRAGPipeline(
    detection_mode="adaptive",    # Route per-query
    revision_policy="contradiction_aware",
    use_self_reflection=False,    # Optional
    use_ensemble=True             # Best detection quality
)

# Works well on mixed query types (single-hop + multi-hop)
# Automatically adapts to query complexity
```

---

## Troubleshooting

### Issue: "Empty response from model"

**Cause**: API rate limiting or temporary failure

**Fix**: Add retry logic

```python
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def run_with_retry(pipeline, query):
    return pipeline.run(query)
```

### Issue: "NLI model not loading"

**Cause**: Missing transformers/sentence-transformers

**Fix**: Install dependencies

```bash
pip install transformers sentence-transformers torch
```

### Issue: High memory usage

**Cause**: Both NLI models loaded on GPU

**Fix**: Use single model

```python
detector = NLIHallucinationDetector(use_ensemble=False)  # Only DeBERTa
```

### Issue: Slow atomic decomposition

**Cause**: Sequential LLM calls

**Fix**: Not easily parallelizable (depends on answer), but decomposition is fast (~24ms)

### Issue: Low precision on my dataset

**Cause**: NLI not calibrated on your domain

**Fix**: Add calibration layer

```python
# Train 50-shot logistic regression on your data
from scripts.calibrate_ragtruth import train_calibration_classifier

calibrator = train_calibration_classifier(your_labeled_data, n_shots=50)
# Use calibrated scores instead of raw NLI scores
```

---

## API Reference

### CorrectedRAGPipeline

```python
class CorrectedRAGPipeline:
    def __init__(
        self,
        use_self_reflection: bool = True,
        detection_mode: str = "sentence",
        revision_policy: str = "contradiction_aware",
        use_ensemble: bool = True,
        contradiction_threshold: float = 0.3,
        unsupported_threshold: float = 0.5,
        generator_model: str = "gpt-4o-mini"
    )
    
    def run(self, query: str, context_passages: list = None) -> dict:
        """
        Returns dict with keys:
        - query: input question
        - answer: final (possibly revised) answer
        - original_answer: generated before revision
        - retrieved_passages: list of context passages
        - reflection_decision: PROCEED/RETRIEVE_MORE/ABSTAIN/skipped
        - routing_decision: sentence/atomic/n/a
        - detection_results: list of claim/sentence verdicts
        - hallucination_metrics: aggregated statistics
        - action_taken: PASS/REVISE/ABSTAIN/skipped
        - latency_ms: wall-clock time
        - was_abstained: bool
        """
```

### QueryComplexityRouter

```python
class QueryComplexityRouter:
    def __init__(self, threshold: float = 1.5)
    def classify(self, query: str) -> str  # "sentence" or "atomic"
    def score(self, query: str) -> Tuple[float, dict]
    def explain(self, query: str) -> str
```

### NLIHallucinationDetector

```python
class NLIHallucinationDetector:
    def __init__(self, device=None, use_ensemble=True)
    def detect_sentence_level(self, answer, context_chunks, query="") -> list
    def detect_atomic_level(self, claims, context_chunks, query="") -> list
    def compute_hallucination_metrics(self, detection_results) -> dict
```

---

## Example: Complete Workflow

```python
#!/usr/bin/env python3
"""Complete AdaptRAG workflow example."""

from src.corrected_pipeline import CorrectedRAGPipeline
from src.query_router import QueryComplexityRouter

# Initialize pipeline with recommended settings
pipeline = CorrectedRAGPipeline(
    use_self_reflection=False,
    detection_mode="adaptive",
    revision_policy="contradiction_aware",
    contradiction_threshold=0.3,
    unsupported_threshold=0.5,
    generator_model="gpt-4o-mini"
)

# Example queries
queries = [
    "Who invented the telephone?",
    "Were Scott Derrickson and Ed Wood of the same nationality?",
    "What film won the Oscar that was directed by the same person who made Psycho?",
    "Are both Cypress and Ajuga genera?",
]

# Process each query
print("=" * 80)
print("AdaptRAG Example Run")
print("=" * 80)

for query in queries:
    result = pipeline.run(query)
    
    print(f"\nQuery: {query}")
    print(f"Answer: {result['answer']}")
    print(f"Routing: {result['routing_decision']}")
    
    if result['hallucination_metrics']:
        hall_rate = result['hallucination_metrics']['hallucination_rate']
        print(f"Hallucination Rate: {hall_rate:.2%}")
    
    print(f"Action: {result['action_taken']}")
    print(f"Latency: {result['latency_ms']:.0f}ms")
    print("-" * 80)

print("\nDone!")
```

---

## Additional Resources

- [Paper](../paper/main.pdf) — Full ACL paper with all details
- [Experiment Report](../experiment_report.md) — Detailed experimental log
- [Experiment Reference](../experiment_reference.md) — All numbers needed to write paper
- Source code: `src/` directory
- Evaluation scripts: `scripts/` directory
- Results: `results/` directory

---

## Support

For questions or issues:
1. Check this usage guide
2. Review the paper and experiment documentation
3. Examine the source code in `src/`
4. Contact the research team

---

**You're ready to use AdaptRAG!** Start with the Quick Start section and explore different configurations to find what works best for your use case.
