# 01 - Overview: What is AdaptRAG?

## The Problem: RAG Hallucinations

Retrieval-Augmented Generation (RAG) systems ground language model outputs in retrieved evidence — yet they continue to **hallucinate**, producing fluent, confident answers that contradict or exceed their supporting context.

### Why This Happens

When an LLM generates an answer based on retrieved passages:
1. It might **contradict** the context (active misinformation)
2. It might go **beyond** the context (unsupported speculation)
3. It might be **correct** but phrased differently than the source

Traditional detection struggles with the third case — correct answers that don't mirror the source text get flagged incorrectly.

## The Solution: Adaptive Verification

### Two Verification Approaches

| Approach | Speed | Precision | When It Works |
|----------|-------|-----------|---------------|
| **Sentence NLI** | Fast (~2-3s) | Moderate | Simple, single-hop questions |
| **Atomic NLI** | Slow (~4-7s) | High | Complex, multi-hop, comparison questions |

**The insight**: Not all queries need atomic verification. Simple questions work fine with sentence-level NLI. Complex comparison questions need atomic decomposition.

### AdaptRAG Approach

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   User Query    │────▶│  Query Router    │────▶│  Sentence NLI   │──┐
└─────────────────┘     │  (7 features)    │     │  (~77% queries) │  │
                        └──────────────────┘     └─────────────────┘  │
                                 │                                     │
                                 │ Route to Atomic                     │
                                 ▼                                     │
                        ┌──────────────────┐     ┌─────────────────┐│
                        │  Complex Query   │────▶│  Atomic NLI     ││
                        │  (comparison,    │     │  (~23% queries) ││
                        │   boolean)       │     └─────────────────┘│
                        └──────────────────┘                          │
                                                                      │
                                                                      ▼
                                                              ┌─────────────────┐
                                                              │  Hallucination  │
                                                              │  Assessment   │
                                                              └─────────────────┘
```

## Key Innovation: Query Complexity Routing

The router uses **7 interpretable linguistic features** to decide routing:

| Feature | Weight | Example |
|---------|--------|---------|
| Boolean question | +1.5 | "Are both X and Y...?" |
| Conjunction keywords | +0.5 | "both", "and", "as well as" |
| Extra entities | +0.4 | Multiple named entities |
| Bridging patterns | +1.0 | "who also", "same X" |
| Comparison patterns | +0.8 | "who is older", "which is larger" |
| Multi-clause | +0.5 | 4+ commas |
| Single-hop penalty | -3.0 | "What is the capital of..." |

**All computation**: regex + spaCy NER — **zero ML training required**.

## Pipeline Architecture (6 Stages)

```
┌─────────────┐   ┌──────────────┐   ┌─────────────┐   ┌──────────────┐   ┌─────────────┐   ┌─────────────┐
│ 1. Retrieve │──▶│ 2. Self-Ref  │──▶│ 3. Generate │──▶│ 4. Route/NLI │──▶│ 5. Revise   │──▶│ 6. Output   │
└─────────────┘   └──────────────┘   └─────────────┘   └──────────────┘   └─────────────┘   └─────────────┘
      │                  │                  │                  │                 │               │
      │                  │                  │                  │                 │               │
   Get top-5         PROCEED/           Generate           Route to          Abstain/        Answer +
   passages          RETRIEVE_MORE       answer             sentence or       Revise          audit log
                      /ABSTAIN                              atomic
```

### Stage Details

1. **Retrieval**: Get passages from FAISS index or use dataset-provided context
2. **Self-Reflection**: LLM assesses if context is sufficient (PROCEED/RETRIEVE_MORE/ABSTAIN)
3. **Generation**: GPT-4o-mini generates answer conditioned on context
4. **Routing + NLI**: 
   - Router classifies query complexity
   - Sentence-level: Check each sentence against context
   - Atomic-level: Decompose into claims, check each independently
5. **Revision**: Apply policy (abstain, revise, or pass through)
6. **Output**: Final answer with audit log

## The Core Finding: Comparison vs Inference

Our key discovery: **atomic decomposition only helps on specific question types**.

| Question Type | Sentence NLI Hall% | Atomic NLI Hall% | Gap |
|---------------|-------------------|------------------|-----|
| **Comparison** | 54.9% | 33.9% | **-21.0pp** |
| Bridge-comparison | 46.2% | 36.0% | -10.2pp |
| Compositional | 41.7% | 41.9% | -0.2pp |
| **Inference** | 29.3% | 29.4% | **+0.1pp** |

**Why?** Comparison questions require verifying claims about multiple entities across multiple passages. No single passage entails the conjunction, so sentence NLI systematically over-flags. Atomic decomposition resolves this by splitting claims before verification.

**Example**:
- Query: "Are both Scott Derrickson and Ed Wood American?"
- Answer: "Yes, both are American."
- Sentence NLI: No single passage supports "both are American" → **over-flags as unsupported**
- Atomic NLI: Splits to "Scott Derrickson is American" + "Ed Wood is American" → each verifiable

## Main Results (HotpotQA 1K)

| Method | Hall% | Latency | % Atomic | EM_short |
|--------|-------|---------|----------|----------|
| Sentence NLI Only | 24.8% | 3,596ms | 0% | 0.585 |
| Atomic NLI Only | 12.4% | 4,509ms | 100% | 0.570 |
| **AdaptRAG (ours)** | **19.4%** | **4,662ms** | **23.2%** | **0.588** |
| SR + Atomic + Revision | 11.3% | 7,753ms | 100% | 0.518 |
| SelfCheckGPT | 99.5% | ~19s | — | — |
| LLM-as-Judge | 36.9% | ~2.2s | — | — |

**Statistical significance**: Bootstrap p < 0.001, 95% CI [-6.9pp, -4.0pp]

**Key insight**: AdaptRAG achieves better hallucination rate than sentence NLI with only 23.2% atomic overhead — approaching atomic quality at 1.6× latency instead of 2.2×.

## Transfer Without Retuning (2WikiMultiHopQA 1K)

The router transfers to a completely different dataset without retraining:

| Type | Sentence | AdaptRAG | Gap |
|------|----------|----------|-----|
| Comparison | 54.9% | 33.9% | **-21.0pp** |
| Bridge-comp | 46.2% | 36.0% | -10.2pp |
| Compositional | 41.7% | 41.9% | -0.2pp |
| Inference | 29.3% | 29.4% | +0.1pp |
| **Overall** | **44.0%** | **37.2%** | **-6.8pp** |

Router routes comparison/bridge-comparison to atomic (38.4%/33.8%) but barely routes compositional/inference (0.5%/0.0%) — confirming it learned a structural property, not a dataset artifact.

## Contributions

1. **First systematic analysis** showing verification granularity benefit is concentrated in comparison questions, with mechanistic explanation
2. **AdaptRAG**: zero-training query-complexity router achieving Pareto improvement over fixed-granularity strategies
3. **Three-tier router ablation** (rule-based → logistic regression → DeBERTa) confirming the routing signal is learnable and structural
4. **Comprehensive evaluation**: 3 datasets, 2 generators, external baselines, human evaluation, statistical tests

## What Makes This Novel

| Prior Work | Limitation | Our Solution |
|------------|-----------|--------------|
| PAVE (2026) | Always uses atomic decomposition | Adaptive per-query routing |
| HALT-RAG (2025) | Always uses sentence-level NLI | Route complex queries to atomic |
| LettuceDetect (2025) | Detection-only, no correction | Full pipeline with abstain/revise |
| SelfCheckGPT (2023) | No evidence grounding | Evidence-grounded NLI verification |

## Next Steps

- Read [02-core-topics.md](./02-core-topics.md) for deep dive into key concepts
- Read [03-pipeline-components.md](./03-pipeline-components.md) for implementation details
- Read [04-experiments.md](./04-experiments.md) for experimental methodology
- Read [05-results.md](./05-results.md) for detailed results
- Read [06-usage-guide.md](./06-usage-guide.md) for how to use the system
