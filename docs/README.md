# AdaptRAG Documentation

> **Adaptive Verification Granularity for RAG Hallucination Detection**

This directory contains comprehensive documentation explaining AdaptRAG — a system that intelligently routes queries to either sentence-level or atomic-level verification based on query complexity, achieving the best of both speed and accuracy.

## Documentation Structure

### Quick Navigation

| Document | Purpose | For Whom |
|----------|---------|----------|
| **[01-overview.md](./01-overview.md)** | Project introduction, motivation, and architecture | Everyone |
| **[02-core-topics.md](./02-core-topics.md)** | Key concepts: hallucination, NLI, granularity, routing | Researchers, developers |
| **[03-pipeline-components.md](./03-pipeline-components.md)** | Deep dive into each module | Developers, implementers |
| **[04-experiments.md](./04-experiments.md)** | What experiments were run and how | Researchers, replicators |
| **[05-results.md](./05-results.md)** | Key findings, results, and paper contributions | Everyone |
| **[06-usage-guide.md](./06-usage-guide.md)** | How to use the system | Developers, practitioners |

## One-Sentence Summary

AdaptRAG reduces hallucination from **24.8% → 19.4%** on HotpotQA by routing only **23.2%** of queries to expensive atomic-level verification while the rest get fast sentence-level checking — achieving better quality than pure sentence NLI at 5× lower latency than pure atomic NLI.

## Core Finding

The benefit of atomic claim decomposition is **not uniform** across query types:
- **Comparison questions**: 21.0pp gap (Sentence: 54.9% vs Atomic: 33.9% hallucination)
- **Inference questions**: 0.1pp gap (Sentence: 29.3% vs Atomic: 29.4%)

Therefore: route comparison → atomic, inference → sentence.

## Quick Stats

| Metric | Value |
|--------|-------|
| Hallucination reduction | 5.4pp (24.8% → 19.4%) |
| Router accuracy (learned LR) | 79.2% ± 6.5% |
| % Queries routed to atomic | 23.2% |
| Latency (adaptive) | 4,662ms |
| Latency (atomic only) | 7,753ms |
| Zero training data required | ✓ |

## Paper Reference

- **Title**: Adaptive Verification Granularity for RAG Hallucination Detection
- **Target**: EMNLP 2026 / ACL Findings 2026
- **Status**: Submitted
- **Authors**: Anonymous (blind review)

## Project Files

```
project/
├── src/                          # Core implementation
│   ├── query_router.py           # QueryComplexityRouter (7 features)
│   ├── hallucination_detector.py # NLI ensemble (DeBERTa + RoBERTa)
│   ├── claim_decomposer.py       # Atomic claim splitting via GPT-4o-mini
│   ├── self_reflection.py        # Context sufficiency assessment
│   ├── answer_revisor.py         # Revision policies
│   ├── rag_pipeline.py           # Base RAG pipeline
│   └── corrected_pipeline.py     # Full 6-stage pipeline
├── scripts/                      # Evaluation scripts
│   ├── evaluate_adaptive.py      # Main adaptive evaluation
│   ├── evaluate_2wiki.py         # 2WikiMultiHopQA transfer
│   ├── evaluate_ragtruth.py      # Gold-label validation
│   ├── statistical_tests.py      # Bootstrap CI, McNemar
│   └── train_learned_router.py   # Logistic regression + DeBERTa routers
├── paper/                        # LaTeX paper
│   └── main.tex                  # Full ACL paper
└── results/                      # All experimental results (CSV)
```

## Contact

For questions or issues, refer to the paper or contact the research team.

---

**Next**: Read [01-overview.md](./01-overview.md) to understand the project motivation and architecture.
