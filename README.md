# Reducing Hallucinations in RAG via Lightweight Self-Correction

A lightweight self-correcting RAG pipeline that detects and reduces hallucinations using Natural Language Inference (NLI) without requiring model training.

## Overview

This project implements a hallucination reduction system for Retrieval-Augmented Generation (RAG) that operates entirely at inference time. The system combines:

- **Self-reflection prompting** to assess evidence sufficiency before generation
- **NLI-based contradiction detection** using an ensemble of pretrained models
- **Atomic claim decomposition** for fine-grained verification
- **Calibrated abstention policies** to decide when to revise vs. abstain

## Key Results

| Dataset | EM | F1 | Hallucination Reduction |
|---------|----|----|-------------------------|
| HotpotQA (200Q) | 0.410-0.565 | 0.567-0.729 | Atomic NLI reduces false positives by 10.5pp |
| Natural Questions (200Q) | 0.355 | 0.482 | 29% strategic abstention on uncertain answers |

**Novel Contributions:**
1. First systematic 9-configuration ablation study isolating self-reflection, NLI detection, and revision components
2. Quantified sentence-level vs. atomic-level NLI tradeoff (2.1x latency cost for 10.5pp accuracy gain on multi-hop questions)
3. Calibrated abstention policy distinguishing contradicted vs. unsupported claims

## Quick Start

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Set your API key
echo "OPENROUTER_API_KEY=sk-or-v1-..." > .env
```

### Run Baseline RAG

```bash
python scripts/download_dataset.py    # Generate synthetic corpus
python scripts/build_vector_db.py      # Build FAISS index
python scripts/run_experiment.py       # Evaluate baseline
```

### Run Full Self-Correction Pipeline

```bash
# Evaluate on HotpotQA (200 questions, full 9-config ablation)
python scripts/evaluate_real_datasets.py --dataset hotpotqa --max-questions 200

# Evaluate on Natural Questions
python scripts/evaluate_real_datasets.py --dataset nq --max-questions 200

# Run threshold sensitivity analysis
python scripts/threshold_sweep.py
```

## System Architecture

```
Query → [Self-Reflection] → LLM Generation → [Claim Decomposition]
                                            ↓
                                    [NLI Verification]
                                            ↓
                              [Revision Policy: REVISE/ABSTAIN/PASS]
                                            ↓
                                    Final Answer + Audit Log
```

## Repository Structure

```
adv_nlp/
├── src/
│   ├── rag_pipeline.py          # Baseline retrieval + generation
│   ├── self_reflection.py       # Evidence sufficiency assessment
│   ├── hallucination_detector.py # NLI-based detection (sentence + atomic)
│   ├── claim_decomposer.py      # Atomic claim decomposition
│   ├── answer_revisor.py        # Revision policies and abstention logic
│   ├── corrected_pipeline.py    # Full 6-step orchestrated pipeline
│   └── evaluate.py              # EM, F1, and hallucination metrics
├── scripts/
│   ├── download_dataset.py      # Generate synthetic corpus
│   ├── build_vector_db.py       # Build FAISS index
│   ├── run_experiment.py        # Baseline evaluation
│   ├── run_ablation.py          # 9-configuration ablation study
│   ├── evaluate_real_datasets.py # HotpotQA/NQ evaluation
│   ├── extract_short_answers.py # Post-process verbose outputs
│   ├── threshold_sweep.py       # Abstention-F1 tradeoff analysis
│   └── run_multimodel.py        # Cross-model validation
├── experiment_report.md         # Detailed experimental results
├── error_analysis.md            # Qualitative failure analysis
└── requirements.txt
```

## Dependencies

- Python 3.10+
- `transformers` (NLI models)
- `torch` (inference)
- `faiss-cpu` (vector search)
- `sentence-transformers` (embeddings)
- `datasets` (HotpotQA, Natural Questions loaders)
- OpenRouter API key (for generation)

## Citation

```bibtex
@article{singh2026reducing,
  title={Reducing Hallucinations in Retrieval-Augmented Generation using Lightweight Self-Correction},
  author={Singh, Sher Partap and Singh, Shreyansh and Agarwala, Mohak and Mishra, Akshat and Jangra, Mukul},
  year={2026}
}
```

## Team

- Sher Partap Singh
- Shreyansh Singh
- Mohak Agarwala
- Akshat Mishra
- Mukul Jangra

## License

MIT
