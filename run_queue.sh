#!/bin/bash
# Full experiment queue — runs automatically after scale1k finishes.
# No manual intervention needed. Everything logs to logs/*.log
#
# Sequence:
#   1. human_eval --prepare   (instant, needs 1K adaptive_results.csv)
#   2. analyze_latency        (instant, re-run on 1K data)
#   3. calibrate_ragtruth     (~45 min, GPU)
#   4. atomic_only_1k         (~7.4 hrs, GPU) — needed for learned router
#   5. train_learned_router   (~2 hrs, GPU: LR + DeBERTa 5-fold)
#   6. statistical_tests 1K   (~5 min, CPU)
#   7. baselines_1k           (~3 hrs, GPU+API)
#   8. wiki2_1k               (~2.5 hrs, GPU)
#   9. statistical_tests full  (~5 min, CPU, re-run with question_type from wiki2)

set -e
cd ~/projects/adv_nlp
mkdir -p logs

echo "[queue] Waiting for scale1k tmux session to finish..."
while tmux has-session -t scale1k 2>/dev/null; do
    sleep 60
done
echo "[queue] scale1k done at $(date)"

# --- 1. Prepare human eval sample (fast, CPU, needs 1K adaptive_results.csv) ---
echo "[queue] 1/9: human_eval --prepare..."
./env/bin/python scripts/human_eval.py \
  --prepare \
  --results-csv results/adaptive_results.csv \
  > logs/human_eval_prepare.log 2>&1
echo "[queue] human_eval prepare done at $(date)"

# --- 2. Latency decomposition on 1K data (fast, CPU) ---
echo "[queue] 2/9: analyze_latency --from-results (1K data)..."
./env/bin/python scripts/analyze_latency.py \
  --from-results \
  --results-csv results/adaptive_results.csv \
  > logs/latency_decomp_1k.log 2>&1
echo "[queue] latency decomp done at $(date)"

# --- 3. RAGTruth domain calibration (~45 min, GPU) ---
echo "[queue] 3/9: calibrate_ragtruth (50-example LR)..."
./env/bin/python scripts/calibrate_ragtruth.py \
  --max-examples 500 \
  --cal-size 50 \
  > logs/calibrate_ragtruth.log 2>&1
echo "[queue] RAGTruth calibration done at $(date)"

# --- 4. Atomic NLI Only 1K (~7.4 hrs, GPU) ---
echo "[queue] 4/9: Atomic NLI Only 1K..."
./env/bin/python scripts/evaluate_adaptive.py \
  --max-questions 1000 \
  --config-names "Atomic NLI Only" \
  --output-file results/atomic_only_1k.csv \
  > logs/atomic_only_1k.log 2>&1
echo "[queue] Atomic NLI Only done at $(date)"

# --- 5. Learned router: LR + DeBERTa-v3-small 5-fold CV + theta sensitivity (~2 hrs, GPU) ---
echo "[queue] 5/9: train_learned_router (LR + DeBERTa + theta)..."
./env/bin/python scripts/train_learned_router.py \
  --results-csv results/adaptive_results.csv \
  --atomic-csv results/atomic_only_1k.csv \
  > logs/learned_router.log 2>&1
echo "[queue] learned router done at $(date)"

# --- 6. Statistical tests on 1K results (fast, CPU) ---
echo "[queue] 6/9: statistical_tests on 1K results..."
./env/bin/python scripts/statistical_tests.py \
  --results-csv results/adaptive_results_short.csv \
  --n-bootstrap 5000 \
  > logs/stats_1k.log 2>&1
echo "[queue] stats 1K done at $(date)"

# --- 7. Baselines 1K: SelfCheckGPT k=5, LLM-Judge, Random (~3 hrs, GPU+API) ---
echo "[queue] 7/9: baselines 1K (SelfCheckGPT k=5, LLM-Judge, Random)..."
./env/bin/python scripts/run_baselines.py \
  --baselines selfcheckgpt,llm_judge,random \
  --max-questions 1000 \
  --n-samples 5 \
  > logs/baselines_1k.log 2>&1
echo "[queue] baselines done at $(date)"

# --- 8. 2WikiMultiHopQA 1K (~2.5 hrs, GPU) ---
echo "[queue] 8/9: 2WikiMultiHopQA 1K (skip-atomic)..."
./env/bin/python scripts/evaluate_2wiki.py \
  --max-questions 1000 \
  --skip-atomic \
  > logs/wiki2_1k.log 2>&1
echo "[queue] 2Wiki done at $(date)"

# --- 9. Final statistical tests including question_type breakdown from 2Wiki ---
echo "[queue] 9/9: final statistical_tests (with question_type)..."
./env/bin/python scripts/statistical_tests.py \
  --results-csv results/wiki2_results.csv \
  --n-bootstrap 5000 \
  > logs/stats_wiki2.log 2>&1
echo "[queue] stats wiki2 done at $(date)"

echo ""
echo "============================================================"
echo " ALL QUEUE JOBS COMPLETE at $(date)"
echo " Results in results/; logs in logs/"
echo " Next manual steps:"
echo "   - Check logs/stats_1k.log for corrected p-values"
echo "   - Fill in results/human_eval_annotation_sheet.csv"
echo "   - Run: ./env/bin/python scripts/human_eval.py --score"
echo "============================================================"
