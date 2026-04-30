#!/bin/bash
set -e
cd ~/projects/adv_nlp

echo "STEP 1: wiki2 evaluation (Azure GPT-4o-mini)"
./env/bin/python scripts/evaluate_2wiki.py --max-questions 1000 --skip-atomic
echo "wiki2 eval done."

echo "STEP 2: stats on wiki2 results"
./env/bin/python scripts/statistical_tests.py --results-csv results/wiki2_results.csv --n-bootstrap 5000
echo "stats_wiki2 done."

echo "STEP 3: downgrade transformers for DeBERTa-v3-small"
./env/bin/pip install 'transformers==4.37.2' -q
echo "transformers downgraded to 4.37.2"

echo "STEP 4: DeBERTa-v3-small router (5-fold CV)"
./env/bin/python scripts/train_learned_router.py \
    --results-csv results/adaptive_results.csv \
    --atomic-csv results/atomic_only_1k.csv
echo "DeBERTa router done."

echo "STEP 5: restore transformers to latest"
./env/bin/pip install -U transformers -q
echo "transformers restored."

echo "ALL DONE at $(date)"
