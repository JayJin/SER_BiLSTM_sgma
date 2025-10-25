#!/bin/bash
# Start background training for a subset of test cases

# Usage example:
# ./start_training.sh subset_baseline.txt v1.0 bilstm_mha_shap

SUBSET_FILE=${1:-"subset_baseline.txt"}
VERSION=${2:-"v1.0"}
MODEL_VARIANT=${3:-"bilstm_mha_shap"}

LOG_FILE="run_bg_$(basename $SUBSET_FILE .txt).log"

echo "Starting background training..."
echo "  Subset: $SUBSET_FILE"
echo "  Version: $VERSION"
echo "  Model: $MODEL_VARIANT"
echo "  Log: $LOG_FILE"
echo ""

nohup python /workspace/SER_BiLSTM_sgma/scripts/run_bg.py \
  --subsets $SUBSET_FILE \
  --model-variant $MODEL_VARIANT \
  --version $VERSION \
  > $LOG_FILE 2>&1 &

PID=$!

echo "Background process started!"
echo "  PID: $PID"
echo "  Log file: $LOG_FILE"
echo ""
echo "To monitor: python /workspace/SER_BiLSTM_sgma/scripts/monitor.py --detail"
echo "To kill: kill $PID"
