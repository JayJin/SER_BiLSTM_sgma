#!/bin/bash

# Skip E-30 for now, run remaining tests

set -e
cd /workspace/SER_BiLSTM_sgma_crcrm
source venv/bin/activate  # IMPORTANT: Use venv

VERSION="v1.3_test"
LOG_DIR="logs/curriculum_test"
STATUS_FILE="${LOG_DIR}/test_status.txt"

# Skip E-30, run remaining cases
declare -a TEST_CASES=(
    "E-61 10 EmoDb:+Multi_Synthetic_3lang"
    "E-67 10 EmoDb:+Multi_Synthetic_4lang_Max"
    "R-01 10 RAVDESS:+Synthetic_0.25x"
    "R-25 10 RAVDESS:+Multi_Synthetic_2lang"
    "R-61 10 RAVDESS:+Multi_Synthetic_3lang"
    "R-67 10 RAVDESS:+Multi_Synthetic_4lang"
)

echo "======================================================================" | tee -a "$STATUS_FILE"
echo "Running remaining tests (E-30 skipped due to slow loading)..." | tee -a "$STATUS_FILE"
echo "======================================================================" | tee -a "$STATUS_FILE"

for test_spec in "${TEST_CASES[@]}"; do
    read -r TEST_CASE EPOCHS DESCRIPTION <<< "$test_spec"
    
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    LOG_FILE="${LOG_DIR}/${VERSION}_${TEST_CASE}_${TIMESTAMP}.log"
    
    echo "" | tee -a "$STATUS_FILE"
    echo "======================================================================" | tee -a "$STATUS_FILE"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running: $TEST_CASE ($DESCRIPTION)" | tee -a "$STATUS_FILE"
    echo "  Epochs: $EPOCHS" | tee -a "$STATUS_FILE"
    echo "======================================================================" | tee -a "$STATUS_FILE"
    
    TIMEOUT=600  # 10 minutes
    
    export QUICK_TEST="True"
    export QUICK_TEST_EPOCHS="$EPOCHS"
    
    timeout $TIMEOUT python3 main.py \
        --test_case "$TEST_CASE" \
        --version "$VERSION" \
        --model_variant "hybrid_explainable_ser" \
        > "$LOG_FILE" 2>&1
    
    EXIT_CODE=$?
    
    if [ $EXIT_CODE -eq 0 ]; then
        if grep -q "Test F1 Score:" "$LOG_FILE"; then
            TEST_F1=$(grep "Test F1 Score:" "$LOG_FILE" | tail -1 | awk '{print $NF}')
            echo "  ✓ SUCCESS - Test F1: $TEST_F1" | tee -a "$STATUS_FILE"
        else
            echo "  ✓ COMPLETED" | tee -a "$STATUS_FILE"
        fi
    elif [ $EXIT_CODE -eq 124 ]; then
        echo "  ✗ TIMEOUT ($TIMEOUT sec)" | tee -a "$STATUS_FILE"
    else
        echo "  ✗ FAILED (exit code $EXIT_CODE)" | tee -a "$STATUS_FILE"
        tail -n 15 "$LOG_FILE" | sed 's/^/      /' | tee -a "$STATUS_FILE"
    fi
    
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | \
        awk '{printf "  GPU Memory: %s/%s MB\n", $1, $2}' | tee -a "$STATUS_FILE"
    
    unset QUICK_TEST QUICK_TEST_EPOCHS
    sleep 2
done

echo "" | tee -a "$STATUS_FILE"
echo "======================================================================" | tee -a "$STATUS_FILE"
echo "Tests completed at: $(date)" | tee -a "$STATUS_FILE"
echo "Note: E-30 was skipped due to slow chunked data loading (>2 minutes)" | tee -a "$STATUS_FILE"
echo "======================================================================" | tee -a "$STATUS_FILE"
