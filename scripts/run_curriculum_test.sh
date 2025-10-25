#!/bin/bash

# Curriculum Learning Test Script
# Tests memory optimization and shape handling for various dataset combinations

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# Activate virtual environment
if [ -d "venv" ]; then
    source venv/bin/activate
fi

echo "======================================================================"
echo "Curriculum Learning - Memory & Shape Test"
echo "======================================================================"
echo "New Wandb Project: SER_BiLSTM_Curriculum_Test"
echo "Started at: $(date)"
echo "======================================================================"
echo ""

VERSION="v1.3_test"
LOG_DIR="logs/curriculum_test"
STATUS_FILE="${LOG_DIR}/test_status.txt"

mkdir -p "$LOG_DIR"

# Test cases configuration
# Format: "TEST_CASE EPOCHS DESCRIPTION"
declare -a TEST_CASES=(
    "O-01 200 Baseline:Original_only_RAVDESS"
    "O-04 200 Baseline:Original_only_EmoDb"
    "O-05 200 Baseline:Original_only_SAVEE"
    "E-01 10 EmoDb:+Synthetic_0.25x"
    "E-04 10 EmoDb:+Synthetic_1.0x(Memory_Test)"
    "E-25 10 EmoDb:+Multi_Synthetic_4lang"
    "E-30 10 EmoDb:+Multi_Synthetic_2lang_3x(Memory)"
    "E-61 10 EmoDb:+Multi_Synthetic_3lang"
    "E-67 10 EmoDb:+Multi_Synthetic_4lang_Max"
    "R-01 10 RAVDESS:+Synthetic_0.25x"
    "R-25 10 RAVDESS:+Multi_Synthetic_2lang"
    "R-61 10 RAVDESS:+Multi_Synthetic_3lang"
    "R-67 10 RAVDESS:+Multi_Synthetic_4lang"
)

echo "Test Configuration:" | tee "$STATUS_FILE"
echo "  Total test cases: ${#TEST_CASES[@]}" | tee -a "$STATUS_FILE"
echo "  O-cases: 200 epochs (full baseline)" | tee -a "$STATUS_FILE"
echo "  E/R-cases: 10 epochs (quick validation)" | tee -a "$STATUS_FILE"
echo "  Focus: Memory optimization & shape handling" | tee -a "$STATUS_FILE"
echo "" | tee -a "$STATUS_FILE"

COMPLETED=0
FAILED=0
MEMORY_ERRORS=0
SHAPE_ERRORS=0

for test_spec in "${TEST_CASES[@]}"; do
    # Parse test specification
    read -r TEST_CASE EPOCHS DESCRIPTION <<< "$test_spec"
    
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    LOG_FILE="${LOG_DIR}/${VERSION}_${TEST_CASE}_${TIMESTAMP}.log"
    
    echo "======================================================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running: $TEST_CASE ($DESCRIPTION)"
    echo "  Epochs: $EPOCHS"
    echo "  Log: $LOG_FILE"
    echo "======================================================================"
    
    # Update status file
    echo "" >> "$STATUS_FILE"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running $TEST_CASE - $DESCRIPTION" >> "$STATUS_FILE"
    
    # Run with timeout (30 minutes for O-cases, 10 minutes for E/R-cases)
    if [[ "$TEST_CASE" == O-* ]]; then
        TIMEOUT=1800  # 30 minutes
    else
        TIMEOUT=600   # 10 minutes
    fi
    
    # Set environment variable for epoch override
    export QUICK_TEST="True"
    export QUICK_TEST_EPOCHS="$EPOCHS"
    
    timeout $TIMEOUT python3 main.py \
        --test_case "$TEST_CASE" \
        --version "$VERSION" \
        --model_variant "hybrid_explainable_ser" \
        > "$LOG_FILE" 2>&1
    
    EXIT_CODE=$?
    
    # Analyze results
    if [ $EXIT_CODE -eq 0 ]; then
        # Check for successful completion
        if grep -q "Test F1 Score:" "$LOG_FILE"; then
            TEST_F1=$(grep "Test F1 Score:" "$LOG_FILE" | tail -1 | awk '{print $NF}')
            echo "  ✓ SUCCESS - Test F1: $TEST_F1" | tee -a "$STATUS_FILE"
            ((COMPLETED++))
        else
            echo "  ⚠ COMPLETED but no test results found" | tee -a "$STATUS_FILE"
            ((COMPLETED++))
        fi
    elif [ $EXIT_CODE -eq 124 ]; then
        echo "  ✗ TIMEOUT ($TIMEOUT sec)" | tee -a "$STATUS_FILE"
        ((FAILED++))
    else
        # Check error type
        echo "  ✗ FAILED (exit code $EXIT_CODE)" | tee -a "$STATUS_FILE"
        
        # Check for specific errors
        if grep -qi "out of memory\|cuda out of memory\|OOM" "$LOG_FILE"; then
            echo "    → Memory Error Detected" | tee -a "$STATUS_FILE"
            ((MEMORY_ERRORS++))
        fi
        
        if grep -qi "shape.*mismatch\|size mismatch\|dimension" "$LOG_FILE"; then
            echo "    → Shape Error Detected" | tee -a "$STATUS_FILE"
            ((SHAPE_ERRORS++))
        fi
        
        if grep -qi "KeyError.*dataset" "$LOG_FILE"; then
            echo "    → Dataset KeyError Detected" | tee -a "$STATUS_FILE"
        fi
        
        # Show last 10 lines of error
        echo "    Last 10 lines:" | tee -a "$STATUS_FILE"
        tail -n 10 "$LOG_FILE" | sed 's/^/      /' | tee -a "$STATUS_FILE"
        
        ((FAILED++))
    fi
    
    # Memory status
    echo "  GPU Memory:" | tee -a "$STATUS_FILE"
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | \
        awk '{printf "    Used: %s MB / %s MB (%.1f%%)\n", $1, $2, ($1/$2)*100}' | tee -a "$STATUS_FILE"
    
    echo ""
    
    # Unset environment variables
    unset QUICK_TEST
    unset QUICK_TEST_EPOCHS
    
    # Sleep between tests
    sleep 2
done

# Final Summary
echo "" | tee -a "$STATUS_FILE"
echo "======================================================================" | tee -a "$STATUS_FILE"
echo "Test Summary" | tee -a "$STATUS_FILE"
echo "======================================================================" | tee -a "$STATUS_FILE"
echo "Completed at: $(date)" | tee -a "$STATUS_FILE"
echo "" | tee -a "$STATUS_FILE"
echo "Results:" | tee -a "$STATUS_FILE"
echo "  Total: ${#TEST_CASES[@]}" | tee -a "$STATUS_FILE"
echo "  ✓ Completed: $COMPLETED" | tee -a "$STATUS_FILE"
echo "  ✗ Failed: $FAILED" | tee -a "$STATUS_FILE"
echo "" | tee -a "$STATUS_FILE"
echo "Error Analysis:" | tee -a "$STATUS_FILE"
echo "  Memory Errors: $MEMORY_ERRORS" | tee -a "$STATUS_FILE"
echo "  Shape Errors: $SHAPE_ERRORS" | tee -a "$STATUS_FILE"
echo "  Other Errors: $((FAILED - MEMORY_ERRORS - SHAPE_ERRORS))" | tee -a "$STATUS_FILE"
echo "" | tee -a "$STATUS_FILE"

if [ $FAILED -eq 0 ]; then
    echo "✓ ALL TESTS PASSED!" | tee -a "$STATUS_FILE"
    echo "  Memory optimization working correctly" | tee -a "$STATUS_FILE"
    echo "  No shape mismatches detected" | tee -a "$STATUS_FILE"
    EXIT_STATUS=0
else
    echo "⚠ SOME TESTS FAILED" | tee -a "$STATUS_FILE"
    echo "  Please review logs in: $LOG_DIR" | tee -a "$STATUS_FILE"
    EXIT_STATUS=1
fi

echo "" | tee -a "$STATUS_FILE"
echo "Logs saved to: $LOG_DIR" | tee -a "$STATUS_FILE"
echo "Status file: $STATUS_FILE" | tee -a "$STATUS_FILE"
echo "Wandb project: SER_BiLSTM_Curriculum_Test" | tee -a "$STATUS_FILE"
echo "======================================================================" | tee -a "$STATUS_FILE"

exit $EXIT_STATUS
