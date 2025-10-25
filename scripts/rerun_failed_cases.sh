#!/bin/bash

# Rerun failed cases with memory optimization
# These cases failed due to GPU memory issues with total_ratio >= 2.0

cd /workspace/SER_BiLSTM_sgma
source venv/bin/activate

VERSION="v1.3"
LOG_DIR="logs/subset_experiments_v13"
STATUS_FILE="${LOG_DIR}/rerun_status.txt"

# Failed cases to rerun
FAILED_CASES=(
    "E-04" "E-05" "E-06" "E-09" "E-10" "E-11" "E-12"
    "E-16" "E-17" "E-18" "E-22" "E-23" "E-24"
    "E-29" "E-30" "E-35" "E-36" "E-41" "E-42" "E-47" "E-48"
)

echo "========================================" | tee "$STATUS_FILE"
echo "Rerunning Failed Cases with Memory Optimization" | tee -a "$STATUS_FILE"
echo "Started at: $(date)" | tee -a "$STATUS_FILE"
echo "Total cases: ${#FAILED_CASES[@]}" | tee -a "$STATUS_FILE"
echo "========================================" | tee -a "$STATUS_FILE"

COMPLETED=0
FAILED=0

for TEST_CASE in "${FAILED_CASES[@]}"; do
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    LOG_FILE="${LOG_DIR}/${VERSION}_${TEST_CASE}_${TIMESTAMP}.log"
    
    echo "" | tee -a "$STATUS_FILE"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running $TEST_CASE (${VERSION})..." | tee -a "$STATUS_FILE"
    
    # Run with 30-minute timeout
    timeout 1800 python3 main.py \
        --test_case "$TEST_CASE" \
        --version "$VERSION" \
        > "$LOG_FILE" 2>&1
    
    EXIT_CODE=$?
    
    if [ $EXIT_CODE -eq 0 ]; then
        echo "  ✓ $TEST_CASE completed successfully" | tee -a "$STATUS_FILE"
        ((COMPLETED++))
    elif [ $EXIT_CODE -eq 124 ]; then
        echo "  ✗ $TEST_CASE TIMEOUT (30 min)" | tee -a "$STATUS_FILE"
        ((FAILED++))
    else
        echo "  ✗ $TEST_CASE FAILED (exit code $EXIT_CODE)" | tee -a "$STATUS_FILE"
        ((FAILED++))
        # Show last 20 lines of error
        echo "    Last 20 lines of log:" | tee -a "$STATUS_FILE"
        tail -n 20 "$LOG_FILE" | sed 's/^/    /' | tee -a "$STATUS_FILE"
    fi
    
    # Update running status
    echo "  Progress: $COMPLETED completed, $FAILED failed, $((${#FAILED_CASES[@]} - COMPLETED - FAILED)) remaining" | tee -a "$STATUS_FILE"
done

echo "" | tee -a "$STATUS_FILE"
echo "========================================" | tee -a "$STATUS_FILE"
echo "Rerun Completed at: $(date)" | tee -a "$STATUS_FILE"
echo "Summary:" | tee -a "$STATUS_FILE"
echo "  Total: ${#FAILED_CASES[@]}" | tee -a "$STATUS_FILE"
echo "  Completed: $COMPLETED" | tee -a "$STATUS_FILE"
echo "  Failed: $FAILED" | tee -a "$STATUS_FILE"
echo "========================================" | tee -a "$STATUS_FILE"

# Show status file location
echo ""
echo "Status saved to: $STATUS_FILE"
echo "Logs saved to: $LOG_DIR"
