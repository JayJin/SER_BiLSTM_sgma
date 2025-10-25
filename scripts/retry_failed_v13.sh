#!/bin/bash

# Retry failed v1.3 experiments
# This script re-runs only the failed test cases

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
LOG_DIR="${PROJECT_DIR}/logs/subset_experiments_v13"
STATUS_FILE="${LOG_DIR}/current_status_v13.txt"

# Activate virtual environment
source "${PROJECT_DIR}/venv/bin/activate"

# Failed cases to retry
FAILED_CASES=("E-41" "E-42" "E-47" "E-48")

echo "====================================================="
echo "Retrying Failed v1.3 Experiments"
echo "====================================================="
echo "Failed cases: ${FAILED_CASES[@]}"
echo "Log directory: ${LOG_DIR}"
echo ""

# Counter
TOTAL=${#FAILED_CASES[@]}
CURRENT=0

for test_case in "${FAILED_CASES[@]}"; do
    CURRENT=$((CURRENT + 1))
    
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [RETRY] Running ${test_case} with v1.3 (${CURRENT}/${TOTAL})..."
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [RETRY] Running ${test_case} with v1.3 (${CURRENT}/${TOTAL})..." >> "${STATUS_FILE}"
    
    # Determine subset (emodb or ravdess)
    if [[ "$test_case" == E-* ]]; then
        subset="emodb"
    elif [[ "$test_case" == R-* ]]; then
        subset="ravdess"
    else
        subset="baseline"
    fi
    
    # Run with timeout (30 minutes)
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    LOG_FILE="${LOG_DIR}/v1.3_${test_case}_${TIMESTAMP}.log"
    
    timeout 1800 python3 "${PROJECT_DIR}/main.py" \
        --test_case "${test_case}" \
        --version "v1.3" \
        --model_variant "hybrid_explainable_ser" \
        > "${LOG_FILE}" 2>&1
    
    EXIT_CODE=$?
    
    if [ $EXIT_CODE -eq 0 ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] [${subset}] ✓ ${test_case} v1.3 completed"
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] [${subset}] ✓ ${test_case} v1.3 completed" >> "${STATUS_FILE}"
    elif [ $EXIT_CODE -eq 124 ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] [${subset}] ✗ ${test_case} v1.3 TIMEOUT (30 min)"
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] [${subset}] ✗ ${test_case} v1.3 TIMEOUT (30 min)" >> "${STATUS_FILE}"
    else
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] [${subset}] ✗ ${test_case} v1.3 failed (exit code ${EXIT_CODE})"
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] [${subset}] ✗ ${test_case} v1.3 failed (exit code ${EXIT_CODE})" >> "${STATUS_FILE}"
    fi
    
    echo ""
done

echo "====================================================="
echo "Retry Completed!"
echo "====================================================="
echo "Total retried: ${TOTAL}"
echo "Check logs in: ${LOG_DIR}"
echo ""
