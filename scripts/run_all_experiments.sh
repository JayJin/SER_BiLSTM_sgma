#!/bin/bash

################################################################################
# Run All Experiments: Baseline (v1.0) through Full Model (v1.3)
# Test Cases: O-01 (RAVDESS), E-01 (EmoDb), R-01 (RAVDESS + Syn)
################################################################################

set -e  # Exit on error

# Configuration
VERSIONS=("v1.0" "v1.1" "v1.2" "v1.3")
TEST_CASES=("O-01" "E-01" "R-01")
LOG_DIR="logs/batch_experiments"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# Create log directory
mkdir -p "${LOG_DIR}"

# Summary file
SUMMARY_FILE="${LOG_DIR}/experiment_summary_${TIMESTAMP}.txt"

echo "================================================================================"
echo "BATCH EXPERIMENT RUNNER"
echo "================================================================================"
echo "Timestamp: ${TIMESTAMP}"
echo "Versions: ${VERSIONS[@]}"
echo "Test Cases: ${TEST_CASES[@]}"
echo "Log Directory: ${LOG_DIR}"
echo "================================================================================"
echo ""

# Initialize summary
echo "Experiment Summary - ${TIMESTAMP}" > "${SUMMARY_FILE}"
echo "================================================================================" >> "${SUMMARY_FILE}"
echo "" >> "${SUMMARY_FILE}"

# Total experiments
TOTAL_EXPERIMENTS=$((${#VERSIONS[@]} * ${#TEST_CASES[@]}))
CURRENT_EXPERIMENT=0

# Run experiments
for VERSION in "${VERSIONS[@]}"; do
    for TEST_CASE in "${TEST_CASES[@]}"; do
        CURRENT_EXPERIMENT=$((CURRENT_EXPERIMENT + 1))
        
        echo ""
        echo "================================================================================"
        echo "Experiment ${CURRENT_EXPERIMENT}/${TOTAL_EXPERIMENTS}: ${VERSION} - ${TEST_CASE}"
        echo "================================================================================"
        
        # Log file for this experiment
        EXP_LOG="${LOG_DIR}/${VERSION}_${TEST_CASE}_${TIMESTAMP}.log"
        
        # Record start time
        START_TIME=$(date +%s)
        
        # Run experiment
        echo "Running: python main.py --test_case ${TEST_CASE} --version ${VERSION}"
        echo "Log: ${EXP_LOG}"
        echo ""
        
        if python main.py --test_case "${TEST_CASE}" --version "${VERSION}" > "${EXP_LOG}" 2>&1; then
            # Success
            END_TIME=$(date +%s)
            DURATION=$((END_TIME - START_TIME))
            
            # Extract F1 score from log
            F1_SCORE=$(grep "Test F1 Score (Weighted):" "${EXP_LOG}" | tail -1 | awk '{print $NF}')
            
            echo "✓ SUCCESS - F1: ${F1_SCORE} - Duration: ${DURATION}s"
            
            # Add to summary
            echo "[✓] ${VERSION} - ${TEST_CASE}: F1=${F1_SCORE} (${DURATION}s)" >> "${SUMMARY_FILE}"
        else
            # Failure
            END_TIME=$(date +%s)
            DURATION=$((END_TIME - START_TIME))
            
            echo "✗ FAILED - Duration: ${DURATION}s"
            echo "See log: ${EXP_LOG}"
            
            # Add to summary
            echo "[✗] ${VERSION} - ${TEST_CASE}: FAILED (${DURATION}s)" >> "${SUMMARY_FILE}"
        fi
        
        # GPU memory check
        echo ""
        echo "GPU Memory Status:"
        nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits
        echo ""
        
        # Small delay between experiments
        sleep 5
    done
done

echo ""
echo "================================================================================"
echo "ALL EXPERIMENTS COMPLETED"
echo "================================================================================"
echo "Summary saved to: ${SUMMARY_FILE}"
echo ""
echo "Summary:"
cat "${SUMMARY_FILE}"
echo ""
echo "================================================================================"
