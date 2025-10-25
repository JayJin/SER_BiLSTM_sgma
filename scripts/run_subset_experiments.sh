#!/bin/bash

################################################################################
# Run Experiments Using Subset Files
# - subset_baseline.txt: O-01, O-04, O-05  
# - subset_ravdess.txt: R-series
# - subset_emodb.txt: E-series
################################################################################

set -e

# Configuration
VERSIONS=("v1.0" "v1.1" "v1.2" "v1.3")
SUBSETS=("baseline" "ravdess" "emodb")
LOG_DIR="logs/subset_experiments"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# Create log directory
mkdir -p "${LOG_DIR}"

# Summary file
SUMMARY_FILE="${LOG_DIR}/experiment_summary_${TIMESTAMP}.txt"

echo "================================================================================"
echo "SUBSET EXPERIMENT RUNNER"
echo "================================================================================"
echo "Timestamp: ${TIMESTAMP}"
echo "Versions: ${VERSIONS[@]}"
echo "Subsets: ${SUBSETS[@]}"
echo "Log Directory: ${LOG_DIR}"
echo "================================================================================"
echo ""

# Initialize summary
echo "Experiment Summary - ${TIMESTAMP}" > "${SUMMARY_FILE}"
echo "================================================================================" >> "${SUMMARY_FILE}"
echo "" >> "${SUMMARY_FILE}"

# Process each subset file
for SUBSET in "${SUBSETS[@]}"; do
    SUBSET_FILE="configs/subset_${SUBSET}.txt"
    
    if [ ! -f "${SUBSET_FILE}" ]; then
        echo "WARNING: ${SUBSET_FILE} not found. Skipping..."
        continue
    fi
    
    echo ""
    echo "================================================================================"
    echo "Processing Subset: ${SUBSET}"
    echo "================================================================================"
    echo "" >> "${SUMMARY_FILE}"
    echo "=== ${SUBSET} ===" >> "${SUMMARY_FILE}"
    
    # Read test cases from subset file
    TEST_CASES=($(grep -v '^#' "${SUBSET_FILE}" | grep -v '^$'))
    
    echo "Test cases (${#TEST_CASES[@]}): ${TEST_CASES[@]}"
    echo ""
    
    for VERSION in "${VERSIONS[@]}"; do
        for TEST_CASE in "${TEST_CASES[@]}"; do
            echo ""
            echo "--------------------------------------------------------------------------------"
            echo "Running: ${VERSION} - ${TEST_CASE}"
            echo "--------------------------------------------------------------------------------"
            
            # Log file for this experiment
            EXP_LOG="${LOG_DIR}/${VERSION}_${TEST_CASE}_${TIMESTAMP}.log"
            
            # Record start time
            START_TIME=$(date +%s)
            
            # Run experiment
            echo "Command: python main.py --test_case ${TEST_CASE} --version ${VERSION}"
            echo "Log: ${EXP_LOG}"
            echo ""
            
            if timeout 1800 python main.py --test_case "${TEST_CASE}" --version "${VERSION}" > "${EXP_LOG}" 2>&1; then
                # Success
                END_TIME=$(date +%s)
                DURATION=$((END_TIME - START_TIME))
                
                # Extract F1 score from log
                F1_SCORE=$(grep "Test F1 Score (Weighted):" "${EXP_LOG}" | tail -1 | awk '{print $NF}')
                
                if [ -z "${F1_SCORE}" ]; then
                    F1_SCORE="N/A"
                fi
                
                echo "✓ SUCCESS - F1: ${F1_SCORE} - Duration: ${DURATION}s"
                
                # Add to summary
                echo "[✓] ${VERSION} - ${TEST_CASE}: F1=${F1_SCORE} (${DURATION}s)" >> "${SUMMARY_FILE}"
            else
                # Failure or timeout
                END_TIME=$(date +%s)
                DURATION=$((END_TIME - START_TIME))
                
                # Check if it was a timeout
                if [ $? -eq 124 ]; then
                    echo "✗ TIMEOUT (30 min) - Duration: ${DURATION}s"
                    echo "[✗] ${VERSION} - ${TEST_CASE}: TIMEOUT (${DURATION}s)" >> "${SUMMARY_FILE}"
                else
                    echo "✗ FAILED - Duration: ${DURATION}s"
                    echo "[✗] ${VERSION} - ${TEST_CASE}: FAILED (${DURATION}s)" >> "${SUMMARY_FILE}"
                fi
                
                echo "See log: ${EXP_LOG}"
            fi
            
            # GPU memory check
            echo ""
            echo "GPU Memory:"
            nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
            echo ""
            
            # Small delay between experiments
            sleep 3
        done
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
