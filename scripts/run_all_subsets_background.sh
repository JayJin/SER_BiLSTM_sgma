#!/bin/bash
################################################################################
# Background Execution Script for All Subset Experiments
# Runs: baseline -> emodb -> ravdess
################################################################################

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
LOG_DIR="$PROJECT_ROOT/logs/subset_experiments"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
MAIN_LOG="$LOG_DIR/run_all_${TIMESTAMP}.log"
PID_FILE="$LOG_DIR/subset_experiments.pid"
STATUS_FILE="$LOG_DIR/current_status.txt"

# Create log directory
mkdir -p "$LOG_DIR"

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${GREEN}================================================================================================${NC}"
echo -e "${GREEN}Starting All Subset Experiments (Background Mode)${NC}"
echo -e "${GREEN}================================================================================================${NC}"
echo "Start time: $(date)"
echo "Log directory: $LOG_DIR"
echo "Main log: $MAIN_LOG"
echo "PID file: $PID_FILE"
echo ""

# Function to update status
update_status() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$STATUS_FILE"
}

# Function to run experiments for one subset
run_subset() {
    local subset_name=$1
    local subset_file="$PROJECT_ROOT/configs/subset_${subset_name}.txt"
    
    if [ ! -f "$subset_file" ]; then
        echo -e "${RED}Error: $subset_file not found!${NC}"
        return 1
    fi
    
    update_status "Starting $subset_name experiments..."
    
    # Read test cases
    mapfile -t test_cases < <(grep -v '^#' "$subset_file" | grep -v '^$')
    local total_cases=${#test_cases[@]}
    
    echo -e "${BLUE}Processing $subset_name: $total_cases test cases${NC}"
    
    local case_num=0
    for test_case in "${test_cases[@]}"; do
        ((case_num++))
        
        for version in v1.0 v1.1 v1.2 v1.3; do
            update_status "[$subset_name] Running $test_case with $version ($case_num/$total_cases)..."
            
            local exp_log="$LOG_DIR/${version}_${test_case}_${TIMESTAMP}.log"
            
            # Run experiment with timeout (30 minutes per experiment)
            timeout 1800 python "$PROJECT_ROOT/main.py" \
                --test_case "$test_case" \
                --version "$version" \
                >> "$exp_log" 2>&1
            
            local exit_code=$?
            
            if [ $exit_code -eq 0 ]; then
                echo -e "${GREEN}✓${NC} $test_case $version completed"
                update_status "[$subset_name] ✓ $test_case $version completed"
            elif [ $exit_code -eq 124 ]; then
                echo -e "${YELLOW}⏱${NC} $test_case $version timed out (30 min)"
                update_status "[$subset_name] ⏱ $test_case $version TIMEOUT"
            else
                echo -e "${RED}✗${NC} $test_case $version failed (exit code: $exit_code)"
                update_status "[$subset_name] ✗ $test_case $version FAILED (code: $exit_code)"
            fi
        done
    done
    
    update_status "Completed $subset_name experiments."
    echo ""
}

# Main execution
{
    update_status "========== EXPERIMENT STARTED =========="
    
    # Run in order: baseline -> emodb -> ravdess
    run_subset "baseline"
    run_subset "emodb"
    run_subset "ravdess"
    
    update_status "========== ALL EXPERIMENTS COMPLETED =========="
    
    # Generate summary
    echo ""
    echo -e "${GREEN}================================================================================================${NC}"
    echo -e "${GREEN}All Subset Experiments Completed!${NC}"
    echo -e "${GREEN}================================================================================================${NC}"
    echo "End time: $(date)"
    
    # Count results
    local total_success=$(grep -c "✓.*completed" "$STATUS_FILE" || echo 0)
    local total_timeout=$(grep -c "TIMEOUT" "$STATUS_FILE" || echo 0)
    local total_failed=$(grep -c "FAILED" "$STATUS_FILE" || echo 0)
    
    echo ""
    echo "Results Summary:"
    echo -e "  ${GREEN}Success:${NC} $total_success"
    echo -e "  ${YELLOW}Timeout:${NC} $total_timeout"
    echo -e "  ${RED}Failed:${NC} $total_failed"
    echo ""
    
    # Remove PID file
    rm -f "$PID_FILE"
    
} 2>&1 | tee "$MAIN_LOG"
