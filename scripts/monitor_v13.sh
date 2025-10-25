#!/bin/bash
################################################################################
# Monitoring Script for v1.3 Experiments
################################################################################

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$PROJECT_ROOT/logs/subset_experiments_v13"

# Color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

echo -e "${CYAN}================================================================================================${NC}"
echo -e "${CYAN}v1.3 Experiments Monitor${NC}"
echo -e "${CYAN}================================================================================================${NC}"

# Check if experiments are running
if pgrep -f "run_v13_only.sh" > /dev/null; then
    echo -e "${GREEN}Status: RUNNING${NC}"
    PID=$(pgrep -f "run_v13_only.sh")
    echo "PID: $PID"
else
    echo -e "${YELLOW}Status: NOT RUNNING${NC}"
fi

echo ""

# Show current status
if [ -f "$LOG_DIR/current_status_v13.txt" ]; then
    echo -e "${BLUE}Current Progress:${NC}"
    tail -n 20 "$LOG_DIR/current_status_v13.txt"
else
    echo -e "${YELLOW}No status file found${NC}"
fi

echo ""

# Show latest main log
LATEST_LOG=$(ls -t $LOG_DIR/run_v13_*.log 2>/dev/null | head -1)
if [ -n "$LATEST_LOG" ]; then
    echo -e "${BLUE}Latest Log: $LATEST_LOG${NC}"
    echo -e "${CYAN}Last 10 lines:${NC}"
    tail -n 10 "$LATEST_LOG"
else
    echo -e "${YELLOW}No log files found${NC}"
fi

echo ""
echo -e "${CYAN}================================================================================================${NC}"

# Quick stats
if [ -f "$LOG_DIR/current_status_v13.txt" ]; then
    SUCCESS=$(grep -c "✓.*completed" "$LOG_DIR/current_status_v13.txt" 2>/dev/null || echo 0)
    TIMEOUT=$(grep -c "TIMEOUT" "$LOG_DIR/current_status_v13.txt" 2>/dev/null || echo 0)
    FAILED=$(grep -c "FAILED" "$LOG_DIR/current_status_v13.txt" 2>/dev/null || echo 0)
    
    echo -e "${GREEN}Completed: $SUCCESS${NC} | ${YELLOW}Timeout: $TIMEOUT${NC} | ${RED}Failed: $FAILED${NC}"
fi

# GPU status
echo ""
echo -e "${BLUE}GPU Status:${NC}"
nvidia-smi --query-gpu=index,name,temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | \
    awk -F, '{printf "  GPU %s: %s | Temp: %s°C | Util: %s%% | Mem: %s/%s MB\n", $1, $2, $3, $4, $5, $6}'

echo ""
echo -e "${CYAN}Wandb Project: SER_BiLSTM_SHAP_v1.3${NC}"
echo -e "${CYAN}URL: https://wandb.ai/jvidorca-sungkyunkwan-university/SER_BiLSTM_SHAP_v1.3${NC}"
