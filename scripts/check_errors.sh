#!/bin/bash
################################################################################
# Check for Errors in Experiment Logs
################################################################################

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$PROJECT_ROOT/logs/subset_experiments"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}Checking for errors in experiment logs...${NC}"
echo ""

# Check for CUDA OOM errors
echo -e "${YELLOW}CUDA Out of Memory errors:${NC}"
CUDA_OOM=$(grep -l "CUDA out of memory" $LOG_DIR/*.log 2>/dev/null)
if [ -n "$CUDA_OOM" ]; then
    echo "$CUDA_OOM" | while read file; do
        echo -e "  ${RED}✗${NC} $(basename $file)"
    done
else
    echo -e "  ${GREEN}None found${NC}"
fi

echo ""

# Check for Python errors
echo -e "${YELLOW}Python Exceptions:${NC}"
PYTHON_ERRORS=$(grep -l "Traceback\|Exception\|Error:" $LOG_DIR/*.log 2>/dev/null | head -10)
if [ -n "$PYTHON_ERRORS" ]; then
    echo "$PYTHON_ERRORS" | while read file; do
        echo -e "  ${RED}✗${NC} $(basename $file)"
        # Show the error
        grep -A 5 "Traceback\|Exception\|Error:" "$file" | head -10
        echo ""
    done
else
    echo -e "  ${GREEN}None found${NC}"
fi

echo ""

# Check for timeouts
echo -e "${YELLOW}Timeouts (from status file):${NC}"
if [ -f "$LOG_DIR/current_status.txt" ]; then
    TIMEOUTS=$(grep "TIMEOUT" "$LOG_DIR/current_status.txt" | tail -10)
    if [ -n "$TIMEOUTS" ]; then
        echo "$TIMEOUTS"
    else
        echo -e "  ${GREEN}None found${NC}"
    fi
else
    echo -e "  ${YELLOW}No status file${NC}"
fi

echo ""

# Check for failed experiments
echo -e "${YELLOW}Failed Experiments (from status file):${NC}"
if [ -f "$LOG_DIR/current_status.txt" ]; then
    FAILED=$(grep "FAILED" "$LOG_DIR/current_status.txt" | tail -10)
    if [ -n "$FAILED" ]; then
        echo "$FAILED"
    else
        echo -e "  ${GREEN}None found${NC}"
    fi
else
    echo -e "  ${YELLOW}No status file${NC}"
fi

echo ""

# Summary
if [ -f "$LOG_DIR/current_status.txt" ]; then
    SUCCESS=$(grep -c "✓.*completed" "$LOG_DIR/current_status.txt" 2>/dev/null || echo 0)
    TIMEOUT=$(grep -c "TIMEOUT" "$LOG_DIR/current_status.txt" 2>/dev/null || echo 0)
    FAILED=$(grep -c "FAILED" "$LOG_DIR/current_status.txt" 2>/dev/null || echo 0)
    
    echo -e "${BLUE}Summary:${NC}"
    echo -e "  ${GREEN}Success: $SUCCESS${NC}"
    echo -e "  ${YELLOW}Timeout: $TIMEOUT${NC}"
    echo -e "  ${RED}Failed: $FAILED${NC}"
fi
