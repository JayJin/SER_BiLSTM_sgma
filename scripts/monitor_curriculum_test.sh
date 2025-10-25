#!/bin/bash

# Monitor curriculum test progress

LOG_DIR="/workspace/SER_BiLSTM_sgma_crcrm/logs/curriculum_test"
STATUS_FILE="${LOG_DIR}/test_status.txt"

clear
echo "======================================================================"
echo "Curriculum Learning Test - Monitor"
echo "$(date)"
echo "======================================================================"
echo ""

# Check if test is running
if ps aux | grep -q "[r]un_curriculum_test.sh"; then
    echo "Status: RUNNING ✓"
else
    echo "Status: NOT RUNNING"
fi

echo ""
echo "=== Progress ==="
if [ -f "$STATUS_FILE" ]; then
    tail -n 20 "$STATUS_FILE"
else
    echo "Status file not created yet..."
fi

echo ""
echo "=== GPU Status ==="
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=index,name,temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | \
        awk -F', ' '{printf "GPU %s: %s°C | %s%% util | %s/%s MB (%.1f%%)\n", $1, $3, $4, $5, $6, ($5/$6)*100}'
else
    echo "nvidia-smi not available"
fi

echo ""
echo "=== Recent Logs ==="
LATEST_LOG=$(ls -t ${LOG_DIR}/v1.3_test_*.log 2>/dev/null | head -1)
if [ -n "$LATEST_LOG" ]; then
    echo "Latest: $(basename $LATEST_LOG)"
    tail -n 10 "$LATEST_LOG" | sed 's/^/  /'
else
    echo "No test logs yet"
fi

echo ""
echo "=== Commands ==="
echo "  Full status: cat $STATUS_FILE"
echo "  All logs: ls -lh ${LOG_DIR}/*.log"
echo "  Monitor continuously: watch -n 10 $0"
echo "======================================================================"
