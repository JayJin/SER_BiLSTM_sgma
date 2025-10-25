#!/bin/bash
# Monitor running sweep

LOG_DIR="logs/sweep_runs"

echo "=========================================="
echo "Monitoring Wandb Sweep"
echo "=========================================="
echo ""

# Find most recent status file
STATUS_FILE=$(ls -t "$LOG_DIR"/*.status 2>/dev/null | head -1)

if [ -z "$STATUS_FILE" ]; then
    echo "No sweep status files found."
    exit 0
fi

echo "Latest Sweep Status:"
echo "-------------------"
cat "$STATUS_FILE"
echo ""

# Get PID from status file
PID=$(grep "^PID=" "$STATUS_FILE" | cut -d'=' -f2)
LOG_FILE=$(grep "^LOG_FILE=" "$STATUS_FILE" | cut -d'=' -f2)

if [ -n "$PID" ]; then
    if ps -p $PID > /dev/null 2>&1; then
        echo "✓ Sweep is RUNNING (PID: $PID)"
        echo ""
        echo "Process info:"
        ps -p $PID -o pid,ppid,cmd,%cpu,%mem,etime
        echo ""
    else
        echo "✗ Sweep process not found (PID: $PID)"
        echo "  Process may have completed or crashed"
        echo ""
    fi
fi

if [ -n "$LOG_FILE" ] && [ -f "$LOG_FILE" ]; then
    echo "Recent log output (last 20 lines):"
    echo "-----------------------------------"
    tail -20 "$LOG_FILE"
    echo ""
    echo "To follow logs in real-time:"
    echo "  tail -f $LOG_FILE"
fi

echo ""
echo "=========================================="
