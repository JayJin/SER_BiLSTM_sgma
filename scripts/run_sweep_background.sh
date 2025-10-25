#!/bin/bash
# Background Sweep Runner
# This script runs wandb sweep in background with logging

SWEEP_ID="$1"
COUNT="${2:-50}"  # Default 50 runs
LOG_DIR="logs/sweep_runs"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="${LOG_DIR}/sweep_${TIMESTAMP}.log"
PID_FILE="${LOG_DIR}/sweep_${TIMESTAMP}.pid"

# Create log directory
mkdir -p "$LOG_DIR"

# Check if sweep ID provided
if [ -z "$SWEEP_ID" ]; then
    echo "Usage: $0 <sweep_id> [count]"
    echo ""
    echo "Example:"
    echo "  $0 jvidorca-sungkyunkwan-university/SER_BiLSTM_SHAP/abc123 50"
    echo ""
    echo "To create a sweep first, run:"
    echo "  wandb sweep --project SER_BiLSTM_SHAP configs/sweep_config.yaml"
    exit 1
fi

echo "=========================================="
echo "Starting Wandb Sweep in Background"
echo "=========================================="
echo "Sweep ID: $SWEEP_ID"
echo "Count: $COUNT runs"
echo "Log file: $LOG_FILE"
echo "PID file: $PID_FILE"
echo ""

# Run sweep agent in background
nohup wandb agent --count $COUNT $SWEEP_ID > "$LOG_FILE" 2>&1 &
SWEEP_PID=$!

# Save PID
echo $SWEEP_PID > "$PID_FILE"

echo "✓ Sweep started in background"
echo "  PID: $SWEEP_PID"
echo ""
echo "Monitor progress:"
echo "  tail -f $LOG_FILE"
echo ""
echo "Check process:"
echo "  ps -p $SWEEP_PID"
echo ""
echo "Stop sweep:"
echo "  kill $SWEEP_PID"
echo "  # or"
echo "  ./scripts/stop_sweep.sh"
echo ""
echo "=========================================="

# Create a status file
cat > "${LOG_DIR}/sweep_${TIMESTAMP}.status" << EOF
SWEEP_ID=$SWEEP_ID
PID=$SWEEP_PID
COUNT=$COUNT
LOG_FILE=$LOG_FILE
STARTED=$(date)
STATUS=RUNNING
EOF

echo "Status saved to: ${LOG_DIR}/sweep_${TIMESTAMP}.status"
