#!/bin/bash
# Stop running sweep

LOG_DIR="logs/sweep_runs"

echo "=========================================="
echo "Stopping Wandb Sweep"
echo "=========================================="
echo ""

# Find running sweep PIDs
PID_FILES=$(ls -t "$LOG_DIR"/*.pid 2>/dev/null)

if [ -z "$PID_FILES" ]; then
    echo "No sweep PID files found."
    echo ""
    # Check for any wandb agent processes
    WANDB_PIDS=$(ps aux | grep "wandb agent" | grep -v grep | awk '{print $2}')
    if [ -z "$WANDB_PIDS" ]; then
        echo "No wandb agent processes running."
    else
        echo "Found wandb agent processes:"
        ps aux | grep "wandb agent" | grep -v grep
        echo ""
        read -p "Kill these processes? (y/n) " -n 1 -r
        echo ""
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            for pid in $WANDB_PIDS; do
                kill $pid
                echo "✓ Killed process $pid"
            done
        fi
    fi
    exit 0
fi

# Stop each sweep
for pid_file in $PID_FILES; do
    PID=$(cat "$pid_file")
    STATUS_FILE="${pid_file%.pid}.status"
    
    if ps -p $PID > /dev/null 2>&1; then
        echo "Found running sweep:"
        echo "  PID: $PID"
        
        if [ -f "$STATUS_FILE" ]; then
            echo "  Status:"
            cat "$STATUS_FILE" | grep -E "(SWEEP_ID|STARTED)" | sed 's/^/    /'
        fi
        
        echo ""
        read -p "Stop this sweep? (y/n) " -n 1 -r
        echo ""
        
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            kill $PID
            echo "✓ Sent SIGTERM to process $PID"
            
            # Wait a bit
            sleep 2
            
            # Check if still running
            if ps -p $PID > /dev/null 2>&1; then
                echo "⚠ Process still running, sending SIGKILL..."
                kill -9 $PID
                echo "✓ Sent SIGKILL to process $PID"
            fi
            
            # Update status file
            if [ -f "$STATUS_FILE" ]; then
                echo "STATUS=STOPPED" >> "$STATUS_FILE"
                echo "STOPPED=$(date)" >> "$STATUS_FILE"
            fi
            
            echo ""
        else
            echo "Skipped."
            echo ""
        fi
    else
        echo "Process $PID not running (stale PID file)"
        echo ""
    fi
done

echo "=========================================="
echo "Done"
echo "=========================================="
