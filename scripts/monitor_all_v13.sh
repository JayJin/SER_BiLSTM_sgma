#!/bin/bash

# Monitor both original run and rerun processes

echo "=========================================="
echo "V1.3 Experiment Status Monitor"
echo "$(date)"
echo "=========================================="

echo ""
echo "=== ORIGINAL RUN (E-01 to E-72, R-01 to R-72) ==="
if [ -f /workspace/SER_BiLSTM_sgma/logs/subset_experiments_v13/current_status_v13.txt ]; then
    tail -n 5 /workspace/SER_BiLSTM_sgma/logs/subset_experiments_v13/current_status_v13.txt
else
    echo "Status file not found"
fi

echo ""
echo "=== RERUN (Failed Cases) ==="
if [ -f /workspace/SER_BiLSTM_sgma/logs/subset_experiments_v13/rerun_status.txt ]; then
    tail -n 10 /workspace/SER_BiLSTM_sgma/logs/subset_experiments_v13/rerun_status.txt
else
    echo "Rerun not started yet"
fi

echo ""
echo "=== RUNNING PROCESSES ==="
ps aux | grep -E "python3 main.py|run_v13_only.sh|rerun_failed_cases.sh" | grep -v grep | head -n 5

echo ""
echo "=== GPU STATUS ==="
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=index,name,temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | \
        awk -F', ' '{printf "GPU %s: %s | %s°C | %s%% util | %s/%s MB\n", $1, $2, $3, $4, $5, $6}'
else
    echo "nvidia-smi not available"
fi

echo ""
echo "=== WANDB PROJECT ==="
echo "Project: SER_BiLSTM_SHAP_v1.3"
echo "Check: https://wandb.ai/jvidorca-sungkyunkwan-university/SER_BiLSTM_SHAP_v1.3"

echo ""
echo "=========================================="
echo "To monitor continuously: watch -n 30 ./scripts/monitor_all_v13.sh"
echo "=========================================="
