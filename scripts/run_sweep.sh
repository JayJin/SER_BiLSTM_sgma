#!/bin/bash
# Wandb Sweep Runner for Hybrid Explainable SER
# This script initializes and runs a wandb sweep for O-01 case

set -e

SWEEP_CONFIG="configs/sweep_config.yaml"
SWEEP_COUNT=50  # Number of runs to execute

echo "=========================================="
echo "Wandb Sweep for Hybrid Explainable SER"
echo "=========================================="
echo ""
echo "Target: O-01 (ravdess 100% real)"
echo "Method: Bayesian optimization"
echo "Runs: ${SWEEP_COUNT}"
echo ""

# Check if wandb is logged in
WANDB_CHECK=$(python -c "import wandb; api = wandb.Api(); user = api.viewer; print(user.username if hasattr(user, 'username') else user.email if hasattr(user, 'email') else str(user))" 2>&1)
if [ $? -ne 0 ]; then
    echo "ERROR: Not logged in to wandb"
    echo "Please run: wandb login"
    exit 1
fi
echo "Logged in as: $(echo "$WANDB_CHECK" | tr -d '<>')"

# Check if sweep config exists
if [ ! -f "$SWEEP_CONFIG" ]; then
    echo "ERROR: Sweep config not found: $SWEEP_CONFIG"
    exit 1
fi

# Initialize sweep
echo "Initializing wandb sweep..."
SWEEP_ID=$(wandb sweep --project SER_BiLSTM_SHAP $SWEEP_CONFIG 2>&1 | grep "wandb agent" | awk '{print $NF}')

if [ -z "$SWEEP_ID" ]; then
    echo "ERROR: Failed to create sweep"
    exit 1
fi

echo "Sweep created: $SWEEP_ID"
echo ""
echo "Starting sweep agent..."
echo "This will run $SWEEP_COUNT optimization trials"
echo "Press Ctrl+C to stop"
echo ""

# Run sweep agent
wandb agent --count $SWEEP_COUNT $SWEEP_ID

echo ""
echo "=========================================="
echo "Sweep completed!"
echo "=========================================="
echo ""
echo "View results at: https://wandb.ai/<your-entity>/SER_BiLSTM_SHAP/sweeps/${SWEEP_ID##*/}"
echo ""
