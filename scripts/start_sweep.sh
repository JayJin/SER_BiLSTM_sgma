#!/bin/bash
# Quick Start Guide for Wandb Sweep
# Run hyperparameter optimization for O-01 case
echo "Python path: $(which python)"

echo "=============================================="
echo "Wandb Sweep Quick Start"
echo "Hybrid Explainable SER - O-01 Optimization"
echo "=============================================="
echo ""

# Check current directory
if [ ! -f "main.py" ]; then
    echo "ERROR: Please run this script from /workspace/SER_BiLSTM_sgma directory"
    exit 1
fi

# Step 1: Check wandb login
echo "[1/5] Checking wandb authentication..."
WANDB_CHECK=$(python -c "import wandb; api = wandb.Api(); user = api.viewer; print(user.username if hasattr(user, 'username') else user.email if hasattr(user, 'email') else str(user))" 2>&1)
if [ $? -eq 0 ]; then
    ENTITY=$(echo "$WANDB_CHECK" | tr -d '<>')
    echo "✓ Logged in as: $ENTITY"
else
    echo "✗ Not logged in to wandb"
    echo ""
    echo "Please run: wandb login"
    echo "Then try again."
    exit 1
fi

# Step 2: Verify data files
echo ""
echo "[2/5] Verifying data files..."
if [ ! -d "/workspace/feature_exports/mfcc39new-global/real/ravdess" ]; then
    echo "✗ RAVDESS feature files not found"
    exit 1
fi
echo "✓ RAVDESS features found"

if [ ! -f "shap_by_emotion.csv" ]; then
    echo "✗ SHAP values file not found"
    exit 1
fi
echo "✓ SHAP values found"

# Step 3: Check GPU
echo ""
echo "[3/5] Checking GPU availability..."
if command -v nvidia-smi &> /dev/null; then
    GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
    if [ $GPU_COUNT -gt 0 ]; then
        echo "✓ GPU available: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
    else
        echo "⚠ No GPU detected (training will be slow on CPU)"
    fi
else
    echo "⚠ nvidia-smi not found (cannot verify GPU)"
fi

# Step 4: Confirm sweep parameters
echo ""
echo "[4/5] Sweep Configuration:"
echo "  - Target: O-01 (RAVDESS 100% real)"
echo "  - Method: Bayesian Optimization"
echo "  - Runs: 50 trials"
echo "  - Estimated time: 25-50 hours (GPU)"
echo "  - Config: configs/sweep_config.yaml"
echo ""

read -p "Ready to start sweep? (y/n) " -n 1 -r
echo ""
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Cancelled."
    exit 0
fi

# Step 5: Initialize and run sweep
echo ""
echo "[5/5] Starting wandb sweep..."
echo ""

# Create sweep
SWEEP_OUTPUT=$(wandb sweep --project SER_BiLSTM_SHAP configs/sweep_config.yaml 2>&1)
echo "$SWEEP_OUTPUT"

# Extract sweep ID
SWEEP_ID=$(echo "$SWEEP_OUTPUT" | grep -oP 'wandb agent \K[^ ]+' | tail -1)

if [ -z "$SWEEP_ID" ]; then
    echo ""
    echo "✗ Failed to create sweep"
    echo "Check the output above for errors"
    exit 1
fi

echo ""
echo "✓ Sweep created: $SWEEP_ID"
echo ""
echo "=============================================="
echo "Sweep is now running!"
echo "=============================================="
echo ""
echo "Monitor progress:"
echo "  - Wandb UI: https://wandb.ai/$ENTITY/SER_BiLSTM_SHAP/sweeps/${SWEEP_ID##*/}"
echo "  - Local logs: logs/O-01/*.log"
echo ""
echo "To stop sweep: Press Ctrl+C"
echo ""
echo "After completion, analyze results:"
echo "  python scripts/analyze_sweep.py \\"
echo "    --entity $ENTITY \\"
echo "    --project SER_BiLSTM_SHAP \\"
echo "    --sweep_id ${SWEEP_ID##*/}"
echo ""
echo "=============================================="
echo ""

# Run sweep agent
wandb agent --count 50 $SWEEP_ID

echo ""
echo "=============================================="
echo "Sweep completed!"
echo "=============================================="
