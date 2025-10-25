#!/bin/bash

# Quick Start Script for Curriculum Learning + Instance Weighting
# 
# This script demonstrates the complete workflow:
# 1. Train baseline model (original data only)
# 2. Compute similarity scores
# 3. Train with curriculum learning

set -e  # Exit on error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

echo "======================================================================"
echo "Curriculum Learning + Instance Weighting - Quick Start"
echo "======================================================================"
echo ""

# Configuration
TEST_CASE="${1:-E-06}"  # Default to E-06 if not specified
VERSION="v1.3"
BASELINE_VERSION="v1.3_baseline"
CURRICULUM_VERSION="v1.3_curriculum"

echo "Configuration:"
echo "  Test case: $TEST_CASE"
echo "  Baseline version: $BASELINE_VERSION"
echo "  Curriculum version: $CURRICULUM_VERSION"
echo ""

# Step 1: Check if baseline model exists
BASELINE_MODEL="logs/hybrid_explainable_ser_v1.3/O-01_best_model.pth"

if [ ! -f "$BASELINE_MODEL" ]; then
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "Step 1: Training Baseline Model (O-01)"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""
    echo "Baseline model not found. Training on original data only..."
    echo ""
    
    python main.py \
        --test_case O-01 \
        --version v1.3 \
        --model_variant hybrid_explainable_ser
    
    echo ""
    echo "✓ Baseline model trained successfully"
    echo "  Saved to: $BASELINE_MODEL"
    echo ""
else
    echo "✓ Baseline model found: $BASELINE_MODEL"
    echo ""
fi

# Step 2: Compute similarities
SIMILARITY_FILE="data/similarity_scores_${TEST_CASE}.json"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Step 2: Computing Similarity Scores"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

if [ -f "$SIMILARITY_FILE" ]; then
    echo "⚠ Similarity file already exists: $SIMILARITY_FILE"
    read -p "Recompute? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Using existing similarity scores..."
        SKIP_SIMILARITY=true
    fi
fi

if [ -z "$SKIP_SIMILARITY" ]; then
    echo "Computing similarities for $TEST_CASE..."
    echo ""
    
    python scripts/compute_similarities.py \
        --test_case "$TEST_CASE" \
        --baseline_model "$BASELINE_MODEL" \
        --num_shards $NUM_SHARDS \
        --k_neighbors $K_NEIGHBORS \
        --similarity_metric cosine \
        --output "$SIMILARITY_FILE"
    
    echo ""
    echo "✓ Similarity scores computed"
    echo "  Saved to: $SIMILARITY_FILE"
    echo ""
fi

# Step 3: Curriculum learning
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Step 3: Curriculum Learning Training"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

echo "Starting curriculum learning with preset: $CURRICULUM_PRESET"
echo ""

python main_curriculum.py \
    --test_case "$TEST_CASE" \
    --curriculum_preset "$CURRICULUM_PRESET" \
    --similarity_scores "$SIMILARITY_FILE" \
    --version "v1.0_curriculum_$CURRICULUM_PRESET"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✓ Curriculum Learning Complete!"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "Results:"
echo "  - Logs: logs/curriculum_learning/${CURRICULUM_PRESET}_${TEST_CASE}/"
echo "  - Model: logs/curriculum_learning/${CURRICULUM_PRESET}_${TEST_CASE}/best_model.pth"
echo "  - Wandb: https://wandb.ai/YOUR_ENTITY/SER_Curriculum_Learning"
echo ""
echo "To run with different preset:"
echo "  ./scripts/quick_start.sh $TEST_CASE aggressive"
echo "  ./scripts/quick_start.sh $TEST_CASE gradual"
echo "  ./scripts/quick_start.sh $TEST_CASE probabilistic"
echo ""
