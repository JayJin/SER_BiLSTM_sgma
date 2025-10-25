#!/bin/bash

# Test instance weighting functions
cd /workspace/SER_BiLSTM_sgma_crcrm

echo "======================================================================"
echo "Testing Instance Weighting Module"
echo "======================================================================"
echo ""

# Activate venv if exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Run the module's self-test
python3 -m utils.instance_weighting

echo ""
echo "======================================================================"
echo "✓ Instance weighting module test completed"
echo "======================================================================"
