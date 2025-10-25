#!/bin/bash
echo "Testing Wandb Login Detection..."
echo ""

# Method 1: Using Python API (current method)
echo "[Method 1] Python API:"
ENTITY=$(python -c "import wandb; api = wandb.Api(); user = api.viewer; print(user.username if hasattr(user, 'username') else user.email if hasattr(user, 'email') else str(user))" 2>&1 | tr -d '<>')
if [ $? -eq 0 ]; then
    echo "✓ Success: $ENTITY"
else
    echo "✗ Failed"
fi

echo ""
echo "Login check complete!"
