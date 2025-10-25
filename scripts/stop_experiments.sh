#!/bin/bash
################################################################################
# Stop All Background Experiments
################################################################################

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${YELLOW}Stopping all subset experiments...${NC}"

# Find all related processes
PIDS=$(pgrep -f "run_all_subsets_background.sh|main.py --test_case")

if [ -z "$PIDS" ]; then
    echo -e "${GREEN}No running experiments found${NC}"
    exit 0
fi

echo "Found processes: $PIDS"

# Ask for confirmation
read -p "Are you sure you want to stop all experiments? (y/N): " -n 1 -r
echo
if [[ ! $REPL =~ ^[Yy]$ ]]; then
    echo "Cancelled"
    exit 0
fi

# Kill processes
for pid in $PIDS; do
    echo "Killing process $pid..."
    kill -9 $pid 2>/dev/null
done

# Clean up PID file
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
rm -f "$PROJECT_ROOT/logs/subset_experiments/subset_experiments.pid"

echo -e "${GREEN}All experiments stopped${NC}"

# Show final status
if [ -f "$PROJECT_ROOT/logs/subset_experiments/current_status.txt" ]; then
    echo ""
    echo "Last status:"
    tail -n 5 "$PROJECT_ROOT/logs/subset_experiments/current_status.txt"
fi
