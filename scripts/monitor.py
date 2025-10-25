"""
Monitor running background processes
"""
import os
import glob
import argparse
from datetime import datetime


def find_running_processes():
    """Find all running background processes"""
    pid_files = glob.glob("/workspace/SER_BiLSTM_sgma/logs/.running_*.pid")
    
    running = []
    
    for pid_file in pid_files:
        with open(pid_file, 'r') as f:
            lines = f.readlines()
        
        info = {}
        for line in lines:
            if '=' in line:
                key, value = line.strip().split('=', 1)
                info[key] = value
        
        # Check if process is actually running
        pid = int(lines[0].strip())
        
        try:
            os.kill(pid, 0)  # Check if process exists
            is_running = True
        except OSError:
            is_running = False
        
        if is_running:
            running.append({
                'pid': pid,
                'pid_file': pid_file,
                **info
            })
    
    return running


def monitor_current_progress(pid_info):
    """Monitor current progress of a running process"""
    current_case = pid_info.get('current', 'Not started')
    
    # Find latest log file for this case
    model = pid_info.get('model', 'unknown')
    version = pid_info.get('version', 'unknown')
    
    log_dir = f"/workspace/SER_BiLSTM_sgma/logs/{model}_{version}"
    
    if os.path.exists(log_dir):
        # Find most recent log file with current case
        log_files = glob.glob(f"{log_dir}/*{current_case}*.log")
        
        if log_files:
            latest_log = max(log_files, key=os.path.getmtime)
            
            # Read last 20 lines
            with open(latest_log, 'r') as f:
                lines = f.readlines()
            
            print(f"\n  Latest log: {os.path.basename(latest_log)}")
            print("  " + "-"*76)
            
            # Show last epoch info
            for line in lines[-20:]:
                if 'Epoch' in line or 'Test' in line or 'F1' in line:
                    print(f"  {line.rstrip()}")


def main():
    parser = argparse.ArgumentParser(description="Monitor background processes")
    parser.add_argument("--detail", action="store_true",
                       help="Show detailed progress")
    
    args = parser.parse_args()
    
    running = find_running_processes()
    
    if not running:
        print("No running background processes found.")
        return
    
    print("="*80)
    print("Running Background Processes")
    print("="*80)
    
    for proc in running:
        print(f"\nPID: {proc['pid']}")
        print(f"  Subset: {proc.get('subset', 'N/A')}")
        print(f"  Model: {proc.get('model', 'N/A')}")
        print(f"  Version: {proc.get('version', 'N/A')}")
        print(f"  Started: {proc.get('started', 'N/A')}")
        print(f"  Current case: {proc.get('current', 'Not started')}")
        
        if args.detail:
            monitor_current_progress(proc)
        
        print(f"\n  To kill: kill {proc['pid']}")
        print("-"*80)


if __name__ == "__main__":
    main()
