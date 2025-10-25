"""
Background runner for multiple test cases
"""
import os
import sys
import argparse
import json
import subprocess
import time
from datetime import datetime
from typing import List

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class BackgroundRunner:
    """Manage background execution of multiple test cases"""
    
    def __init__(self, subset_file: str, model_variant: str, version: str,
                 config_dir: str = "/workspace/SER_BiLSTM_sgma/configs"):
        self.subset_file = subset_file
        self.model_variant = model_variant
        self.version = version
        self.config_dir = config_dir
        
        # Load test cases
        subset_path = os.path.join(config_dir, subset_file)
        if not os.path.exists(subset_path):
            raise FileNotFoundError(f"Subset file not found: {subset_path}")
        
        with open(subset_path, 'r') as f:
            self.test_cases = [line.strip() for line in f if line.strip()]
        
        # PID tracking
        self.pid_file = f"/workspace/SER_BiLSTM_sgma/logs/.running_{os.path.basename(subset_file)}.pid"
        
    def run(self):
        """Run all test cases sequentially"""
        print("="*80)
        print(f"Background Runner Started")
        print(f"  Subset: {self.subset_file}")
        print(f"  Model: {self.model_variant}")
        print(f"  Version: {self.version}")
        print(f"  Test cases: {len(self.test_cases)}")
        print(f"  PID: {os.getpid()}")
        print("="*80)
        
        # Save PID
        with open(self.pid_file, 'w') as f:
            f.write(f"{os.getpid()}\n")
            f.write(f"subset={self.subset_file}\n")
            f.write(f"model={self.model_variant}\n")
            f.write(f"version={self.version}\n")
            f.write(f"started={datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        print(f"\nPID file saved: {self.pid_file}")
        print("")
        
        # Run each test case
        results = []
        
        for i, test_case in enumerate(self.test_cases, 1):
            print(f"[{i}/{len(self.test_cases)}] Running test case: {test_case}")
            print("-"*80)
            
            # Update PID file with current test case
            with open(self.pid_file, 'a') as f:
                f.write(f"current={test_case}\n")
            
            start_time = time.time()
            
            try:
                # Run main.py for this test case
                cmd = [
                    sys.executable,
                    "/workspace/SER_BiLSTM_sgma/main.py",
                    "--test-case", test_case,
                    "--version", self.version,
                    "--model-variant", self.model_variant
                ]
                
                result = subprocess.run(
                    cmd,
                    capture_output=False,
                    text=True
                )
                
                elapsed = time.time() - start_time
                status = "SUCCESS" if result.returncode == 0 else "FAILED"
                
                results.append({
                    'test_case': test_case,
                    'status': status,
                    'elapsed_time': elapsed,
                    'return_code': result.returncode
                })
                
                print(f"Completed: {test_case} ({status}) - {elapsed:.1f}s")
                
            except Exception as e:
                elapsed = time.time() - start_time
                print(f"Error running {test_case}: {str(e)}")
                
                results.append({
                    'test_case': test_case,
                    'status': 'ERROR',
                    'elapsed_time': elapsed,
                    'error': str(e)
                })
            
            print("")
        
        # Summary
        print("="*80)
        print("All test cases completed!")
        print("-"*80)
        
        for result in results:
            status_symbol = "✓" if result['status'] == "SUCCESS" else "✗"
            print(f"{status_symbol} {result['test_case']}: {result['status']} ({result['elapsed_time']:.1f}s)")
        
        print("="*80)
        
        # Remove PID file
        if os.path.exists(self.pid_file):
            os.remove(self.pid_file)
        
        print(f"\nBackground runner finished")


def main():
    parser = argparse.ArgumentParser(description="Run multiple test cases in background")
    parser.add_argument("--subsets", type=str, required=True,
                       help="Subset file (e.g., subset_baseline.txt)")
    parser.add_argument("--model-variant", type=str, default="bilstm_mha_shap",
                       help="Model variant")
    parser.add_argument("--version", type=str, default="v1.0",
                       help="Model version")
    
    args = parser.parse_args()
    
    runner = BackgroundRunner(
        subset_file=args.subsets,
        model_variant=args.model_variant,
        version=args.version
    )
    
    runner.run()


if __name__ == "__main__":
    main()
