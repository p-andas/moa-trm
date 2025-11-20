#!/usr/bin/env python3
"""
List all checkpoint files from TRM training runs.
Shows checkpoints from:
- Old MLP runs: sudoku_mlp_h100, sudoku_mlp_h100_test
- New Attention run: trm_att
"""

import os
import glob
import re
from pathlib import Path

BASE_DIR = "checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch"

# Define the run directories to check
RUN_DIRS = [
    "sudoku_mlp_h100",
    "sudoku_mlp_h100_test", 
    "trm_att"
]

def extract_step_number(filename):
    """Extract step number from checkpoint filename."""
    match = re.search(r'step_(\d+)', filename)
    return int(match.group(1)) if match else -1

def list_checkpoints_in_dir(run_dir):
    """List all checkpoint files in a directory."""
    full_path = os.path.join(BASE_DIR, run_dir)
    
    if not os.path.exists(full_path):
        return []
    
    checkpoint_files = glob.glob(os.path.join(full_path, "step_*"))
    
    # Sort by step number
    checkpoints = []
    for ckpt_path in checkpoint_files:
        filename = os.path.basename(ckpt_path)
        step = extract_step_number(filename)
        if step >= 0:
            checkpoints.append((step, filename, ckpt_path))
    
    checkpoints.sort(key=lambda x: x[0])
    return checkpoints

def main():
    print("=" * 80)
    print("TRM TRAINING CHECKPOINTS")
    print("=" * 80)
    print()
    
    total_checkpoints = 0
    
    for run_dir in RUN_DIRS:
        checkpoints = list_checkpoints_in_dir(run_dir)
        
        if checkpoints:
            print(f"UNDER {run_dir}/")
            print(f"   Directory: {os.path.join(BASE_DIR, run_dir)}")
            print(f"   Found {len(checkpoints)} checkpoint(s):")
            
            for step, filename, full_path in checkpoints:
                file_size = os.path.getsize(full_path) / (1024 * 1024)  # Size in MB
                print(f"      • {filename} (step {step:,}, {file_size:.2f} MB)")
            
            if checkpoints:
                latest = checkpoints[-1]
                print(f"   → Latest: {latest[1]} (step {latest[0]:,})")
            
            print()
            total_checkpoints += len(checkpoints)
        else:
            print(f"UNDER {run_dir}/")
            print(f"   Directory: {os.path.join(BASE_DIR, run_dir)}")
            print(f"   No checkpoints found")
            print()
    
    print("=" * 80)
    print(f"Total checkpoints found: {total_checkpoints}")
    print("=" * 80)

if __name__ == "__main__":
    main()
v