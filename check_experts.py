#!/usr/bin/env python3
"""Quick script to check MLP Expert checkpoints."""

import os
import glob
import re

BASE_DIR = "checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/trm_mlp_expert"

if not os.path.exists(BASE_DIR):
    print(f"Directory does not exist: {BASE_DIR}")
    exit(1)

checkpoint_files = glob.glob(os.path.join(BASE_DIR, "step_*"))

if not checkpoint_files:
    print(f"No checkpoints found in {BASE_DIR}")
    exit(0)

# Extract step numbers and sort
checkpoints = []
for ckpt_path in checkpoint_files:
    match = re.search(r'step_(\d+)', os.path.basename(ckpt_path))
    if match:
        step = int(match.group(1))
        file_size = os.path.getsize(ckpt_path) / (1024 * 1024)  # MB
        checkpoints.append((step, os.path.basename(ckpt_path), file_size))

checkpoints.sort(key=lambda x: x[0])

print("=" * 80)
print("MLP EXPERT CHECKPOINTS")
print("=" * 80)
print(f"Directory: {BASE_DIR}")
print(f"Found {len(checkpoints)} checkpoint(s):\n")

for step, filename, size in checkpoints:
    print(f"  • {filename} (step {step:,}, {size:.2f} MB)")

if checkpoints:
    latest = checkpoints[-1]
    print(f"\n→ Latest: {latest[1]} (step {latest[0]:,})")

print("=" * 80)

