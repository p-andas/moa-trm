#!/usr/bin/env python3
"""
Training script for Mixture-of-Architectures TRM on Sudoku-Extreme.
Auto-resumes from latest checkpoint if training crashes.

Checkpoints are saved to: checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/moa_trm/
Checkpoint naming: step_{step_number}
"""

import os
import glob
import re
from pathlib import Path


def find_latest_checkpoint(checkpoint_dir="checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/moa_trm"):
    """
    Find the most recent checkpoint in the checkpoint directory.
    Looks for files matching pattern: step_XXXXX (no extension)
    """
    if not os.path.exists(checkpoint_dir):
        return None
    
    # Find all checkpoint files matching pattern: step_XXXXX
    checkpoint_files = glob.glob(os.path.join(checkpoint_dir, "step_*"))
    
    if not checkpoint_files:
        return None
    
    # Extract step numbers and find the latest
    latest_step = -1
    latest_checkpoint = None
    
    for ckpt_path in checkpoint_files:
        # Extract step number from filename like "step_5000"
        match = re.search(r'step_(\d+)', os.path.basename(ckpt_path))
        if match:
            step = int(match.group(1))
            if step > latest_step:
                latest_step = step
                latest_checkpoint = ckpt_path
    
    return latest_checkpoint


def main():
    # Ensure we're in the project root directory
    # This script should be run from the project root (TinyRecursiveModels/)
    script_dir = Path(__file__).parent.resolve()
    os.chdir(script_dir)
    
    # Try resuming from latest checkpoint if exists
    # Disable torch.compile for MoA as it struggles with dynamic routing shapes
    os.environ["DISABLE_COMPILE"] = "1"
    latest_ckpt = find_latest_checkpoint()
    
    if latest_ckpt:
        print(f"\n{'='*80}")
        print(f"RESUMING FROM CHECKPOINT")
        print(f"Checkpoint: {latest_ckpt}")
        print(f"{'='*80}\n")
        resume_flag = f"+load_checkpoint={latest_ckpt}"
    else:
        print(f"\n{'='*80}")
        print(f"STARTING NEW TRAINING")
        print(f"Checkpoint directory: checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/moa_trm")
        print(f"{'='*80}\n")
        resume_flag = ""
    
    # Training command - MoA TRM on Sudoku
    # Uses MoA/pretrain.py with MoA/config/cfg_pretrain.yaml
    # Note: config_path is set in the decorator, so we don't need --config-path here
    command = (
        "python MoA/pretrain.py "
        "data_paths='[data/sudoku-extreme-1k-aug-1000]' "
        "evaluators='[]' "
        "epochs=60000 "  # MoA config uses 120k epochs
        "eval_interval=5000 "
        "lr=1e-4 "
        "puzzle_emb_lr=1e-2 "
        "weight_decay=0.1 "
        "puzzle_emb_weight_decay=0.1 "
        "beta1=0.9 "
        "beta2=0.95 "
        "lr_warmup_steps=2000 "
        "lr_min_ratio=1.0 "
        "global_batch_size=768 "
        "seed=42 "
        "ema=True "
        "ema_rate=0.999 "
        "arch.L_layers=2 "  # 2 layers as per TRM paper
        "arch.H_cycles=3 "  # T=3
        "arch.L_cycles=6 "  # n=6
        "arch.hidden_size=512 "
        "arch.expansion=4 "
        "arch.num_heads=8 "
        "arch.halt_max_steps=16 "
        "arch.halt_exploration_prob=0.1 "
        "arch.ahead_hidden_dim=512 "
        "arch.ahead_dropout=0.1 "
        f"{resume_flag} "
        "+run_name=moa_trm"
    )
    
    # Run training
    os.system(command)
    
    print("\n" + "="*80)
    print("MoA TRM training started (or resumed) on Sudoku dataset.")
    print("Checkpoints are saved under: checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/moa_trm/")
    print("If training crashes, just rerun this script — it will auto-resume from the last checkpoint.")
    print("="*80)


if __name__ == "__main__":
    main()

