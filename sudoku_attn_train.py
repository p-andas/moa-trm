#!/usr/bin/env python3
"""
Training script for TRM Attention on Sudoku-Extreme.
Auto-resumes from latest checkpoint if runpod crashes.

Checkpoints are saved to: checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/trm_att/
Checkpoint naming: step_{step_number}
"""

import os
import glob
import re


def find_latest_checkpoint(checkpoint_dir="checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/trm_att"):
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
    # Try resuming from latest checkpoint if exists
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
        print(f"Checkpoint directory: checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/trm_att")
        print(f"{'='*80}\n")
        resume_flag = ""
    
    # Training command - TRM Attention on Sudoku (based on TRM paper Section 6)
    command = (
        "python pretrain.py "
        "arch=trm "  # Standard TRM (not single-z, not MLP)
        "data_paths='[data/sudoku-extreme-1k-aug-1000]' "
        "evaluators='[]' "
        "epochs=60000 "  # Paper says 60k epochs
        "eval_interval=5000 "
        "lr=1e-4 "
        "puzzle_emb_lr=1e-4 "
        "weight_decay=1.0 "
        "puzzle_emb_weight_decay=1.0 "
        "beta1=0.9 "
        "beta2=0.95 "
        "lr_warmup_steps=2000 "  # Paper says 2K iterations
        "global_batch_size=768 "
        "arch.L_layers=2 "  # 2 layers as per paper
        "arch.H_cycles=3 "  # T=3
        "arch.L_cycles=6 "  # n=6
        "arch.hidden_size=512 "
        "arch.expansion=4 "
        "arch.num_heads=8 "
        "arch.pos_encodings=rope "  # Attention uses RoPE (not 'none')
        "arch.mlp_t=False "  # Use attention, not MLP
        "ema=True "  # Paper uses EMA
        "ema_rate=0.999 "  # Paper says 0.999
        f"{resume_flag} "
        "+run_name=trm_att"
    )
    
    # Run training
    os.system(command)
    
    print("\n" + "="*80)
    print("TRM Attention training started (or resumed) on Sudoku dataset.")
    print("Checkpoints are saved under: checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/trm_att/")
    print("If training crashes, just rerun this script — it will auto-resume from the last checkpoint.")
    print("="*80)


if __name__ == "__main__":
    main()
