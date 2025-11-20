#!/usr/bin/env python3
"""
Compare TRM MLP vs Attention inference on Sudoku-Extreme test set.

Loads latest checkpoints from trm_att/ and trm_mlp/, runs inference on both,
and outputs detailed comparison metrics including per-puzzle results.
"""

import os
import sys
import glob
import re
import json
import yaml
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Any

import torch
import numpy as np
from tqdm import tqdm

from models.recursive_reasoning.trm import TinyRecursiveReasoningModel_ACTV1


def find_latest_checkpoint(checkpoint_dir: str):
    """
    Find the most recent checkpoint in the checkpoint directory.
    Looks for files matching pattern: step_XXXXX (no extension)
    """
    if not os.path.exists(checkpoint_dir):
        return None, None
    
    # Find all checkpoint files matching pattern: step_XXXXX
    checkpoint_files = glob.glob(os.path.join(checkpoint_dir, "step_*"))
    
    if not checkpoint_files:
        return None, None
    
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
    
    return latest_checkpoint, latest_step


def load_model_from_checkpoint(checkpoint_path: str, config_path: str, device: torch.device):
    """
    Load TRM model from checkpoint and config.
    Checkpoints are saved with EMA weights if EMA was enabled during training.
    """
    print(f"  Loading checkpoint: {os.path.basename(checkpoint_path)}")
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Infer sizes from checkpoint
    embed_key = [k for k in checkpoint.keys() if "embed_tokens.embedding_weight" in k][0]
    puzzle_emb_key = [k for k in checkpoint.keys() if "puzzle_emb.weights" in k][0]
    vocab_size = checkpoint[embed_key].shape[0]
    num_puzzle_identifiers = checkpoint[puzzle_emb_key].shape[0]
    
    # Build model config
    model_config = {
        "batch_size": config["global_batch_size"],
        "seq_len": 81,
        "num_puzzle_identifiers": num_puzzle_identifiers,
        "vocab_size": vocab_size,
        "hidden_size": config["arch"]["hidden_size"],
        "H_cycles": config["arch"]["H_cycles"],
        "L_cycles": config["arch"]["L_cycles"],
        "H_layers": config["arch"]["H_layers"],
        "L_layers": config["arch"]["L_layers"],
        "mlp_t": config["arch"]["mlp_t"],
        "pos_encodings": config["arch"]["pos_encodings"],
        "halt_max_steps": config["arch"]["halt_max_steps"],
        "expansion": config["arch"]["expansion"],
        "num_heads": config["arch"]["num_heads"],
        "forward_dtype": config["arch"]["forward_dtype"],
        "halt_exploration_prob": config["arch"]["halt_exploration_prob"],
        "puzzle_emb_len": config["arch"]["puzzle_emb_len"],
        "puzzle_emb_ndim": config["arch"]["puzzle_emb_ndim"],
        "no_ACT_continue": config["arch"].get("no_ACT_continue", True),
    }
    
    # Initialize model
    model = TinyRecursiveReasoningModel_ACTV1(model_config)
    
    # Clean checkpoint keys (remove wrappers)
    clean_state_dict = {}
    for k, v in checkpoint.items():
        new_k = k.replace("_orig_mod.model.", "").replace("module.", "")
        clean_state_dict[new_k] = v
    
    model.load_state_dict(clean_state_dict, strict=False)
    
    # Move to device
    model = model.to(device)
    model.eval()
    
    # Move buffers to device
    if hasattr(model, "inner"):
        if hasattr(model.inner, "H_init"):
            model.inner.H_init = model.inner.H_init.to(device)
        if hasattr(model.inner, "L_init"):
            model.inner.L_init = model.inner.L_init.to(device)
    
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  ✓ Model loaded ({num_params:.2f}M parameters)")
    
    return model, config


def carry_to_device(carry, device):
    """Move carry structure to device."""
    if hasattr(carry, "inner_carry"):
        ic = carry.inner_carry
        if hasattr(ic, "z_H"):
            ic.z_H = ic.z_H.to(device)
        if hasattr(ic, "z_L"):
            ic.z_L = ic.z_L.to(device)
        carry.inner_carry = ic
    if hasattr(carry, "steps"):
        carry.steps = carry.steps.to(device)
    if hasattr(carry, "halted"):
        carry.halted = carry.halted.to(device)
    if hasattr(carry, "current_data"):
        carry.current_data = {k: v.to(device) for k, v in carry.current_data.items()}
    return carry


def run_inference(model, test_inputs, test_labels, puzzle_identifiers, device, max_steps=16, batch_size=256):
    """
    Run inference on test set and return per-puzzle results.
    
    Returns:
        List of dicts with keys: solved, prediction, steps, puzzle_idx, puzzle_identifier
    """
    results = []
    
    with torch.no_grad():
        for i in tqdm(range(0, len(test_inputs), batch_size), desc="  Running inference", ncols=100):
            batch_inputs = torch.from_numpy(test_inputs[i:i+batch_size]).long().to(device)
            batch_labels = torch.from_numpy(test_labels[i:i+batch_size]).long().to(device)
            batch_identifiers = torch.from_numpy(puzzle_identifiers[i:i+batch_size]).long().to(device)
            
            batch = {
                "inputs": batch_inputs,
                "labels": batch_labels,
                "puzzle_identifiers": batch_identifiers,
            }
            
            # Initialize carry
            carry = model.initial_carry(batch)
            carry = carry_to_device(carry, device)
            
            # Run inference for max_steps
            for step in range(max_steps):
                result = model(carry=carry, batch=batch)
                carry, outputs = result[:2]
            
            # Get predictions
            logits = outputs.get("logits", None)
            preds = torch.argmax(logits, dim=-1) if logits is not None else outputs["preds"]
            
            # Check exact matches (all 81 cells correct)
            exact_matches = (preds == batch_labels).all(dim=1)
            
            # Store results for each puzzle in batch
            batch_size_actual = batch_inputs.size(0)
            for j in range(batch_size_actual):
                puzzle_idx = i + j
                results.append({
                    "puzzle_idx": puzzle_idx,
                    "puzzle_identifier": int(batch_identifiers[j].item()),
                    "solved": bool(exact_matches[j].item()),
                    "prediction": preds[j].cpu().numpy().tolist(),
                    "steps": int(carry.steps[j].item()) if hasattr(carry, "steps") else max_steps,
                })
    
    return results


def calculate_metrics(mlp_results: List[Dict], attn_results: List[Dict], total_puzzles: int):
    """
    Calculate comparison metrics between MLP and Attention models.
    """
    # Individual metrics
    mlp_solved = sum(1 for r in mlp_results if r["solved"])
    attn_solved = sum(1 for r in attn_results if r["solved"])
    mlp_accuracy = mlp_solved / total_puzzles
    attn_accuracy = attn_solved / total_puzzles
    
    mlp_avg_steps = sum(r["steps"] for r in mlp_results) / total_puzzles
    attn_avg_steps = sum(r["steps"] for r in attn_results) / total_puzzles
    
    # Comparison metrics
    mlp_solved_set = {r["puzzle_idx"] for r in mlp_results if r["solved"]}
    attn_solved_set = {r["puzzle_idx"] for r in attn_results if r["solved"]}
    
    attn_only = len(attn_solved_set - mlp_solved_set)
    mlp_only = len(mlp_solved_set - attn_solved_set)
    both_solved = len(mlp_solved_set & attn_solved_set)
    union = len(mlp_solved_set | attn_solved_set)
    neither = total_puzzles - union
    
    return {
        "mlp_accuracy": mlp_accuracy,
        "attn_accuracy": attn_accuracy,
        "mlp_solved": mlp_solved,
        "attn_solved": attn_solved,
        "mlp_avg_steps": mlp_avg_steps,
        "attn_avg_steps": attn_avg_steps,
        "attn_only": attn_only,
        "mlp_only": mlp_only,
        "both_solved": both_solved,
        "union": union,
        "neither": neither,
    }


def main():
    print("=" * 80)
    print("TRM MLP vs ATTENTION INFERENCE COMPARISON")
    print("=" * 80)
    print()
    
    # Setup paths
    BASE_CHECKPOINT_DIR = "checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch"
    MLP_DIR = os.path.join(BASE_CHECKPOINT_DIR, "trm_mlp")
    ATTN_DIR = os.path.join(BASE_CHECKPOINT_DIR, "trm_att")
    TEST_DATA_DIR = "data/sudoku-extreme-1k-aug-1000/test"
    
    # Find latest checkpoints
    print("1. Finding latest checkpoints...")
    mlp_ckpt, mlp_step = find_latest_checkpoint(MLP_DIR)
    attn_ckpt, attn_step = find_latest_checkpoint(ATTN_DIR)
    
    if mlp_ckpt is None:
        raise FileNotFoundError(f"No MLP checkpoint found in {MLP_DIR}")
    if attn_ckpt is None:
        raise FileNotFoundError(f"No Attention checkpoint found in {ATTN_DIR}")
    
    mlp_config_path = os.path.join(MLP_DIR, "all_config.yaml")
    attn_config_path = os.path.join(ATTN_DIR, "all_config.yaml")
    
    if not os.path.exists(mlp_config_path):
        raise FileNotFoundError(f"MLP config not found: {mlp_config_path}")
    if not os.path.exists(attn_config_path):
        raise FileNotFoundError(f"Attention config not found: {attn_config_path}")
    
    print(f"  MLP checkpoint: {os.path.basename(mlp_ckpt)} (step {mlp_step:,})")
    print(f"  Attention checkpoint: {os.path.basename(attn_ckpt)} (step {attn_step:,})")
    print()
    
    # Load test data
    print("2. Loading test data...")
    test_inputs = np.load(os.path.join(TEST_DATA_DIR, "all__inputs.npy"))
    test_labels = np.load(os.path.join(TEST_DATA_DIR, "all__labels.npy"))
    puzzle_identifiers = np.load(os.path.join(TEST_DATA_DIR, "all__puzzle_identifiers.npy"))
    total_puzzles = len(test_inputs)
    print(f"  ✓ Loaded {total_puzzles:,} test puzzles")
    print()
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"3. Using device: {device.type}")
    print()
    
    # Load MLP model
    print("4. Loading MLP model...")
    mlp_model, mlp_config = load_model_from_checkpoint(mlp_ckpt, mlp_config_path, device)
    print()
    
    # Load Attention model
    print("5. Loading Attention model...")
    attn_model, attn_config = load_model_from_checkpoint(attn_ckpt, attn_config_path, device)
    print()
    
    # Run MLP inference
    print("6. Running MLP inference...")
    mlp_results = run_inference(mlp_model, test_inputs, test_labels, puzzle_identifiers, device)
    print()
    
    # Run Attention inference
    print("7. Running Attention inference...")
    attn_results = run_inference(attn_model, test_inputs, test_labels, puzzle_identifiers, device)
    print()
    
    # Calculate metrics
    print("8. Calculating metrics...")
    metrics = calculate_metrics(mlp_results, attn_results, total_puzzles)
    
    # Prepare ground truth for per-puzzle results
    ground_truth_list = [test_labels[i].tolist() for i in range(total_puzzles)]
    
    # Combine results for per-puzzle output
    per_puzzle_results = []
    for i in range(total_puzzles):
        per_puzzle_results.append({
            "puzzle_idx": i,
            "puzzle_identifier": int(puzzle_identifiers[i]),
            "ground_truth": ground_truth_list[i],
            "mlp_solved": mlp_results[i]["solved"],
            "attn_solved": attn_results[i]["solved"],
            "mlp_prediction": mlp_results[i]["prediction"],
            "attn_prediction": attn_results[i]["prediction"],
            "mlp_steps": mlp_results[i]["steps"],
            "attn_steps": attn_results[i]["steps"],
        })
    
    # Prepare output data
    output_data = {
        "metadata": {
            "mlp_checkpoint": mlp_ckpt,
            "attn_checkpoint": attn_ckpt,
            "mlp_step": mlp_step,
            "attn_step": attn_step,
            "total_puzzles": total_puzzles,
            "date": datetime.now().isoformat(),
        },
        "summary": metrics,
        "puzzles": per_puzzle_results,
    }
    
    # Print summary
    print("=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    print()
    print("Individual Model Performance:")
    print(f"  MLP:")
    print(f"    Test Accuracy: {metrics['mlp_accuracy']*100:.2f}%")
    print(f"    Puzzles Solved: {metrics['mlp_solved']:,} / {total_puzzles:,}")
    print(f"    Average Steps: {metrics['mlp_avg_steps']:.2f}")
    print()
    print(f"  Attention:")
    print(f"    Test Accuracy: {metrics['attn_accuracy']*100:.2f}%")
    print(f"    Puzzles Solved: {metrics['attn_solved']:,} / {total_puzzles:,}")
    print(f"    Average Steps: {metrics['attn_avg_steps']:.2f}")
    print()
    print("Comparison Metrics:")
    print(f"  Puzzles solved by BOTH:     {metrics['both_solved']:,} ({metrics['both_solved']/total_puzzles*100:.2f}%)")
    print(f"  Puzzles solved by MLP ONLY: {metrics['mlp_only']:,} ({metrics['mlp_only']/total_puzzles*100:.2f}%)")
    print(f"  Puzzles solved by ATTN ONLY: {metrics['attn_only']:,} ({metrics['attn_only']/total_puzzles*100:.2f}%)")
    print(f"  Puzzles solved by NEITHER:  {metrics['neither']:,} ({metrics['neither']/total_puzzles*100:.2f}%)")
    print()
    print(f"  UNION (total unique solved): {metrics['union']:,} ({metrics['union']/total_puzzles*100:.2f}%)")
    print(f"    → Potential max if combining models: {metrics['union']/total_puzzles*100:.2f}%")
    print()
    print("=" * 80)
    
    # Save results
    inference_dir = "inference"
    os.makedirs(inference_dir, exist_ok=True)
    output_file = os.path.join(inference_dir, "mlp_attn_comparison_results.json")
    output_path = os.path.abspath(output_file)
    print(f"\n9. Saving results to {output_file}...")
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    print(f"  ✓ Results saved ({os.path.getsize(output_file) / (1024*1024):.2f} MB)")
    print()
    print("=" * 80)
    print("Analysis complete!")
    print(f"Per-puzzle results saved to: {output_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()

