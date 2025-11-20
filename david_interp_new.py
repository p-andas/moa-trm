#!/usr/bin/env python3
"""
TRM Parameter Activity Analysis
Tracks which parameters are active at each recursive reasoning step.

Usage:
    python3 parameter_activity_analysis.py --checkpoint trm_att
    python3 parameter_activity_analysis.py --checkpoint trm_mlp
"""

import os
import sys
import glob
import re
import yaml
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, Any

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.recursive_reasoning.trm import TinyRecursiveReasoningModel_ACTV1
from utils.functions import load_model_class


def find_latest_checkpoint(checkpoint_dir: str):
    """Find the most recent checkpoint."""
    if not os.path.exists(checkpoint_dir):
        return None, None
    
    checkpoint_files = glob.glob(os.path.join(checkpoint_dir, "step_*"))
    if not checkpoint_files:
        return None, None
    
    latest_step = -1
    latest_checkpoint = None
    
    for ckpt_path in checkpoint_files:
        match = re.search(r'step_(\d+)', os.path.basename(ckpt_path))
        if match:
            step = int(match.group(1))
            if step > latest_step:
                latest_step = step
                latest_checkpoint = ckpt_path
    
    return latest_checkpoint, latest_step


def normalize_state_dict_key(key: str) -> str:
    """Normalize state dict key by removing wrapper prefixes."""
    key = key.replace("_orig_mod.model.", "model.")
    key = key.replace("module.model.", "model.")
    key = key.replace("_orig_mod.", "")
    key = key.replace("module.", "")
    return key


def load_model_from_checkpoint(checkpoint_path: str, config_path: str, device: torch.device):
    """Load TRM model from checkpoint and config."""
    print(f"Loading checkpoint: {os.path.basename(checkpoint_path)}")
    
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
    
    # Clean checkpoint keys
    clean_state_dict = {}
    for k, v in checkpoint.items():
        new_k = normalize_state_dict_key(k)
        clean_state_dict[new_k] = v
    
    model.load_state_dict(clean_state_dict, strict=False)
    model = model.to(device)
    model.eval()
    
    # Move buffers to device
    if hasattr(model, "inner"):
        if hasattr(model.inner, "H_init"):
            model.inner.H_init = model.inner.H_init.to(device)
        if hasattr(model.inner, "L_init"):
            model.inner.L_init = model.inner.L_init.to(device)
    
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"✓ Model loaded ({num_params:.2f}M parameters)")
    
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


class ParameterActivityTracker:
    """Tracks which parameters are active at each recursive step."""
    
    def __init__(self, model: nn.Module):
        self.model = model
        self.module_io = defaultdict(list)
        self.hooks = []
        self.current_step = 0
        
    def register_forward_hooks(self):
        """Register hooks to track activations."""
        def make_forward_hook(module_name):
            def forward_hook(module, input, output):
                if isinstance(output, torch.Tensor):
                    output_stats = {
                        'mean': output.mean().item(),
                        'std': output.std().item(),
                        'norm': output.norm().item(),
                        'sparsity': (output.abs() < 1e-6).float().mean().item(),
                    }
                else:
                    output_stats = None
                
                self.module_io[f"{module_name}_step_{self.current_step}"].append({
                    'output': output_stats
                })
            return forward_hook
        
        for name, module in self.model.named_modules():
            if len(list(module.children())) == 0:
                handle = module.register_forward_hook(make_forward_hook(name))
                self.hooks.append(handle)
    
    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    def get_parameter_snapshot(self):
        """Take snapshot of all parameter values."""
        snapshot = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                snapshot[name] = {
                    'l2_norm': param.data.norm().item(),
                    'mean_abs': param.data.abs().mean().item(),
                    'std': param.data.std().item(),
                    'sparsity': (param.data.abs() < 1e-6).float().mean().item(),
                    'num_params': param.numel()
                }
        return snapshot
    
    def track_inference(self, test_inputs, test_labels, puzzle_identifiers, device, 
                       num_examples=10, max_steps=16, batch_size=32):
        """Track parameter activity across multiple examples."""
        self.module_io.clear()
        self.register_forward_hooks()
        
        all_parameter_snapshots = []
        
        print(f"\nTracking parameter activity across {num_examples} examples...")
        
        with torch.no_grad():
            for i in tqdm(range(0, min(num_examples * batch_size, len(test_inputs)), batch_size)):
                batch_inputs = torch.from_numpy(test_inputs[i:i+batch_size]).long().to(device)
                batch_labels = torch.from_numpy(test_labels[i:i+batch_size]).long().to(device)
                batch_identifiers = torch.from_numpy(puzzle_identifiers[i:i+batch_size]).long().to(device)
                
                batch = {
                    "inputs": batch_inputs,
                    "labels": batch_labels,
                    "puzzle_identifiers": batch_identifiers,
                }
                
                # Initialize carry
                carry = self.model.initial_carry(batch)
                carry = carry_to_device(carry, device)
                
                # Run inference tracking each step
                for step in range(max_steps):
                    self.current_step = step
                    
                    # Take parameter snapshot
                    param_snapshot = self.get_parameter_snapshot()
                    all_parameter_snapshots.append(param_snapshot)
                    
                    # Forward pass
                    result = self.model(carry=carry, batch=batch)
                    carry = result[0]
                    
                    # Check if converged
                    if hasattr(carry, 'halted') and carry.halted.all():
                        break
        
        self.remove_hooks()
        
        return {
            'parameter_snapshots': all_parameter_snapshots,
            'module_io': dict(self.module_io),
            'total_steps': len(all_parameter_snapshots)
        }
    
    def visualize_parameter_activity_heatmap(self, results, save_path, top_k=20):
        """Create heatmap showing parameter activity."""
        param_snapshots = results['parameter_snapshots']
        if not param_snapshots:
            return
        
        # Aggregate parameter activity across all snapshots
        param_activity = defaultdict(list)
        for snapshot in param_snapshots:
            for param_name, metrics in snapshot.items():
                activity = metrics['mean_abs'] * (1 - metrics['sparsity'])
                param_activity[param_name].append(activity)
        
        # Average across steps
        param_avg_activity = {
            name: np.mean(activities) for name, activities in param_activity.items()
        }
        
        # Get top-k parameters
        top_params = sorted(param_avg_activity.items(), key=lambda x: x[1], reverse=True)[:top_k]
        top_param_names = [p[0] for p in top_params]
        
        # Create matrix for heatmap
        num_steps = len(param_snapshots)
        matrix = np.zeros((len(top_param_names), num_steps))
        
        for step_idx, snapshot in enumerate(param_snapshots):
            for param_idx, param_name in enumerate(top_param_names):
                if param_name in snapshot:
                    activity = snapshot[param_name]['mean_abs'] * (1 - snapshot[param_name]['sparsity'])
                    matrix[param_idx, step_idx] = activity
        
        # Plot
        plt.figure(figsize=(16, 10))
        sns.heatmap(
            matrix,
            yticklabels=[p.split('.')[-1] for p in top_param_names],
            xticklabels=[f"{i}" if i % 5 == 0 else "" for i in range(num_steps)],
            cmap='YlOrRd',
            cbar_kws={'label': 'Parameter Activity'}
        )
        plt.xlabel('Recursive Step', fontsize=12)
        plt.ylabel('Parameter', fontsize=12)
        plt.title(f'Top-{top_k} Parameter Activity Across Recursive Steps', fontsize=14)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved to {save_path}")
    
    def visualize_module_activity(self, results, save_path, top_k=15):
        """Visualize module activity."""
        module_io = results.get('module_io', {})
        if not module_io:
            return
        
        module_step_activity = defaultdict(lambda: defaultdict(list))
        
        for key, io_list in module_io.items():
            parts = key.rsplit('_step_', 1)
            if len(parts) == 2:
                module_name = parts[0]
                step = int(parts[1])
                
                for io_info in io_list:
                    if io_info['output'] is not None:
                        module_step_activity[module_name][step].append(io_info['output']['norm'])
        
        module_avg_activity = {}
        for module, steps in module_step_activity.items():
            module_avg_activity[module] = {s: np.mean(norms) for s, norms in steps.items()}
        
        avg_activities = {m: np.mean(list(steps.values())) 
                          for m, steps in module_avg_activity.items()}
        top_modules = sorted(avg_activities.items(), key=lambda x: x[1], reverse=True)[:top_k]
        top_module_names = [m[0] for m in top_modules]
        
        plt.figure(figsize=(16, 8))
        for module_name in top_module_names:
            steps = sorted(module_avg_activity[module_name].keys())
            activities = [module_avg_activity[module_name][s] for s in steps]
            label = module_name.split('.')[-1]
            plt.plot(steps, activities, marker='o', label=label, alpha=0.7, linewidth=2)
        
        plt.xlabel('Recursive Step', fontsize=12)
        plt.ylabel('Activation Norm', fontsize=12)
        plt.title(f'Top-{top_k} Module Activity', fontsize=14)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved to {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='trm_att',
                       help='Checkpoint name (trm_att or trm_mlp)')
    parser.add_argument('--num_examples', type=int, default=10,
                       help='Number of examples to analyze')
    parser.add_argument('--max_steps', type=int, default=16,
                       help='Maximum inference steps')
    args = parser.parse_args()
    
    print("="*80)
    print("TRM PARAMETER ACTIVITY ANALYSIS")
    print("="*80)
    
    # Setup paths
    BASE_DIR = "checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch"
    checkpoint_dir = os.path.join(BASE_DIR, args.checkpoint)
    config_path = os.path.join(checkpoint_dir, "all_config.yaml")
    test_data_dir = "data/sudoku-extreme-1k-aug-1000/test"
    output_dir = f"interpretability_results/{args.checkpoint}"
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Find checkpoint
    checkpoint_path, step = find_latest_checkpoint(checkpoint_dir)
    if checkpoint_path is None:
        raise FileNotFoundError(f"No checkpoint found in {checkpoint_dir}")
    
    print(f"\nCheckpoint: {os.path.basename(checkpoint_path)} (step {step:,})")
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Load model
    print("\nLoading model...")
    model, config = load_model_from_checkpoint(checkpoint_path, config_path, device)
    
    # Load test data
    print("\nLoading test data...")
    test_inputs = np.load(os.path.join(test_data_dir, "all__inputs.npy"))
    test_labels = np.load(os.path.join(test_data_dir, "all__labels.npy"))
    puzzle_identifiers = np.load(os.path.join(test_data_dir, "all__puzzle_identifiers.npy"))
    print(f"✓ Loaded {len(test_inputs):,} test examples")
    
    # Track parameter activity
    tracker = ParameterActivityTracker(model)
    results = tracker.track_inference(
        test_inputs, test_labels, puzzle_identifiers, device,
        num_examples=args.num_examples,
        max_steps=args.max_steps
    )
    
    print(f"\n✓ Tracked {results['total_steps']} inference steps")
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    tracker.visualize_parameter_activity_heatmap(
        results,
        save_path=f"{output_dir}/parameter_activity_heatmap.png",
        top_k=20
    )
    
    tracker.visualize_module_activity(
        results,
        save_path=f"{output_dir}/module_activity.png",
        top_k=15
    )
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"Results saved to: {output_dir}/")
    print(f"  - parameter_activity_heatmap.png")
    print(f"  - module_activity.png")
    print("="*80)


if __name__ == "__main__":
    main()