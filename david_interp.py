# TRM Parameter Activity Analysis - COMPLETE
# Run: python parameter_activity_analysis.py
import torch
import torch.nn as nn
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
from typing import Dict, List, Any
import json
import sys
from tqdm import tqdm
sys.path.insert(0, '/workspace/TinyRecursiveModels')
from pretrain import create_model, create_dataloader
from config import PretrainConfig
from dataset.sudoku_dataset import PuzzleDatasetMetadata
from omegaconf import OmegaConf
class ParameterActivityTracker:
    def __init__(self, model: nn.Module):
        self.model = model
        self.parameter_gradients = defaultdict(list)
        self.module_io = defaultdict(list)
        self.hooks = []
        self.current_step = 0
    def register_gradient_hooks(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                def grad_hook(grad, param_name=name):
                    self.parameter_gradients[f"{param_name}_step_{self.current_step}"].append({
                        'grad_norm': grad.norm().item(),
                        'grad_mean': grad.abs().mean().item(),
                        'grad_std': grad.std().item(),
                        'grad_sparsity': (grad.abs() < 1e-8).float().mean().item()
                    })
                    return grad
                param.register_hook(grad_hook)
    def register_forward_hooks(self):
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
    def track_inference_no_gradients(self, batch, max_steps=50):
        self.module_io.clear()
        self.current_step = 0
        self.register_forward_hooks()
        batch = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        with torch.device("cuda"):
            carry = self.model.initial_carry(batch)
        step_data = []
        parameter_snapshots = []
        with torch.inference_mode():
            for step in range(max_steps):
                self.current_step = step
                param_snapshot = self.get_parameter_snapshot()
                parameter_snapshots.append(param_snapshot)
                carry, loss, metrics, preds, all_finish = self.model(
                    carry=carry, batch=batch, return_keys=set()
                )
                step_data.append({
                    'step': step,
                    'loss': loss.item() if loss is not None else None,
                    'converged': all_finish
                })
                if all_finish:
                    break
        self.remove_hooks()
        return {
            'total_steps': step + 1,
            'step_data': step_data,
            'parameter_snapshots': parameter_snapshots,
            'module_io': dict(self.module_io)
        }
    def visualize_parameter_activity_heatmap(self, results, save_path=None, top_k=20):
        param_snapshots = results['parameter_snapshots']
        if not param_snapshots:
            return
        all_params = list(param_snapshots[0].keys())
        activity_matrix = []
        for param_name in all_params:
            activity_across_steps = []
            for snapshot in param_snapshots:
                activity = snapshot[param_name]['mean_abs'] * (1 - snapshot[param_name]['sparsity'])
                activity_across_steps.append(activity)
            avg_activity = np.mean(activity_across_steps)
            activity_matrix.append((param_name, avg_activity, activity_across_steps))
        activity_matrix.sort(key=lambda x: x[1], reverse=True)
        top_params = activity_matrix[:top_k]
        heatmap_data = np.array([p[2] for p in top_params])
        param_labels = [p[0].split('.')[-1] if '.' in p[0] else p[0] for p in top_params]
        plt.figure(figsize=(16, 10))
        sns.heatmap(
            heatmap_data,
            yticklabels=param_labels,
            xticklabels=range(len(param_snapshots)),
            cmap='YlOrRd',
            cbar_kws={'label': 'Parameter Activity'}
        )
        plt.xlabel('Recursive Step', fontsize=12)
        plt.ylabel('Parameter', fontsize=12)
        plt.title(f'Top-{top_k} Most Active Parameters Across Recursive Steps', fontsize=14)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved to {save_path}")
        plt.close()
    def visualize_module_activity(self, results, save_path=None, top_k=15):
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
            label = module_name.split('.')[-1] if '.' in module_name else module_name
            plt.plot(steps, activities, marker='o', label=label, alpha=0.7, linewidth=2)
        plt.xlabel('Recursive Step', fontsize=12)
        plt.ylabel('Activation Norm', fontsize=12)
        plt.title(f'Top-{top_k} Module Activity Across Recursive Steps', fontsize=14)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved to {save_path}")
        plt.close()
    def generate_report(self, results, save_path='parameter_activity_report.json'):
        report = {
            'total_steps': results['total_steps'],
            'step_summary': results['step_data']
        }
        with open(save_path, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"\n{'='*70}")
        print(f"PARAMETER ACTIVITY REPORT")
        print(f"{'='*70}")
        print(f"Total recursive steps: {results['total_steps']}")
        print(f"✓ Report saved to: {save_path}")
        print(f"{'='*70}\n")
        return report
def main():
    CHECKPOINT_PATH = "/workspace/TinyRecursiveModels/checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/trm_mlp/step_78120"
    CONFIG_PATH = "/workspace/TinyRecursiveModels/checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/trm_mlp/all_config.yaml"
    DATA_DIR = "/workspace/TinyRecursiveModels/data/sudoku-extreme-1k-aug-1000"
    OUTPUT_DIR = "/workspace/TinyRecursiveModels/interpretability_results"
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    print("="*70)
    print("TRM PARAMETER ACTIVITY ANALYSIS")
    print("="*70)
    print("\n[1/6] Loading config...")
    config_yaml = OmegaConf.load(CONFIG_PATH)
    config = PretrainConfig(**OmegaConf.to_container(config_yaml, resolve=True))
    print("✓ Config loaded")
    print("\n[2/6] Loading metadata...")
    metadata = PuzzleDatasetMetadata.model_validate_json(
        (Path(DATA_DIR) / "metadata.json").read_text()
    )
    print(f"✓ Metadata loaded")
    print("\n[3/6] Creating model...")
    model, _, _ = create_model(config, metadata, rank=0, world_size=1)
    print(f"\n[4/6] Loading checkpoint...")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location='cuda')
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.cuda()
    model.eval()
    print("✓ Model loaded")
    print("\n[5/6] Initializing tracker...")
    tracker = ParameterActivityTracker(model)
    print("✓ Tracker ready")
    print("\n[6/6] Loading test data...")
    eval_loader = create_dataloader(config, split='test', rank=0, world_size=1, shuffle=False)
    print("✓ Test data loaded")
    print("\n" + "="*70)
    print("ANALYZING SINGLE EXAMPLE")
    print("="*70)
    set_name, batch, _ = next(iter(eval_loader))
    print(f"Processing: {set_name}")
    results = tracker.track_inference_no_gradients(batch, max_steps=50)
    print(f"✓ Completed in {results['total_steps']} steps")
    print("\nGenerating visualizations...")
    tracker.visualize_parameter_activity_heatmap(
        results,
        save_path=f"{OUTPUT_DIR}/parameter_activity_heatmap.png",
        top_k=20
    )
    tracker.visualize_module_activity(
        results,
        save_path=f"{OUTPUT_DIR}/module_activity.png",
        top_k=15
    )
    tracker.generate_report(
        results,
        save_path=f"{OUTPUT_DIR}/parameter_activity_report.json"
    )
    print("\n" + "="*70)
    print(f"ALL RESULTS SAVED TO: {OUTPUT_DIR}")
    print("="*70)
if __name__ == '__main__':
    main()