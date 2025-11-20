import copy
import csv
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

import hydra
import torch
import torch.distributed as dist
import tqdm
import wandb
from omegaconf import DictConfig

# Enable TensorFloat32 for faster float32 matrix multiplications on Ampere+ GPUs
torch.set_float32_matmul_precision('high')

# Add parent directory to path to import root pretrain module
# This prevents circular import when running MoA/pretrain.py directly
parent_dir = Path(__file__).parent.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

from pretrain import (
    PretrainConfig,
    TrainState,
    create_dataloader,
    create_evaluators,
    create_model,
    evaluate,
    load_synced_config,
    save_code_and_config,
    save_train_state,
    train_batch,
)
from models.ema import EMAHelper


class LossLandscapeTracker:
    """Tracks and saves loss landscape metrics for research analysis."""
    
    def __init__(self, checkpoint_path: str):
        self.checkpoint_path = checkpoint_path
        self.metrics_history = []
        if checkpoint_path:
            os.makedirs(checkpoint_path, exist_ok=True)
            self.csv_path = os.path.join(checkpoint_path, "loss_landscape.csv")
            self.json_path = os.path.join(checkpoint_path, "loss_landscape.json")
            
            # Initialize CSV file with headers
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'step', 'epoch', 'split',
                    'total_loss', 'lm_loss', 'q_halt_loss', 'q_continue_loss',
                    'accuracy', 'exact_accuracy', 'q_halt_accuracy',
                    'avg_steps', 'mlp_usage_pct', 'attn_usage_pct',
                    'lr', 'count'
                ])
        else:
            self.csv_path = None
            self.json_path = None
    
    def log_metrics(self, step: int, epoch: int, split: str, metrics: dict, expert_usage: dict = None):
        """Log metrics for a given step."""
        # Calculate total loss
        lm_loss = metrics.get(f'{split}/lm_loss', 0)
        q_halt_loss = metrics.get(f'{split}/q_halt_loss', 0)
        q_continue_loss = metrics.get(f'{split}/q_continue_loss', 0)
        total_loss = lm_loss + 0.5 * (q_halt_loss + q_continue_loss)
        
        # Calculate average steps
        steps = metrics.get(f'{split}/steps', 0)
        count = metrics.get(f'{split}/count', 1)
        avg_steps = steps / max(count, 1)
        
        row = {
            'step': step,
            'epoch': epoch,
            'split': split,
            'total_loss': total_loss,
            'lm_loss': lm_loss,
            'q_halt_loss': q_halt_loss,
            'q_continue_loss': q_continue_loss,
            'accuracy': metrics.get(f'{split}/accuracy', 0),
            'exact_accuracy': metrics.get(f'{split}/exact_accuracy', 0),
            'q_halt_accuracy': metrics.get(f'{split}/q_halt_accuracy', 0),
            'avg_steps': avg_steps,
            'mlp_usage_pct': expert_usage.get('mlp_pct', 0) if expert_usage else 0,
            'attn_usage_pct': expert_usage.get('attn_pct', 0) if expert_usage else 0,
            'lr': metrics.get(f'{split}/lr', 0),
            'count': count,
        }
        
        self.metrics_history.append(row)
        
        # Append to CSV
        if self.csv_path:
            with open(self.csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([row[k] for k in [
                    'step', 'epoch', 'split', 'total_loss', 'lm_loss', 'q_halt_loss', 'q_continue_loss',
                    'accuracy', 'exact_accuracy', 'q_halt_accuracy', 'avg_steps',
                    'mlp_usage_pct', 'attn_usage_pct', 'lr', 'count'
                ]])
    
    def save_json(self):
        """Save full history as JSON."""
        if self.json_path:
            with open(self.json_path, 'w') as f:
                json.dump(self.metrics_history, f, indent=2)


def init_train_state(config: PretrainConfig, train_metadata, rank: int, world_size: int):
    """
    Initialize training state with step restoration from checkpoint.
    This is a local override that adds step number extraction from checkpoint path.
    """
    # Estimated total training steps
    total_steps = int(config.epochs * train_metadata.total_groups * train_metadata.mean_puzzle_examples / config.global_batch_size)

    # Model
    model, optimizers, optimizer_lrs = create_model(config, train_metadata, rank=rank, world_size=world_size)

    # Extract step number from checkpoint path if loading from checkpoint
    initial_step = 0
    if config.load_checkpoint is not None:
        # Extract step number from checkpoint filename (e.g., "step_65100" -> 65100)
        match = re.search(r'step_(\d+)', config.load_checkpoint)
        if match:
            initial_step = int(match.group(1))
            print(f"Resuming training from step {initial_step:,}")

    return TrainState(
        step=initial_step,
        total_steps=total_steps,

        model=model,
        optimizers=optimizers,
        optimizer_lrs=optimizer_lrs,
        carry=None
    )


@hydra.main(config_path="config", config_name="cfg_pretrain", version_base=None)
def launch_moa(hydra_config: DictConfig):
    rank = 0
    world_size = 1
    cpu_process_group: Optional[dist.ProcessGroup] = None

    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

        cpu_process_group = dist.new_group(backend="gloo")
        assert dist.get_rank(cpu_process_group) == rank
        assert dist.get_world_size(cpu_process_group) == world_size

    config: PretrainConfig = load_synced_config(hydra_config, rank=rank, world_size=world_size)  # type: ignore
    torch.random.manual_seed(config.seed + rank)

    train_epochs_per_iter = config.eval_interval if config.eval_interval is not None else config.epochs
    total_iters = config.epochs // train_epochs_per_iter
    assert config.epochs % train_epochs_per_iter == 0, "Eval interval must divide total epochs."

    train_loader, train_metadata = create_dataloader(
        config,
        "train",
        test_set_mode=False,
        epochs_per_iter=train_epochs_per_iter,
        global_batch_size=config.global_batch_size,
        rank=rank,
        world_size=world_size,
    )
    try:
        eval_loader, eval_metadata = create_dataloader(
            config,
            "test",
            test_set_mode=True,
            epochs_per_iter=1,
            global_batch_size=config.global_batch_size,
            rank=rank,
            world_size=world_size,
        )
    except Exception:
        print("NO EVAL DATA FOUND")
        eval_loader = eval_metadata = None

    try:
        evaluators = create_evaluators(config, eval_metadata)
    except Exception:
        print("No evaluator found")
        evaluators = []

    train_state = init_train_state(config, train_metadata, rank=rank, world_size=world_size)

    progress_bar = None
    ema_helper = None
    loss_tracker = None
    if rank == 0:
        progress_bar = tqdm.tqdm(total=train_state.total_steps, initial=train_state.step)
        wandb.init(
            project=config.project_name,
            entity=config.entity,
            name=config.run_name,
            config=config.model_dump(),
            settings=wandb.Settings(_disable_stats=True),
        )
        wandb.log({"num_params": sum(x.numel() for x in train_state.model.parameters())}, step=0)
        save_code_and_config(config)
        
        # Initialize loss landscape tracker
        if config.checkpoint_path:
            loss_tracker = LossLandscapeTracker(config.checkpoint_path)
            print(f"Loss landscape tracking enabled. CSV: {loss_tracker.csv_path}")
    if config.ema:
        ema_helper = EMAHelper(mu=config.ema_rate)
        ema_helper.register(train_state.model)

    for iter_id in range(total_iters):
        if rank == 0:
            print(f"[Rank {rank}, World Size {world_size}]: Epoch {iter_id * train_epochs_per_iter}")
            print("TRAIN")

        train_state.model.train()
        for set_name, batch, global_batch_size in train_loader:
            metrics = train_batch(config, train_state, batch, global_batch_size, rank=rank, world_size=world_size)
            if rank == 0 and metrics is not None:
                # Extract expert usage if available (for MoA model)
                expert_usage = None
                if hasattr(train_state.model, 'model') and hasattr(train_state.model.model, 'get_expert_usage_stats'):
                    expert_usage = train_state.model.model.get_expert_usage_stats()
                
                # Log to wandb
                wandb.log(metrics, step=train_state.step)
                
                # Log to loss landscape tracker
                if loss_tracker:
                    loss_tracker.log_metrics(
                        step=train_state.step,
                        epoch=iter_id * train_epochs_per_iter,
                        split='train',
                        metrics=metrics,
                        expert_usage=expert_usage
                    )
                
                progress_bar.update(train_state.step - progress_bar.n)  # type: ignore
            if config.ema and ema_helper is not None:
                ema_helper.update(train_state.model)
            if (
                rank == 0
                and config.checkpoint_every_n_steps is not None
                and train_state.step % config.checkpoint_every_n_steps == 0
            ):
                save_train_state(config, train_state)

        if iter_id >= config.min_eval_interval:
            if rank == 0:
                print("EVALUATE")
            if config.ema and ema_helper is not None:
                print("SWITCH TO EMA")
                train_state_eval = copy.deepcopy(train_state)
                train_state_eval.model = ema_helper.ema_copy(train_state_eval.model)
            else:
                train_state_eval = train_state

            train_state_eval.model.eval()
            if eval_loader is not None and eval_metadata is not None:
                metrics = evaluate(
                    config,
                    train_state_eval,
                    eval_loader,
                    eval_metadata,
                    evaluators,
                    rank=rank,
                    world_size=world_size,
                    cpu_group=cpu_process_group,
                )
            else:
                metrics = None

            if rank == 0 and metrics is not None:
                # Extract expert usage if available (for MoA model)
                expert_usage = None
                if hasattr(train_state_eval.model, 'model') and hasattr(train_state_eval.model.model, 'get_expert_usage_stats'):
                    expert_usage = train_state_eval.model.model.get_expert_usage_stats()
                
                # Log to wandb
                wandb.log(metrics, step=train_state.step)
                
                # Log to loss landscape tracker (for each test set)
                if loss_tracker:
                    # Metrics from evaluate() may be nested by set_name or flat with prefixes
                    # Handle both cases
                    if isinstance(metrics, dict):
                        # Check if it's nested by set_name (from evaluate function)
                        if any(isinstance(v, dict) for v in metrics.values()):
                            # Nested structure: {set_name: {metric: value}}
                            for set_name, set_metrics in metrics.items():
                                if isinstance(set_metrics, dict):
                                    # Convert nested metrics to flat format with prefix
                                    flat_metrics = {f"{set_name}/{k}": v for k, v in set_metrics.items()}
                                    loss_tracker.log_metrics(
                                        step=train_state.step,
                                        epoch=iter_id * train_epochs_per_iter,
                                        split=set_name,
                                        metrics=flat_metrics,
                                        expert_usage=expert_usage
                                    )
                        else:
                            # Flat structure with prefixes like "test/accuracy"
                            # Group by split name
                            splits_seen = set()
                            for key, value in metrics.items():
                                if '/' in key:
                                    split_name = key.split('/')[0]
                                    if split_name not in splits_seen and split_name != 'train':
                                        splits_seen.add(split_name)
                                        # Create a subset of metrics for this split
                                        split_metrics = {k: v for k, v in metrics.items() if k.startswith(split_name + '/')}
                                        if split_metrics:
                                            loss_tracker.log_metrics(
                                                step=train_state.step,
                                                epoch=iter_id * train_epochs_per_iter,
                                                split=split_name,
                                                metrics=split_metrics,
                                                expert_usage=expert_usage
                                            )

            if rank == 0:
                print("SAVE CHECKPOINT")
            if rank == 0 and (config.checkpoint_every_eval or (iter_id == total_iters - 1)):
                save_train_state(config, train_state_eval)

            if config.ema and train_state_eval is not train_state:
                del train_state_eval

    if dist.is_initialized():
        dist.destroy_process_group()
    
    # Save final loss landscape JSON
    if rank == 0 and loss_tracker:
        loss_tracker.save_json()
        print(f"Loss landscape data saved to {loss_tracker.json_path}")
    
    wandb.finish()


if __name__ == "__main__":
    launch_moa()

