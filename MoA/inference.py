import argparse
import json
import os

import numpy as np
import torch
import yaml
from tqdm import tqdm

from MoA.trm_mixture import MixtureOfArchitecturesTRM


def load_metadata(path: str):
    with open(path, "r") as f:
        return json.load(f)


def build_model_config(config_yaml: str, metadata: dict, batch_size: int) -> dict:
    with open(config_yaml, "r") as f:
        training_cfg = yaml.safe_load(f)

    arch_cfg = training_cfg["arch"]
    return {
        "batch_size": batch_size,
        "seq_len": metadata["seq_len"],
        "vocab_size": metadata["vocab_size"],
        "num_puzzle_identifiers": metadata["num_puzzle_identifiers"],
        **arch_cfg,
    }


def load_checkpoint_weights(model: torch.nn.Module, checkpoint_path: str):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    clean_state_dict = {}
    for k, v in checkpoint.items():
        new_k = k.replace("_orig_mod.model.", "").replace("module.", "")
        clean_state_dict[new_k] = v
    missing, unexpected = model.load_state_dict(clean_state_dict, strict=False)
    if missing:
        print(f"[Warning] Missing keys: {missing}")
    if unexpected:
        print(f"[Warning] Unexpected keys: {unexpected}")


def run_inference(args):
    metadata_path = args.metadata or os.path.join(args.data_dir, "dataset.json")
    metadata = load_metadata(metadata_path)
    model_config = build_model_config(args.config, metadata, args.batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MixtureOfArchitecturesTRM(model_config).to(device)
    load_checkpoint_weights(model, args.checkpoint)

    # Move model buffers to device (H_init, L_init)
    if hasattr(model, 'attn_expert'):
        if hasattr(model.attn_expert, 'H_init'):
            model.attn_expert.H_init = model.attn_expert.H_init.to(device)
        if hasattr(model.attn_expert, 'L_init'):
            model.attn_expert.L_init = model.attn_expert.L_init.to(device)

    model.eval()

    inputs = np.load(os.path.join(args.data_dir, "all__inputs.npy"))
    labels = np.load(os.path.join(args.data_dir, "all__labels.npy"))

    num_correct = 0
    num_total = 0

    with torch.no_grad():
        for start in tqdm(range(0, len(inputs), args.batch_size), desc="Evaluating"):
            batch_inputs = torch.from_numpy(inputs[start : start + args.batch_size]).long().to(device)
            batch_labels = torch.from_numpy(labels[start : start + args.batch_size]).long().to(device)
            puzzle_ids = torch.zeros(batch_inputs.size(0), dtype=torch.long, device=device)

            batch = {
                "inputs": batch_inputs,
                "labels": batch_labels,
                "puzzle_identifiers": puzzle_ids,
            }

            carry = model.initial_carry(batch)
            
            # Ensure carry is on correct device
            if hasattr(carry, 'inner_carry'):
                if hasattr(carry.inner_carry, 'z_H') and carry.inner_carry.z_H.device.type != device.type:
                    carry.inner_carry.z_H = carry.inner_carry.z_H.to(device)
                if hasattr(carry.inner_carry, 'z_L') and carry.inner_carry.z_L.device.type != device.type:
                    carry.inner_carry.z_L = carry.inner_carry.z_L.to(device)
            if hasattr(carry, 'steps') and carry.steps.device.type != device.type:
                carry.steps = carry.steps.to(device)
            if hasattr(carry, 'halted') and carry.halted.device.type != device.type:
                carry.halted = carry.halted.to(device)
            
            max_steps = model.config.halt_max_steps
            for step in range(max_steps):
                result = model(carry=carry, batch=batch)
                
                # Handle both 2-tuple and 5-tuple returns
                if len(result) == 2:
                    carry, outputs = result
                elif len(result) == 5:
                    carry, loss, metrics, outputs, all_finish = result
                    # Early stopping if all sequences halted
                    if all_finish:
                        break
                else:
                    raise ValueError(f"Unexpected return format: {len(result)} values")
                
                # Also check if all sequences halted (alternative early stopping)
                if hasattr(carry, 'halted') and carry.halted.all():
                    break

            # Flexible prediction extraction
            if 'logits' in outputs:
                preds = torch.argmax(outputs['logits'], dim=-1)
            elif 'preds' in outputs:
                preds = outputs['preds']
            else:
                raise ValueError(f"Cannot find predictions. Available: {outputs.keys()}")
            
            exact = (preds == batch_labels).all(dim=1)
            num_correct += exact.sum().item()
            num_total += batch_inputs.size(0)

    accuracy = 100.0 * num_correct / max(1, num_total)
    print("=" * 80)
    print("Mixture-of-Architectures TRM Inference")
    print("=" * 80)
    print(f"Checkpoint : {args.checkpoint}")
    print(f"Examples   : {num_total:,}")
    print(f"Correctly solved: {num_correct:,}")
    print(f"Test accuracy: {accuracy:.2f}%")
    print(f"\nPaper baseline (TRM-MLP): 87.4%")
    print(f"MoA TRM: {accuracy:.2f}%")


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference with the MoA TRM.")
    parser.add_argument("--checkpoint", required=True, help="Path to step checkpoint file.")
    parser.add_argument("--config", required=True, help="Path to all_config.yaml saved during training.")
    parser.add_argument("--data-dir", required=True, help="Directory containing test npy files.")
    parser.add_argument("--metadata", default=None, help="Optional path to dataset.json metadata.")
    parser.add_argument("--batch-size", type=int, default=256, help="Evaluation batch size.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    torch.set_grad_enabled(False)
    run_inference(args)

