#!/usr/bin/env python3
"""
Training script for TRM MLP Expert on Sudoku-Extreme.
Loads shared weights from attention checkpoint and freezes them.
Trains only MLP-specific components.

Checkpoints are saved to: checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/trm_mlp_expert/
Checkpoint naming: step_{step_number}
"""

import os
import glob
import re
import torch
import torch.nn as nn
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.functions import load_model_class
from puzzle_dataset import PuzzleDataset, PuzzleDatasetConfig


def find_latest_checkpoint(checkpoint_dir="checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/trm_mlp_expert"):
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


def normalize_state_dict_key(key: str) -> str:
    """
    Normalize state dict key by removing wrapper prefixes.
    Handles both compiled (_orig_mod.) and uncompiled formats.
    """
    # Remove common wrapper prefixes
    key = key.replace("_orig_mod.model.", "model.")
    key = key.replace("module.model.", "model.")
    key = key.replace("_orig_mod.", "")
    key = key.replace("module.", "")
    return key


def load_shared_from_attention(mlp_model: nn.Module, attn_checkpoint_path: str, verbose: bool = True):
    """
    Load shared weights from attention checkpoint into MLP model.
    
    IMPORTANT: This function copies ALL components that will be frozen during training.
    Every component in freeze_shared_layers() must have a corresponding entry here.
    
    Copies (all will be frozen):
    - embed_tokens.embedding_weight → frozen as "model.inner.embed_tokens"
    - puzzle_emb.weights → frozen as "model.inner.puzzle_emb"
    - H_init (buffer) → frozen as "model.inner.H_init"
    - L_init (buffer) → frozen as "model.inner.L_init"
    - q_head.weight and q_head.bias → frozen as "model.inner.q_head"
    - lm_head.weight → frozen as "model.inner.lm_head"
    
    Skips:
    - rotary_emb (MLP doesn't use it)
    - All L_level layers (MLP-specific, will be trained)
    
    Note: All copied components are frozen during MLP expert training to ensure
    identical weights with the attention expert for compatibility.
    
    Args:
        mlp_model: The MLP TRM model to load weights into
        attn_checkpoint_path: Path to attention checkpoint
        verbose: Print detailed information about copied weights
    """
    if verbose:
        print(f"\n{'='*80}")
        print(f"Loading shared weights from attention checkpoint")
        print(f"Checkpoint: {attn_checkpoint_path}")
        print(f"{'='*80}\n")
    
    # Load attention checkpoint
    attn_state_dict = torch.load(attn_checkpoint_path, map_location="cpu")
    
    # Normalize all keys in attention checkpoint
    attn_state_dict_normalized = {}
    for k, v in attn_state_dict.items():
        normalized_key = normalize_state_dict_key(k)
        attn_state_dict_normalized[normalized_key] = v
    
    # Get MLP model state dict (handle compiled/uncompiled)
    mlp_state_dict = mlp_model.state_dict()
    mlp_state_dict_normalized = {}
    for k, v in mlp_state_dict.items():
        normalized_key = normalize_state_dict_key(k)
        mlp_state_dict_normalized[normalized_key] = k  # Store original key for lookup
    
    # Shared components to copy from attention checkpoint
    # NOTE: This list must include ALL components that will be frozen in freeze_shared_layers()
    # Mapping: copied component → frozen module
    #   embed_tokens.embedding_weight → model.inner.embed_tokens (all params frozen)
    #   puzzle_emb.weights → model.inner.puzzle_emb (buffers, read-only)
    #   H_init → model.inner.H_init (buffer, read-only)
    #   L_init → model.inner.L_init (buffer, read-only)
    #   q_head.weight + q_head.bias → model.inner.q_head (all params frozen)
    #   lm_head.weight → model.inner.lm_head (all params frozen)
    shared_components = [
        "model.inner.embed_tokens.embedding_weight",
        "model.inner.puzzle_emb.weights",
        "model.inner.H_init",
        "model.inner.L_init",
        "model.inner.q_head.weight",
        "model.inner.q_head.bias",
        "model.inner.lm_head.weight",
    ]
    
    copied_count = 0
    skipped_count = 0
    
    # Copy shared weights
    for shared_key in shared_components:
        # Try to find in attention checkpoint (match by component name)
        attn_key = None
        component_name = shared_key.split(".")[-1]  # e.g., "embedding_weight", "weights", "H_init"
        
        for k in attn_state_dict_normalized.keys():
            # Match by checking if the component name appears in the key
            # and the key structure matches (e.g., contains "embed_tokens" or "puzzle_emb")
            if component_name in k:
                if "embed_tokens" in shared_key and "embed_tokens" in k and "embedding_weight" in k:
                    attn_key = k
                    break
                elif "puzzle_emb" in shared_key and "puzzle_emb" in k and "weights" in k:
                    attn_key = k
                    break
                elif "H_init" in shared_key and "H_init" in k and "L_init" not in k:
                    attn_key = k
                    break
                elif "L_init" in shared_key and "L_init" in k and "H_init" not in k:
                    attn_key = k
                    break
                elif "q_head" in shared_key and "q_head" in k:
                    # Match q_head.weight or q_head.bias
                    if "weight" in shared_key and "weight" in k and "bias" not in k:
                        attn_key = k
                        break
                    elif "bias" in shared_key and "bias" in k and "weight" not in k:
                        attn_key = k
                        break
                elif "lm_head" in shared_key and "lm_head" in k:
                    # Match lm_head.weight (lm_head typically has no bias)
                    if "weight" in shared_key and "weight" in k and "bias" not in k:
                        attn_key = k
                        break
        
        if attn_key is None:
            if verbose:
                print(f"  ⚠ Skipped {shared_key}: Not found in attention checkpoint")
                print(f"     Searched for component: {component_name}")
            skipped_count += 1
            continue
        
        # Find corresponding key in MLP model
        mlp_original_key = None
        for k in mlp_state_dict_normalized.keys():
            if component_name in k:
                if "embed_tokens" in shared_key and "embed_tokens" in k and "embedding_weight" in k:
                    mlp_original_key = mlp_state_dict_normalized[k]
                    break
                elif "puzzle_emb" in shared_key and "puzzle_emb" in k and "weights" in k:
                    mlp_original_key = mlp_state_dict_normalized[k]
                    break
                elif "H_init" in shared_key and "H_init" in k and "L_init" not in k:
                    mlp_original_key = mlp_state_dict_normalized[k]
                    break
                elif "L_init" in shared_key and "L_init" in k and "H_init" not in k:
                    mlp_original_key = mlp_state_dict_normalized[k]
                    break
                elif "q_head" in shared_key and "q_head" in k:
                    # Match q_head.weight or q_head.bias
                    if "weight" in shared_key and "weight" in k and "bias" not in k:
                        mlp_original_key = mlp_state_dict_normalized[k]
                        break
                    elif "bias" in shared_key and "bias" in k and "weight" not in k:
                        mlp_original_key = mlp_state_dict_normalized[k]
                        break
                elif "lm_head" in shared_key and "lm_head" in k:
                    # Match lm_head.weight (lm_head typically has no bias)
                    if "weight" in shared_key and "weight" in k and "bias" not in k:
                        mlp_original_key = mlp_state_dict_normalized[k]
                        break
        
        if mlp_original_key is None:
            if verbose:
                print(f"  ⚠ Skipped {shared_key}: Not found in MLP model")
            skipped_count += 1
            continue
        
        # Check shape compatibility
        attn_value = attn_state_dict_normalized[attn_key]
        mlp_value = mlp_state_dict[mlp_original_key]
        
        if attn_value.shape != mlp_value.shape:
            if verbose:
                print(f"  ⚠ Skipped {shared_key}: Shape mismatch")
                print(f"     Attention: {attn_value.shape}, MLP: {mlp_value.shape}")
            skipped_count += 1
            continue
        
        # Copy the weight
        with torch.no_grad():
            # Get the module and parameter/buffer name
            parts = mlp_original_key.split(".")
            module = mlp_model
            for part in parts[:-1]:
                module = getattr(module, part)
            param_or_buffer_name = parts[-1]
            
            # Check if it's a parameter or buffer
            if hasattr(module, param_or_buffer_name):
                target = getattr(module, param_or_buffer_name)
                if isinstance(target, nn.Parameter):
                    target.copy_(attn_value)
                else:
                    # For buffers, we need to clone and assign
                    # Buffers are typically registered, so we update the existing buffer
                    if param_or_buffer_name in dict(module.named_buffers()):
                        # Update existing buffer
                        buffer = getattr(module, param_or_buffer_name)
                        buffer.copy_(attn_value)
                    else:
                        # Register new buffer (shouldn't happen, but handle it)
                        module.register_buffer(param_or_buffer_name, attn_value.clone())
            else:
                if verbose:
                    print(f"  ⚠ Warning: {mlp_original_key} not found in model, skipping copy")
                skipped_count += 1
                continue
        
        if verbose:
            print(f"  ✓ Copied {shared_key}")
            print(f"     From: {attn_key}")
            print(f"     To:   {mlp_original_key}")
            print(f"     Shape: {attn_value.shape}")
        copied_count += 1
    
    if verbose:
        print(f"\n  Summary: {copied_count} components copied, {skipped_count} skipped")
        expected_components = len(shared_components)
        if copied_count != expected_components:
            print(f"  ⚠ WARNING: Expected {expected_components} components, but only {copied_count} were copied!")
            print(f"     This may indicate missing components in the attention checkpoint.")
        else:
            print(f"  ✓ All {expected_components} expected shared components were successfully copied")
        print(f"{'='*80}\n")
    
    return copied_count, skipped_count


def verify_shared_components_copied(model: nn.Module, attn_checkpoint_path: str, verbose: bool = True) -> bool:
    """
    Verify that all shared components in the MLP model match the attention checkpoint.
    
    This ensures that load_shared_from_attention() successfully copied all required weights.
    
    Args:
        model: The MLP TRM model to verify
        attn_checkpoint_path: Path to attention checkpoint for comparison
        verbose: Print detailed verification results
        
    Returns:
        True if all components match, False otherwise
    """
    if verbose:
        print(f"\n{'='*80}")
        print(f"Verifying shared components match attention checkpoint")
        print(f"{'='*80}\n")
    
    # Load attention checkpoint
    attn_state_dict = torch.load(attn_checkpoint_path, map_location="cpu")
    attn_state_dict_normalized = {}
    for k, v in attn_state_dict.items():
        normalized_key = normalize_state_dict_key(k)
        attn_state_dict_normalized[normalized_key] = v
    
    # Get MLP model state dict
    mlp_state_dict = model.state_dict()
    mlp_state_dict_normalized = {}
    for k, v in mlp_state_dict.items():
        normalized_key = normalize_state_dict_key(k)
        mlp_state_dict_normalized[normalized_key] = v
    
    # Components to verify (same as in load_shared_from_attention)
    shared_components = [
        "model.inner.embed_tokens.embedding_weight",
        "model.inner.puzzle_emb.weights",
        "model.inner.H_init",
        "model.inner.L_init",
        "model.inner.q_head.weight",
        "model.inner.q_head.bias",
        "model.inner.lm_head.weight",
    ]
    
    all_match = True
    matched_count = 0
    
    for shared_key in shared_components:
        # Find in attention checkpoint
        attn_key = None
        component_name = shared_key.split(".")[-1]
        
        for k in attn_state_dict_normalized.keys():
            if component_name in k:
                if "embed_tokens" in shared_key and "embed_tokens" in k and "embedding_weight" in k:
                    attn_key = k
                    break
                elif "puzzle_emb" in shared_key and "puzzle_emb" in k and "weights" in k:
                    attn_key = k
                    break
                elif "H_init" in shared_key and "H_init" in k and "L_init" not in k:
                    attn_key = k
                    break
                elif "L_init" in shared_key and "L_init" in k and "H_init" not in k:
                    attn_key = k
                    break
                elif "q_head" in shared_key and "q_head" in k:
                    if "weight" in shared_key and "weight" in k and "bias" not in k:
                        attn_key = k
                        break
                    elif "bias" in shared_key and "bias" in k and "weight" not in k:
                        attn_key = k
                        break
                elif "lm_head" in shared_key and "lm_head" in k:
                    if "weight" in shared_key and "weight" in k and "bias" not in k:
                        attn_key = k
                        break
        
        # Find in MLP model
        mlp_key = None
        for k in mlp_state_dict_normalized.keys():
            if component_name in k:
                if "embed_tokens" in shared_key and "embed_tokens" in k and "embedding_weight" in k:
                    mlp_key = k
                    break
                elif "puzzle_emb" in shared_key and "puzzle_emb" in k and "weights" in k:
                    mlp_key = k
                    break
                elif "H_init" in shared_key and "H_init" in k and "L_init" not in k:
                    mlp_key = k
                    break
                elif "L_init" in shared_key and "L_init" in k and "H_init" not in k:
                    mlp_key = k
                    break
                elif "q_head" in shared_key and "q_head" in k:
                    if "weight" in shared_key and "weight" in k and "bias" not in k:
                        mlp_key = k
                        break
                    elif "bias" in shared_key and "bias" in k and "weight" not in k:
                        mlp_key = k
                        break
                elif "lm_head" in shared_key and "lm_head" in k:
                    if "weight" in shared_key and "weight" in k and "bias" not in k:
                        mlp_key = k
                        break
        
        if attn_key is None or mlp_key is None:
            if verbose:
                print(f"  ✗ {shared_key}: Not found in {'attention' if attn_key is None else 'MLP'} checkpoint")
            all_match = False
            continue
        
        # Compare values
        attn_value = attn_state_dict_normalized[attn_key]
        mlp_value = mlp_state_dict_normalized[mlp_key]
        
        if attn_value.shape != mlp_value.shape:
            if verbose:
                print(f"  ✗ {shared_key}: Shape mismatch")
                print(f"     Attention: {attn_value.shape}, MLP: {mlp_value.shape}")
            all_match = False
            continue
        
        # Check if values match (within floating point tolerance)
        if not torch.allclose(attn_value, mlp_value, atol=1e-6):
            if verbose:
                max_diff = (attn_value - mlp_value).abs().max().item()
                print(f"  ✗ {shared_key}: Values don't match (max diff: {max_diff:.2e})")
            all_match = False
            continue
        
        if verbose:
            print(f"  ✓ {shared_key}: Matches (shape: {attn_value.shape})")
        matched_count += 1
    
    if verbose:
        print(f"\n  Verification Summary: {matched_count}/{len(shared_components)} components match")
        if all_match:
            print(f"  ✓ All shared components successfully copied from attention checkpoint")
        else:
            print(f"  ✗ Some components don't match - check load_shared_from_attention()")
        print(f"{'='*80}\n")
    
    return all_match


def freeze_shared_layers(model: nn.Module, verbose: bool = True):
    """
    Freeze shared layers in the MLP model.
    
    IMPORTANT: All components frozen here MUST be copied from the attention checkpoint
    via load_shared_from_attention(). This ensures both experts use identical weights
    for shared components.
    
    Freezes (all copied from attention checkpoint):
    - embed_tokens (copied: embed_tokens.embedding_weight)
    - puzzle_emb (copied: puzzle_emb.weights)
    - q_head (copied: q_head.weight + q_head.bias, shared for scale compatibility)
    - lm_head (copied: lm_head.weight, shared for output compatibility)
    - H_init (copied: H_init buffer, read-only anyway)
    - L_init (copied: L_init buffer, read-only anyway)
    
    Keeps trainable:
    - All L_level.layers.*.mlp_t.* (MLP-specific blocks)
    - All L_level.layers.*.mlp.* (shared MLP blocks)
    
    Args:
        model: The MLP TRM model
        verbose: Print detailed information about frozen/trainable parameters
    """
    if verbose:
        print(f"\n{'='*80}")
        print(f"Freezing shared layers")
        print(f"{'='*80}\n")
    
    # Components to freeze
    shared_components = [
        "model.inner.embed_tokens",
        "model.inner.puzzle_emb",
        "model.inner.q_head",
        "model.inner.lm_head",
    ]
    
    frozen_params = 0
    frozen_buffers = 0
    trainable_params = 0
    
    # Freeze shared components
    for component_path in shared_components:
        parts = component_path.split(".")
        module = model
        for part in parts:
            if hasattr(module, part):
                module = getattr(module, part)
            else:
                if verbose:
                    print(f"  ⚠ Warning: {component_path} not found, skipping")
                break
        else:
            # Freeze all parameters in this module
            for param in module.parameters():
                param.requires_grad = False
                frozen_params += param.numel()
            if verbose:
                print(f"  ✓ Frozen {component_path} ({sum(p.numel() for p in module.parameters())} parameters)")
    
    # Count trainable parameters
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_params += param.numel()
        else:
            frozen_params += param.numel()
    
    # Count buffers (H_init, L_init are buffers, not parameters)
    for name, buffer in model.named_buffers():
        frozen_buffers += buffer.numel()
    
    if verbose:
        print(f"\n  Parameter Summary:")
        print(f"    Frozen parameters:   {frozen_params:,} ({frozen_params/1e6:.2f}M)")
        print(f"    Trainable parameters: {trainable_params:,} ({trainable_params/1e6:.2f}M)")
        print(f"    Buffers:             {frozen_buffers:,} ({frozen_buffers/1e6:.2f}M)")
        print(f"\n  Trainable components:")
        
        # List trainable components
        trainable_components = set()
        for name, param in model.named_parameters():
            if param.requires_grad:
                # Get component name (first 2-3 parts)
                parts = name.split(".")
                if len(parts) >= 2:
                    comp = ".".join(parts[:3])
                    trainable_components.add(comp)
        
        for comp in sorted(trainable_components):
            count = sum(p.numel() for n, p in model.named_parameters() 
                       if p.requires_grad and n.startswith(comp))
            print(f"    - {comp}: {count:,} params")
        
        print(f"{'='*80}\n")
    
    return frozen_params, trainable_params, frozen_buffers


def prepare_mlp_expert_model(attn_checkpoint_path: str, seed_checkpoint_path: str, 
                             model_config: dict, verbose: bool = True):
    """
    Prepare MLP expert model by loading attention checkpoint, copying shared weights,
    and freezing shared layers. Saves as seed checkpoint.
    
    Args:
        attn_checkpoint_path: Path to attention checkpoint
        seed_checkpoint_path: Path to save prepared MLP model checkpoint
        model_config: Model configuration dict
        verbose: Print detailed information
    """
    if verbose:
        print(f"\n{'='*80}")
        print(f"Preparing MLP Expert Model")
        print(f"{'='*80}\n")
    
    # Load model classes
    model_cls = load_model_class("recursive_reasoning.trm@TinyRecursiveReasoningModel_ACTV1")
    loss_head_cls = load_model_class("losses@ACTLossHead")
    
    # Create MLP model
    with torch.device("cpu"):  # Create on CPU first
        mlp_model = model_cls(model_config)
        mlp_model = loss_head_cls(mlp_model, loss_type="stablemax_cross_entropy")
    
    # Load shared weights from attention checkpoint
    load_shared_from_attention(mlp_model, attn_checkpoint_path, verbose=verbose)
    
    # Verify all shared components were copied correctly
    verify_shared_components_copied(mlp_model, attn_checkpoint_path, verbose=verbose)
    
    # Freeze shared layers
    freeze_shared_layers(mlp_model, verbose=verbose)
    
    # Save seed checkpoint
    os.makedirs(os.path.dirname(seed_checkpoint_path), exist_ok=True)
    # When pretrain.py runs with torch.compile, checkpoints store parameters under '_orig_mod.'
    # Prefix keys to mimic compiled module layout so loading works without errors.
    state_dict = mlp_model.state_dict()
    compiled_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("_orig_mod."):
            compiled_state_dict[key] = value
        else:
            compiled_state_dict[f"_orig_mod.{key}"] = value
    torch.save(compiled_state_dict, seed_checkpoint_path)
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"Saved seed checkpoint: {seed_checkpoint_path}")
        print(f"{'='*80}\n")
    
    return mlp_model

def seed_checkpoint_needs_rebuild(seed_checkpoint_path: str) -> bool:
    if not os.path.exists(seed_checkpoint_path):
        return True
    try:
        state_dict = torch.load(seed_checkpoint_path, map_location="cpu")
    except Exception:
        return True
    # compiled checkpoints should have keys starting with "_orig_mod."
    for key in state_dict.keys():
        if key.startswith("_orig_mod."):
            return False
    return True

def main():
    # Attention checkpoint path
    attn_checkpoint_path = "checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/trm_att/step_78120"
    
    # Check if attention checkpoint exists
    if not os.path.exists(attn_checkpoint_path):
        print(f"\n{'='*80}")
        print(f"ERROR: Attention checkpoint not found!")
        print(f"Expected: {attn_checkpoint_path}")
        print(f"{'='*80}\n")
        return
    
    # Seed checkpoint path (prepared MLP model with shared weights)
    seed_checkpoint_dir = "checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/trm_mlp_expert"
    seed_checkpoint_path = os.path.join(seed_checkpoint_dir, "seed_checkpoint")
    
    # Check if seed checkpoint already exists
    if seed_checkpoint_needs_rebuild(seed_checkpoint_path):
        # Need to prepare the model - but we need model config first
        print(f"\n{'='*80}")
        print(f"Preparing MLP expert model from attention checkpoint...")
        print(f"{'='*80}\n")
        
        # Load dataset metadata to get config
        # Use the same format as pretrain.py
        dataset_paths = ["data/sudoku-extreme-1k-aug-1000"]
        dataset = PuzzleDataset(PuzzleDatasetConfig(
            dataset_paths=dataset_paths,
            rank=0,  # Single process for metadata loading
            num_replicas=1,  # Single process for metadata loading
            test_set_mode=False,
            epochs_per_iter=1,
            global_batch_size=768,  # Will be overridden by pretrain.py
            seed=0
        ), split="train")
        metadata = dataset.metadata
        
        # Create model config for MLP
        # puzzle_emb_ndim is defined in config/arch/trm.yaml as ${.hidden_size} (512)
        puzzle_emb_ndim = 512
        model_config = {
            "batch_size": 768,  # Will be overridden by pretrain.py
            "vocab_size": metadata.vocab_size,
            "seq_len": metadata.seq_len,
            "num_puzzle_identifiers": metadata.num_puzzle_identifiers,
            "causal": False,
            "H_cycles": 3,
            "L_cycles": 6,
            "H_layers": 0,  # Not used in TRM
            "L_layers": 2,
            "hidden_size": 512,
            "expansion": 4,
            "num_heads": 8,  # Not used in MLP but needed for config
            "pos_encodings": "none",  # MLP doesn't use positional encodings
            "mlp_t": True,  # Use MLP instead of attention
            "halt_max_steps": 16,
            "halt_exploration_prob": 0.1,
            "puzzle_emb_ndim": puzzle_emb_ndim,
            "puzzle_emb_len": 16,
            "forward_dtype": "bfloat16",
            "no_ACT_continue": True,
        }
        
        # Prepare model
        prepare_mlp_expert_model(
            attn_checkpoint_path=attn_checkpoint_path,
            seed_checkpoint_path=seed_checkpoint_path,
            model_config=model_config,
            verbose=True
        )
    else:
        print(f"\n{'='*80}")
        print(f"Seed checkpoint already exists: {seed_checkpoint_path}")
        print(f"Using existing seed checkpoint...")
        print(f"{'='*80}\n")
    
    # Try resuming from latest MLP expert checkpoint if exists
    latest_mlp_ckpt = find_latest_checkpoint()
    
    if latest_mlp_ckpt:
        print(f"\n{'='*80}")
        print(f"RESUMING FROM MLP EXPERT CHECKPOINT")
        print(f"Checkpoint: {latest_mlp_ckpt}")
        print(f"{'='*80}\n")
        resume_flag = f"+load_checkpoint={latest_mlp_ckpt}"
    else:
        print(f"\n{'='*80}")
        print(f"STARTING NEW MLP EXPERT TRAINING")
        print(f"Using seed checkpoint: {seed_checkpoint_path}")
        print(f"Checkpoint directory: {seed_checkpoint_dir}")
        print(f"{'='*80}\n")
        resume_flag = f"+load_checkpoint={seed_checkpoint_path}"
    
    # Set environment variable to enable freezing of shared layers in pretrain_expert.py
    # This tells pretrain_expert.py to freeze embed_tokens and puzzle_emb after loading checkpoint
    os.environ["MLP_EXPERT_MODE"] = "1"
    
    # Training command - TRM MLP Expert on Sudoku
    command = (
        "python pretrain_expert.py "
        "arch=trm "  # TRM architecture
        "data_paths='[data/sudoku-extreme-1k-aug-1000]' "
        "evaluators='[]' "
        "epochs=60000 "  # Same as attention training
        "eval_interval=5000 "
        "lr=1e-4 "
        "puzzle_emb_lr=1e-4 "
        "weight_decay=1.0 "
        "puzzle_emb_weight_decay=1.0 "
        "beta1=0.9 "
        "beta2=0.95 "
        "lr_warmup_steps=2000 "
        "global_batch_size=768 "
        "arch.L_layers=2 "
        "arch.H_cycles=3 "
        "arch.L_cycles=6 "
        "arch.hidden_size=512 "
        "arch.expansion=4 "
        "arch.num_heads=8 "
        "arch.pos_encodings=none "  # MLP doesn't use positional encodings
        "arch.mlp_t=True "  # Use MLP instead of attention
        "ema=True "
        "ema_rate=0.999 "
        f"{resume_flag} "
        "+run_name=trm_mlp_expert"
    )
    
    # Run training
    # Note: pretrain_expert.py will automatically freeze shared layers when MLP_EXPERT_MODE=1
    os.system(command)
    
    print("\n" + "="*80)
    print("TRM MLP Expert training started (or resumed) on Sudoku dataset.")
    print("Checkpoints are saved under: checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/trm_mlp_expert/")
    print("If training crashes, just rerun this script — it will auto-resume from the last checkpoint.")
    print("="*80)


if __name__ == "__main__":
    main()

