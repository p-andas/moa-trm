from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Any, Optional

import torch
from torch import nn

from models.recursive_reasoning.trm import (
    TinyRecursiveReasoningModel_ACTV1Config,
    TinyRecursiveReasoningModel_ACTV1Carry,
    TinyRecursiveReasoningModel_ACTV1_Inner,
    TinyRecursiveReasoningModel_ACTV1InnerCarry,
)


@dataclass
class ExpertOutputs:
    logits: torch.Tensor
    q_halt_logits: torch.Tensor
    q_continue_logits: torch.Tensor


class AHead(nn.Module):
    """Simple two-layer perceptron used to route sequences to experts."""

    def __init__(self, hidden_size: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        input_dim = hidden_size * 2 + 2  # z_H[0], mean(z_H), normalized step, halted flag
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(features)).squeeze(-1)


class MixtureOfArchitecturesTRM(nn.Module):
    """
    Wrapper around TinyRecursiveReasoningModel_ACTV1 that introduces an A-Head
    to select between an attention expert and an MLP expert at each ACT step.
    """

    def __init__(self, config_dict: Dict[str, Any]):
        super().__init__()
        mixture_specific = {
            "ahead_hidden_dim": config_dict.pop("ahead_hidden_dim", 512),
            "ahead_dropout": config_dict.pop("ahead_dropout", 0.1),
            "mlp_expert_overrides": config_dict.pop("mlp_expert_overrides", {}),
            "attn_expert_overrides": config_dict.pop("attn_expert_overrides", {}),
        }

        self.config = TinyRecursiveReasoningModel_ACTV1Config(**config_dict)
        self.max_steps = self.config.halt_max_steps
        self.vocab_size = self.config.vocab_size

        # Attention expert (default config)
        attn_overrides = {"mlp_t": False}
        attn_overrides.update(mixture_specific["attn_expert_overrides"])
        self.attn_config = self.config.model_copy(update=attn_overrides)
        self.attn_expert = TinyRecursiveReasoningModel_ACTV1_Inner(self.attn_config)

        # MLP expert
        mlp_overrides = {"mlp_t": True, "pos_encodings": ""}
        mlp_overrides.update(mixture_specific["mlp_expert_overrides"])
        self.mlp_config = self.config.model_copy(update=mlp_overrides)
        self.mlp_expert = TinyRecursiveReasoningModel_ACTV1_Inner(self.mlp_config)

        self.ahead = AHead(
            hidden_size=self.config.hidden_size,
            hidden_dim=mixture_specific["ahead_hidden_dim"],
            dropout=mixture_specific["ahead_dropout"],
        )
        
        # Track expert usage for statistics
        self._last_expert_choice = None

    @property
    def puzzle_emb(self):
        """Return puzzle embeddings (both experts share the same puzzle embeddings)."""
        # Both experts should have the same puzzle_emb, return from attn_expert
        if hasattr(self.attn_expert, 'puzzle_emb'):
            return self.attn_expert.puzzle_emb
        # Fallback to mlp_expert if attn_expert doesn't have it (shouldn't happen)
        return self.mlp_expert.puzzle_emb

    # ---------------------------------------------------------------------
    # Carry helpers
    # ---------------------------------------------------------------------
    def initial_carry(self, batch: Dict[str, torch.Tensor]) -> TinyRecursiveReasoningModel_ACTV1Carry:
        batch_size = batch["inputs"].shape[0]
        inner_carry = self.attn_expert.empty_carry(batch_size)
        return TinyRecursiveReasoningModel_ACTV1Carry(
            inner_carry=inner_carry,
            steps=torch.zeros(batch_size, dtype=torch.int32, device=batch["inputs"].device),
            halted=torch.ones(batch_size, dtype=torch.bool, device=batch["inputs"].device),
            current_data={k: torch.empty_like(v) for k, v in batch.items()},
        )

    @staticmethod
    def _replace_halted_entries(
        halted: torch.Tensor, carry: TinyRecursiveReasoningModel_ACTV1Carry, batch: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        updated = {}
        for key, value in batch.items():
            mask = halted.view((-1,) + (1,) * (value.ndim - 1))
            updated[key] = torch.where(mask.expand_as(value), value, carry.current_data[key])
        return updated

    @staticmethod
    def _extract_features(
        inner_carry: TinyRecursiveReasoningModel_ACTV1InnerCarry, steps: torch.Tensor, halted: torch.Tensor, max_steps: int
    ) -> torch.Tensor:
        z_h = inner_carry.z_H
        first_token = z_h[:, 0]
        pooled = z_h.mean(dim=1)
        step_ratio = (steps.to(first_token.dtype) / max(max_steps, 1)).unsqueeze(-1)
        halted_flag = halted.to(first_token.dtype).unsqueeze(-1)
        return torch.cat([first_token, pooled, step_ratio, halted_flag], dim=-1)

    @staticmethod
    def _select_subset(
        inner_carry: TinyRecursiveReasoningModel_ACTV1InnerCarry,
        batch: Dict[str, torch.Tensor],
        indices: torch.Tensor,
    ) -> Tuple[TinyRecursiveReasoningModel_ACTV1InnerCarry, Dict[str, torch.Tensor]]:
        subset_carry = TinyRecursiveReasoningModel_ACTV1InnerCarry(
            z_H=inner_carry.z_H.index_select(0, indices).contiguous(),
            z_L=inner_carry.z_L.index_select(0, indices).contiguous(),
        )
        subset_batch = {k: v.index_select(0, indices) for k, v in batch.items()}
        return subset_carry, subset_batch

    @staticmethod
    def _scatter_back(
        inner_carry: TinyRecursiveReasoningModel_ACTV1InnerCarry,
        indices: torch.Tensor,
        updated_carry: TinyRecursiveReasoningModel_ACTV1InnerCarry,
    ) -> None:
        inner_carry.z_H.index_copy_(0, indices, updated_carry.z_H)
        inner_carry.z_L.index_copy_(0, indices, updated_carry.z_L)

    def _run_expert(
        self,
        expert: TinyRecursiveReasoningModel_ACTV1_Inner,
        inner_carry: TinyRecursiveReasoningModel_ACTV1InnerCarry,
        batch: Dict[str, torch.Tensor],
        mask: torch.Tensor,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        if mask.sum() == 0:
            return None

        indices = mask.nonzero(as_tuple=False).squeeze(-1)
        subset_carry, subset_batch = self._select_subset(inner_carry, batch, indices)
        new_subset_carry, logits, (q_halt_logits, q_continue_logits) = expert(subset_carry, subset_batch)

        self._scatter_back(inner_carry, indices, new_subset_carry)
        return indices, logits, q_halt_logits, q_continue_logits

    # ---------------------------------------------------------------------
    # Forward
    # ---------------------------------------------------------------------
    def forward(
        self, carry: TinyRecursiveReasoningModel_ACTV1Carry, batch: Dict[str, torch.Tensor]
    ) -> Tuple[TinyRecursiveReasoningModel_ACTV1Carry, Dict[str, torch.Tensor]]:
        device = batch["inputs"].device

        new_inner_carry = self.attn_expert.reset_carry(carry.halted, carry.inner_carry)
        new_steps = torch.where(carry.halted, torch.zeros_like(carry.steps), carry.steps)
        new_current_data = self._replace_halted_entries(carry.halted, carry, batch)

        features = self._extract_features(new_inner_carry, new_steps, carry.halted, self.max_steps)
        expert_probs = self.ahead(features.to(device=device, dtype=torch.float32))
        expert_choice = (expert_probs >= 0.5).long()
        
        # Store expert choice for statistics tracking
        self._last_expert_choice = expert_choice

        batch_size = batch["inputs"].shape[0]
        seq_len = self.config.seq_len
        
        # Initialize outputs
        logits = new_inner_carry.z_H.new_zeros((batch_size, seq_len, self.vocab_size))
        q_halt_logits = torch.zeros(batch_size, device=device, dtype=expert_probs.dtype)
        q_continue_logits = torch.zeros_like(q_halt_logits)

        attn_mask = expert_choice == 1
        mlp_mask = expert_choice == 0

        res_attn = self._run_expert(self.attn_expert, new_inner_carry, new_current_data, attn_mask)
        res_mlp = self._run_expert(self.mlp_expert, new_inner_carry, new_current_data, mlp_mask)

        if res_attn is not None:
            idx, l, qh, qc = res_attn
            logits = logits.index_copy(0, idx, l)
            q_halt_logits = q_halt_logits.index_copy(0, idx, qh)
            q_continue_logits = q_continue_logits.index_copy(0, idx, qc)
        
        if res_mlp is not None:
            idx, l, qh, qc = res_mlp
            logits = logits.index_copy(0, idx, l)
            q_halt_logits = q_halt_logits.index_copy(0, idx, qh)
            q_continue_logits = q_continue_logits.index_copy(0, idx, qc)

        outputs = {
            "logits": logits,
            "q_halt_logits": q_halt_logits,
            "q_continue_logits": q_continue_logits,
        }

        with torch.no_grad():
            # Step
            new_steps = new_steps + 1
            is_last_step = new_steps >= self.config.halt_max_steps
            
            halted = is_last_step

            # if training, and ACT is enabled
            if self.training and (self.config.halt_max_steps > 1):

                # Halt signal
                # NOTE: During evaluation, always use max steps, this is to guarantee the same halting steps inside a batch for batching purposes
                
                if self.config.no_ACT_continue:
                    halted = halted | (q_halt_logits > 0)
                else:
                    halted = halted | (q_halt_logits > q_continue_logits)

                # Exploration
                min_halt_steps = (torch.rand_like(q_halt_logits) < self.config.halt_exploration_prob) * torch.randint_like(new_steps, low=2, high=self.config.halt_max_steps + 1)
                halted = halted & (new_steps >= min_halt_steps)

        new_carry = TinyRecursiveReasoningModel_ACTV1Carry(
            inner_carry=new_inner_carry, steps=new_steps, halted=halted, current_data=new_current_data
        )
        return new_carry, outputs
    
    def get_expert_usage_stats(self):
        """Get expert usage statistics from the last forward pass."""
        if self._last_expert_choice is None:
            return None
        
        expert_choice = self._last_expert_choice
        total = expert_choice.numel()
        if total == 0:
            return None
        
        mlp_count = (expert_choice == 0).sum().item()
        attn_count = (expert_choice == 1).sum().item()
        
        return {
            'mlp_pct': 100.0 * mlp_count / total,
            'attn_pct': 100.0 * attn_count / total,
            'mlp_count': mlp_count,
            'attn_count': attn_count,
            'total': total
        }

