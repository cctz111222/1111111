"""
Loss utilities for AV-RVQ.
- AVRVQLoss combines reconstruction, VQ commitment, depth supervision, and budget regularization.
"""
import math
from typing import Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class AVRVQLoss(nn.Module):
    def __init__(
        self,
        recon_weight: float = 1.0,
        vq_weight: float = 1.0,
        depth_weight: float = 0.2,
        depth_entropy_weight: float = 0.0,
        depth_smooth_weight: float = 0.0,
        depth_target: int = 1,
        bit_budget_weight: float = 0.1,
        bit_budget_target: float = 32.0,
        bit_budget_margin: float = 0.0,
        codebook_entropy_weight: float = 0.0,
        codebook_size: int = 256,
    ) -> None:
        super().__init__()
        self.recon_weight = recon_weight
        self.vq_weight = vq_weight
        self.depth_weight = depth_weight
        self.depth_entropy_weight = depth_entropy_weight
        self.depth_smooth_weight = depth_smooth_weight
        self.depth_target = depth_target
        self.bit_budget_weight = bit_budget_weight
        self.bit_budget_target = bit_budget_target
        self.bit_budget_margin = bit_budget_margin
        self.codebook_entropy_weight = codebook_entropy_weight
        self.codebook_size = codebook_size
        self.bits_per_codebook = math.log2(max(2, codebook_size))

    def forward(
        self,
        model_out: Dict[str, torch.Tensor],
        target_fused: torch.Tensor,
        depth_target: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # target_fused: [B, T, D] aligned with recon_fused
        recon = model_out["recon_fused"]

        # padding_mask: True for padding. Convert to float weights where 1=valid.
        if padding_mask is not None:
            mask = (~padding_mask.bool()).float().to(recon.device)
        else:
            mask = recon.new_ones(recon.size(0), recon.size(1))
        if mask.size(1) != recon.size(1):
            # Resize mask to match recon temporal length (nearest to preserve binary nature)
            mask = F.interpolate(mask.unsqueeze(1), size=recon.size(1), mode="nearest").squeeze(1)
        valid = mask.sum().clamp(min=1e-6)

        recon_per_frame = (recon - target_fused).pow(2).mean(dim=-1)
        recon_loss = (recon_per_frame * mask).sum() / valid

        vq_loss = model_out.get("vq_loss", torch.tensor(0.0, device=recon.device))

        depth_prob = model_out.get("depth_prob")
        depth_logits = model_out.get("depth_logits")
        depth_penalty = torch.tensor(0.0, device=recon.device)
        depth_ce = torch.tensor(0.0, device=recon.device)
        bit_budget_penalty = torch.tensor(0.0, device=recon.device)
        bit_estimate = torch.tensor(0.0, device=recon.device)
        depth_entropy = torch.tensor(0.0, device=recon.device)
        depth_smooth = torch.tensor(0.0, device=recon.device)
        codebook_entropy = torch.tensor(0.0, device=recon.device)

        expected_depth = None
        if depth_prob is not None:
            depth_idx = torch.arange(1, depth_prob.size(-1) + 1, device=depth_prob.device, dtype=torch.float32)
            expected_depth = (depth_prob * depth_idx).sum(dim=-1)
            depth_entropy = ((depth_prob.clamp_min(1e-8).log() * depth_prob).sum(dim=-1) * mask).sum() / valid
            if expected_depth.size(1) > 1:
                smooth_mask = mask[:, 1:] * mask[:, :-1]
                smooth_valid = smooth_mask.sum().clamp(min=1e-6)
                depth_smooth = (
                    (expected_depth[:, 1:] - expected_depth[:, :-1]).pow(2) * smooth_mask
                ).sum() / smooth_valid

            if depth_target is not None and depth_logits is not None:
                depth_target = depth_target.to(depth_prob.device)
                depth_target_clamped = depth_target.clamp(1, depth_logits.size(-1))
                depth_ce_full = F.cross_entropy(
                    depth_logits.view(-1, depth_logits.size(-1)), depth_target_clamped.view(-1) - 1, reduction="none"
                ).view_as(depth_target_clamped)
                depth_ce = (depth_ce_full * mask).sum() / valid
                depth_penalty = (((expected_depth - depth_target_clamped.float()) ** 2) * mask).sum() / valid
            else:
                # Symmetric penalty around depth_target to avoid collapsing to minimum depth
                depth_penalty = ((expected_depth - float(self.depth_target)) ** 2 * mask).sum() / valid

            bits_per_frame = expected_depth * self.bits_per_codebook
            bit_estimate = (bits_per_frame * mask).sum() / valid
            # Band budget: only penalize when outside [target - margin, target + margin]
            target = float(self.bit_budget_target)
            margin = float(self.bit_budget_margin)
            lower = target - margin if margin > 0 else target
            upper = target + margin if margin > 0 else target
            over = F.relu(bit_estimate - upper)
            under = F.relu(lower - bit_estimate)
            bit_budget_penalty = over.pow(2) + under.pow(2)

        # Encourage higher codebook usage via perplexity proxy if available
        perplexity = model_out.get("perplexity") if isinstance(model_out, dict) else None
        if perplexity is not None:
            # Encourage perplexity to approach codebook_size
            target_perp = float(self.codebook_size)
            perp_safe = torch.clamp(perplexity, min=1e-6)
            codebook_entropy = ((perp_safe - target_perp) / target_perp).pow(2).mean()

        total = (
            self.recon_weight * recon_loss
            + self.vq_weight * vq_loss
            + self.depth_weight * (depth_ce + depth_penalty)
            + self.bit_budget_weight * bit_budget_penalty
            - self.depth_entropy_weight * depth_entropy
            + self.depth_smooth_weight * depth_smooth
            - self.codebook_entropy_weight * codebook_entropy
        )
        return {
            "loss": total,
            "recon_loss": recon_loss,
            "vq_loss": vq_loss,
            "depth_loss": depth_ce,
            "depth_penalty": depth_penalty,
            "depth_entropy": depth_entropy,
            "depth_smooth": depth_smooth,
            "bit_budget_penalty": bit_budget_penalty,
            "bit_estimate": bit_estimate,
            "codebook_entropy": codebook_entropy,
        }
