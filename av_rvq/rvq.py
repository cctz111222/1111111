"""
Residual Vector Quantization core modules for AV-RVQ.
- ResidualVectorQuantizer: fixed-depth RVQ.
- AdaptiveRVQ: variable-depth RVQ driven by per-frame depth map (e.g., importance map).

All tensors are assumed in shape [B, T, D] unless noted.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List


class ResidualVectorQuantizer(nn.Module):
    def __init__(
        self,
        codebook_size: int,
        code_dim: int,
        num_codebooks: int,
        commitment_cost: float = 0.25,
    ) -> None:
        """Standard residual vector quantizer with fixed depth.

        Args:
            codebook_size: number of entries per codebook.
            code_dim: dimensionality of each code vector.
            num_codebooks: depth (stages) of RVQ.
            commitment_cost: beta for commitment loss.
        """
        super().__init__()
        self.codebook_size = codebook_size
        self.code_dim = code_dim
        self.num_codebooks = num_codebooks
        self.commitment_cost = commitment_cost

        self.codebooks = nn.ParameterList(
            [nn.Parameter(torch.randn(codebook_size, code_dim)) for _ in range(num_codebooks)]
        )
        self._init_codebooks()

    def _init_codebooks(self) -> None:
        for cb in self.codebooks:
            nn.init.uniform_(cb, -1.0 / self.code_dim, 1.0 / self.code_dim)

    @torch.no_grad()
    def _nearest_code(self, residual: torch.Tensor, codebook: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # residual: [B, T, D], codebook: [K, D]
        # returns indices [B, T] and quantized [B, T, D]
        flat_res = residual.reshape(-1, self.code_dim)
        dists = (
            flat_res.pow(2).sum(dim=1, keepdim=True)
            - 2 * flat_res @ codebook.t()
            + codebook.pow(2).sum(dim=1)
        )
        indices = torch.argmin(dists, dim=1)
        quantized = codebook[indices].view_as(residual)
        return indices.view(residual.shape[0], residual.shape[1]), quantized

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        residual = x
        all_indices: List[torch.Tensor] = []
        all_quantized: List[torch.Tensor] = []
        commit_loss = 0.0

        for codebook in self.codebooks:
            prev_residual = residual
            indices, quantized = self._nearest_code(prev_residual, codebook)
            all_indices.append(indices)
            all_quantized.append(quantized)
            residual = prev_residual - quantized
            commit_loss = commit_loss + F.mse_loss(prev_residual.detach(), quantized)

        quantized_sum = torch.stack(all_quantized, dim=0).sum(dim=0)
        vq_loss = commit_loss * self.commitment_cost

        # Perplexity for monitoring
        flat_indices = torch.stack(all_indices, dim=0).reshape(self.num_codebooks, -1)
        onehot = F.one_hot(flat_indices, num_classes=self.codebook_size).float()
        probs = onehot.mean(dim=1)
        perplexity = torch.exp(-torch.sum(probs * torch.log(probs.clamp(min=1e-10)), dim=1)).mean()

        return {
            "quantized": quantized_sum,
            "codes": all_indices,
            "vq_loss": vq_loss,
            "perplexity": perplexity,
        }


class AdaptiveRVQ(ResidualVectorQuantizer):
    def __init__(
        self,
        codebook_size: int,
        code_dim: int,
        num_codebooks: int,
        commitment_cost: float = 0.25,
    ) -> None:
        """RVQ with variable depth controlled by a depth map.

        depth_map can be an integer tensor [B, T] in [1, num_codebooks],
        typically produced from an importance predictor.
        """
        super().__init__(codebook_size, code_dim, num_codebooks, commitment_cost)

    def forward(self, x: torch.Tensor, depth_map: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        if depth_map is None:
            depth_map = x.new_full(x.shape[:2], self.num_codebooks, dtype=torch.long)
        depth_map = depth_map.clamp(min=1, max=self.num_codebooks)

        residual = x
        all_indices: List[torch.Tensor] = []
        all_quantized: List[torch.Tensor] = []
        commit_loss = 0.0

        for i, codebook in enumerate(self.codebooks):
            stage = i + 1
            active_mask = (depth_map >= stage).float().unsqueeze(-1)  # [B, T, 1]
            if active_mask.sum() == 0:
                all_indices.append(x.new_zeros(x.shape[0], x.shape[1], dtype=torch.long))
                all_quantized.append(torch.zeros_like(x))
                continue

            prev_residual = residual
            indices, quantized = self._nearest_code(prev_residual, codebook)
            quantized = quantized * active_mask
            residual = prev_residual - quantized

            all_indices.append(indices)
            all_quantized.append(quantized)

            commit_loss = commit_loss + F.mse_loss(prev_residual.detach(), quantized)

        quantized_sum = torch.stack(all_quantized, dim=0).sum(dim=0)
        vq_loss = commit_loss * self.commitment_cost

        flat_indices = torch.stack(all_indices, dim=0).reshape(self.num_codebooks, -1)
        onehot = F.one_hot(flat_indices, num_classes=self.codebook_size).float()
        probs = onehot.mean(dim=1)
        perplexity = torch.exp(-torch.sum(probs * torch.log(probs.clamp(min=1e-10)), dim=1)).mean()

        return {
            "quantized": quantized_sum,
            "codes": all_indices,
            "vq_loss": vq_loss,
            "perplexity": perplexity,
            "depth_map": depth_map,
        }
