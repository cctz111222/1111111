"""
Importance prediction modules for AV-RVQ.
- ImportanceMapPredictor: MLP head that maps fused features -> per-frame importance logits.
- MultiModalImportanceNet: lightweight fusion + importance prediction over audio/video.

All feature tensors are [B, T, D]. Depth logits predict distribution over {1..num_codebooks}.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict


class ImportanceMapPredictor(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_codebooks: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_codebooks = num_codebooks
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_codebooks),
        )

    def forward(self, fused: torch.Tensor) -> Dict[str, torch.Tensor]:
        # fused: [B, T, D]
        depth_logits = self.mlp(fused)  # [B, T, K]
        depth_prob = F.softmax(depth_logits, dim=-1)
        expected_depth = (depth_prob * torch.arange(1, self.num_codebooks + 1, device=fused.device)).sum(dim=-1)
        depth_map = depth_prob.argmax(dim=-1) + 1  # discrete depth in [1, K]
        return {
            "depth_logits": depth_logits,
            "depth_prob": depth_prob,
            "expected_depth": expected_depth,
            "depth_map": depth_map,
        }


class MultiModalImportanceNet(nn.Module):
    def __init__(
        self,
        audio_dim: int,
        video_dim: int,
        hidden_dim: int,
        num_codebooks: int,
        fuse: str = "concat",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert fuse in {"concat", "add"}
        self.fuse = fuse
        fuse_dim = audio_dim + video_dim if fuse == "concat" else max(audio_dim, video_dim)
        if fuse == "add" and audio_dim != video_dim:
            self.proj_audio = nn.Linear(audio_dim, fuse_dim)
            self.proj_video = nn.Linear(video_dim, fuse_dim)
        else:
            self.proj_audio = None
            self.proj_video = None
        self.importance = ImportanceMapPredictor(fuse_dim, hidden_dim, num_codebooks, dropout)

    def forward(self, audio_feat: torch.Tensor, video_feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        # audio_feat, video_feat: [B, T, D]
        if self.fuse == "concat":
            fused = torch.cat([audio_feat, video_feat], dim=-1)
        else:
            a = self.proj_audio(audio_feat) if self.proj_audio is not None else audio_feat
            v = self.proj_video(video_feat) if self.proj_video is not None else video_feat
            fused = a + v
        return self.importance(fused)
