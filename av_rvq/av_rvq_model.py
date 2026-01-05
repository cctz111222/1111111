"""
AV-RVQ model components: encoder + optional decoder.
- AVRVQEncoder: multi-modal fusion -> importance -> adaptive RVQ.
- AVRVQDecoder: lightweight reconstructor from quantized latents to fused features.
- AVRVQ: wrapper combining encoder and decoder.

Assumes input audio/video features are already time-aligned: [B, T, D].
"""
import torch
import torch.nn as nn
from typing import Dict, Optional

from .rvq import AdaptiveRVQ
from .importance_map import MultiModalImportanceNet


class AVRVQEncoder(nn.Module):
    def __init__(
        self,
        audio_dim: int,
        video_dim: int,
        model_dim: int,
        hidden_dim: int,
        num_codebooks: int,
        codebook_size: int,
        commitment_cost: float = 0.25,
        fuse: str = "concat",
        dropout: float = 0.1,
        importance_mode: str = "av",
    ) -> None:
        super().__init__()
        assert fuse in {"concat", "add"}
        assert importance_mode in {"av", "audio"}
        self.fuse = fuse
        self.importance_mode = importance_mode
        self.audio_proj = nn.Linear(audio_dim, model_dim)
        self.video_proj = nn.Linear(video_dim, model_dim)
        quant_dim = model_dim * 2 if fuse == "concat" else model_dim
        self.importance = MultiModalImportanceNet(
            audio_dim=model_dim,
            video_dim=model_dim,
            hidden_dim=hidden_dim,
            num_codebooks=num_codebooks,
            fuse=fuse,
            dropout=dropout,
        )
        self.quantizer = AdaptiveRVQ(
            codebook_size=codebook_size,
            code_dim=quant_dim,
            num_codebooks=num_codebooks,
            commitment_cost=commitment_cost,
        )
        self.pre_ln = nn.LayerNorm(quant_dim)

    def forward(self, audio_feat: torch.Tensor, video_feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        # audio_feat, video_feat: [B, T, D]
        a = self.audio_proj(audio_feat)
        v = self.video_proj(video_feat)
        # importance can drop video when running audio-only baseline
        imp_video = v if self.importance_mode == "av" else torch.zeros_like(v)
        imp_out = self.importance(a, imp_video)
        depth_map = imp_out["depth_map"]
        # fuse for quantization
        if self.fuse == "concat":
            fused = torch.cat([a, v], dim=-1)
        else:
            fused = a + v
        fused = self.pre_ln(fused)
        q_out = self.quantizer(fused, depth_map=depth_map)
        return {
            "fused": fused,
            "depth_map": depth_map,
            "depth_prob": imp_out["depth_prob"],
            "depth_logits": imp_out["depth_logits"],
            "expected_depth": imp_out["expected_depth"],
            "quantized": q_out["quantized"],
            "codes": q_out["codes"],
            "vq_loss": q_out["vq_loss"],
            "perplexity": q_out["perplexity"],
        }


class AVRVQDecoder(nn.Module):
    def __init__(self, quant_dim: int, out_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(quant_dim),
            nn.Linear(quant_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, quantized: torch.Tensor) -> torch.Tensor:
        return self.mlp(quantized)


class AVRVQ(nn.Module):
    def __init__(
        self,
        audio_dim: int,
        video_dim: int,
        model_dim: int,
        hidden_dim: int,
        num_codebooks: int,
        codebook_size: int,
        commitment_cost: float = 0.25,
        fuse: str = "concat",
        dropout: float = 0.1,
        recon_hidden: int = 512,
        importance_mode: str = "av",
    ) -> None:
        super().__init__()
        self.encoder = AVRVQEncoder(
            audio_dim=audio_dim,
            video_dim=video_dim,
            model_dim=model_dim,
            hidden_dim=hidden_dim,
            num_codebooks=num_codebooks,
            codebook_size=codebook_size,
            commitment_cost=commitment_cost,
            fuse=fuse,
            dropout=dropout,
            importance_mode=importance_mode,
        )
        quant_dim = model_dim * 2 if fuse == "concat" else model_dim
        self.decoder = AVRVQDecoder(quant_dim=quant_dim, out_dim=quant_dim, hidden_dim=recon_hidden)

    def forward(self, audio_feat: torch.Tensor, video_feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        enc = self.encoder(audio_feat, video_feat)
        recon_fused = self.decoder(enc["quantized"])
        enc["recon_fused"] = recon_fused
        return enc
