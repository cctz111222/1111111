"""Evaluate Reconstruction Error (MSE) and Bitrate (kbps) for AV-RVQ.
Use this when you don't have text labels for WER/CER.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, Any, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add project root to path
sys.path.append(os.getcwd())

from avhubert.av_rvq.av_rvq_model import AVRVQ
from avhubert.av_rvq.av_rvq_dataset import AVRVQDataset

def _infer_dims_and_cfg_from_checkpoint(checkpoint: Dict[str, Any]) -> Tuple[int, int, Dict[str, Any]]:
    args_dict = checkpoint.get("args", {}) or {}
    state_dict = checkpoint["model_state_dict"]

    if "encoder.audio_proj.weight" in state_dict:
        audio_dim = state_dict["encoder.audio_proj.weight"].shape[1]
    elif "audio_proj.weight" in state_dict:
        audio_dim = state_dict["audio_proj.weight"].shape[1]
    else:
        audio_dim = int(args_dict.get("audio_dim", 80))

    if "encoder.video_proj.weight" in state_dict:
        video_dim = state_dict["encoder.video_proj.weight"].shape[1]
    elif "video_proj.weight" in state_dict:
        video_dim = state_dict["video_proj.weight"].shape[1]
    else:
        video_dim = int(args_dict.get("video_dim", 512))

    model_cfg = {
        "model_dim": int(args_dict.get("model_dim", 256)),
        "hidden_dim": int(args_dict.get("hidden_dim", 256)),
        "num_codebooks": int(args_dict.get("num_codebooks", 4)),
        "codebook_size": int(args_dict.get("codebook_size", 256)),
        "commitment_cost": float(args_dict.get("commitment_cost", 0.25)),
        "fuse": str(args_dict.get("fuse", "concat")),
        "importance_mode": str(args_dict.get("importance_mode", "av")),
    }
    return audio_dim, video_dim, model_cfg

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Evaluate AV-RVQ Reconstruction and Bitrate")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--manifest", type=str, required=True, help="Path to test manifest")
    parser.add_argument("--out", type=str, default="recon_results.json", help="Output JSON")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--fps", type=float, default=25.0, help="Feature frame rate")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    audio_dim, video_dim, model_cfg = _infer_dims_and_cfg_from_checkpoint(ckpt)
    
    model = AVRVQ(audio_dim=audio_dim, video_dim=video_dim, **model_cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    
    dataset = AVRVQDataset(
        manifest_path=args.manifest,
        sample_rate=int(ckpt.get("args", {}).get("sample_rate", 25000)),
        stack_order_audio=int(ckpt.get("args", {}).get("stack_order_audio", 1)),
        modalities=["audio", "video"],
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=AVRVQDataset.collate)
    
    total_mse = 0.0
    total_frames = 0
    total_expected_depth = 0.0
    
    codebook_bits = math.log2(model_cfg["codebook_size"])
    
    print(f"Evaluating {args.checkpoint} on {args.manifest}...")
    for batch in tqdm(loader):
        if batch["audio"] is None or batch["video"] is None:
            continue
            
        audio = batch["audio"].to(device)
        video = batch["video"].to(device)
        padding_mask = batch["padding_mask"].to(device)
        
        # Prepare features
        audio_feat = audio.transpose(1, 2)
        video_feat = video.mean(dim=[3, 4]).transpose(1, 2)
        
        # Forward
        out = model(audio_feat, video_feat)
        
        fused = out["fused"]
        recon = out["recon_fused"]
        expected_depth = out["expected_depth"] # [B, T]
        
        # Compute MSE
        mask = (~padding_mask).float().unsqueeze(-1)
        mse_per_frame = (fused - recon).pow(2) * mask
        total_mse += mse_per_frame.sum().item()
        
        # Compute Bitrate stats
        total_expected_depth += (expected_depth * mask.squeeze(-1)).sum().item()
        total_frames += mask.sum().item()

    avg_mse = total_mse / (total_frames * fused.size(-1))
    avg_depth = total_expected_depth / total_frames
    bitrate_kbps = (avg_depth * codebook_bits * args.fps) / 1000.0
    
    results = {
        "checkpoint": args.checkpoint,
        "manifest": args.manifest,
        "avg_mse": avg_mse,
        "avg_depth": avg_depth,
        "bitrate_kbps": bitrate_kbps,
        "total_frames": total_frames
    }
    
    print("\nResults:")
    print(f"  Average MSE: {avg_mse:.6f}")
    print(f"  Average Depth: {avg_depth:.2f}")
    print(f"  Bitrate: {bitrate_kbps:.2f} kbps")
    
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {args.out}")

if __name__ == "__main__":
    main()
