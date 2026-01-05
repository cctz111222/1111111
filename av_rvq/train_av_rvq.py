"""
Minimal training loop for AV-RVQ on aligned audio-video data.
This is a starter script; adapt for distributed training and logging as needed.
"""
import argparse
import torch
import os
import logging
import json
from typing import Optional, List, Tuple, Dict, Any
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

try:
    from .av_rvq_dataset import AVRVQDataset
except ImportError:
    AVRVQDataset = None
from .av_rvq_model import AVRVQ
from .losses import AVRVQLoss
try:
    from .teacher import HuBERTFusionTeacher
except ImportError:
    HuBERTFusionTeacher = None
from ..resnet import ResNet, BasicBlock


_mask_cache = {}


class SemanticMotionExtractor(torch.nn.Module):
    """
    Advanced motion extractor using a visual frontend to compute 
    Multiscale Semantic Motion (MSM) based on feature-space cosine distance.
    """
    def __init__(self, frontend: Optional[torch.nn.Module] = None) -> None:
        super().__init__()
        if frontend is None:
            # Default to ResNet-18 architecture
            self.frontend = ResNet(BasicBlock, [2, 2, 2, 2])
        else:
            self.frontend = frontend
        self.frontend.eval()

    @torch.no_grad()
    def forward(self, video: torch.Tensor) -> torch.Tensor:
        # video: [B, C, T, H, W]
        B, C, T, H, W = video.shape
        # Reshape for frontend: [B*T, C, H, W]
        x = video.transpose(1, 2).reshape(B * T, C, H, W)
        # If grayscale, repeat to 3 channels for standard ResNet
        if C == 1:
            x = x.repeat(1, 3, 1, 1)
        
        # Extract features
        feats = self.frontend(x)  # [B*T, D]
        if isinstance(feats, (list, tuple)):
            feats = feats[-1]
        feats = feats.view(B, T, -1)
        
        # Compute Multiscale Semantic Motion (MSM)
        # MSM_t = sum_{k} w_k * (1 - cos_sim(f_t, f_{t-k}))
        feats_norm = torch.nn.functional.normalize(feats, p=2, dim=-1)
        
        msm = torch.zeros(B, T, device=video.device)
        scales = [1, 2, 4]
        weights = [0.5, 0.3, 0.2]
        
        for k, w in zip(scales, weights):
            # cos_sim(f_t, f_{t-k})
            sim = (feats_norm[:, k:] * feats_norm[:, :-k]).sum(dim=-1)
            dist = 1.0 - sim
            # Pad start with the first available distance to maintain length T
            dist_padded = torch.cat([dist[:, :1].expand(-1, k), dist], dim=1)
            msm += w * dist_padded
            
        return msm


def _get_mouth_mask(h: int, w: int, device: torch.device) -> torch.Tensor:
    key = (h, w, device)
    if key not in _mask_cache:
        ys = torch.linspace(0, 1, h, device=device)
        xs = torch.linspace(0, 1, w, device=device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        center_y = 0.75
        center_x = 0.5
        sigma_y = 0.12
        sigma_x = 0.16
        mask = (
            torch.exp(-((grid_y - center_y) ** 2) / (2 * sigma_y**2))
            * torch.exp(-((grid_x - center_x) ** 2) / (2 * sigma_x**2))
        )
        mask = mask.to(torch.float32)
        _mask_cache[key] = mask
    return _mask_cache[key]


def compute_mouth_motion(video: torch.Tensor, extractor: Optional[SemanticMotionExtractor] = None) -> torch.Tensor:
    # video: [B, C, T, H, W]
    if extractor is not None:
        return extractor(video)
    
    # Fallback to pixel-based motion if no semantic extractor is provided
    if video.shape[2] <= 1:
        return video.new_zeros(video.shape[0], video.shape[2])
    diffs = (video[:, :, 1:] - video[:, :, :-1]).abs()
    _, _, _, h, w = video.shape
    mask = _get_mouth_mask(h, w, device=video.device)
    masked_diffs = diffs * mask.unsqueeze(0).unsqueeze(0)
    energy = masked_diffs.mean(dim=[1, 3, 4])
    tail = energy[:, -1:].clone()
    return torch.cat([energy, tail], dim=1)


def align_signal_length(signal: torch.Tensor, length: int) -> torch.Tensor:
    if length == 0 or signal.numel() == 0:
        return signal.new_zeros(signal.shape[0], length)
    if signal.shape[1] >= length:
        return signal[:, :length]
    if signal.shape[1] == 0:
        return signal.new_zeros(signal.shape[0], length)
    tail = signal[:, -1:].expand(-1, length - signal.shape[1])
    return torch.cat([signal, tail], dim=1)


def motion_to_depth_target(motion: torch.Tensor, num_codebooks: int, quantile_bins: bool = True) -> torch.Tensor:
    if motion.numel() == 0:
        return motion.new_zeros(motion.shape[0], motion.shape[1], dtype=torch.long) + 1
    if quantile_bins and motion.shape[1] > 1:
        # Use log scaling to increase discriminability of small motion values and avoid quantile collapse
        motion_scaled = torch.log1p(motion * 100.0)
        qs = torch.linspace(0.0, 1.0, steps=num_codebooks + 1, device=motion.device)
        edges = torch.quantile(motion_scaled, qs[1:-1])  # 1D boundaries
        depth = torch.bucketize(motion_scaled, edges, right=False) + 1
        return depth.clamp(1, num_codebooks).long()
    mins, _ = motion.min(dim=1, keepdim=True)
    maxs, _ = motion.max(dim=1, keepdim=True)
    span = (maxs - mins).clamp(min=1e-6)
    normalized = (motion - mins) / span
    depth = 1 + normalized * float(num_codebooks - 1)
    return depth.round().clamp(1, num_codebooks).long()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--audio_dim", type=int, default=80)  # fbank dim * stack_order
    p.add_argument("--video_dim", type=int, default=512)  # depends on visual encoder output
    p.add_argument("--model_dim", type=int, default=256)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--num_codebooks", type=int, default=4)
    p.add_argument("--codebook_size", type=int, default=256)
    p.add_argument("--commitment_cost", type=float, default=0.25)
    p.add_argument("--depth_target", type=int, default=1)
    p.add_argument(
        "--depth_penalty_weight",
        type=float,
        default=0.1,
        help="weight for depth_ce + depth_penalty term",
    )
    p.add_argument(
        "--depth_entropy_weight",
        type=float,
        default=0.01,
        help="entropy regularizer on depth distribution to encourage spread",
    )
    p.add_argument(
        "--depth_smooth_weight",
        type=float,
        default=0.01,
        help="temporal smoothness penalty on expected depth across frames",
    )
    p.add_argument("--bit_budget_weight", type=float, default=0.2)
    p.add_argument("--bit_budget_target", type=float, default=24.0)
    p.add_argument(
        "--bit_budget_margin",
        type=float,
        default=1.0,
        help="tolerance band around bit budget target; penalty triggers only outside [target-margin, target+margin]",
    )
    p.add_argument(
        "--codebook_entropy_weight",
        type=float,
        default=0.0,
        help="regularizer encouraging higher codebook usage (via perplexity proxy)",
    )
    p.add_argument("--motion_quantile_bins", action="store_true", default=True, help="use quantile binning for motion->depth targets (default: on)")
    p.add_argument("--importance_mode", type=str, default="av", choices=["av", "audio"], help="importance uses audio+video or audio-only")
    p.add_argument("--no_motion_depth", action="store_true", help="disable motion-derived depth supervision")
    p.add_argument("--fuse", type=str, default="concat", choices=["concat", "add"])
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--sample_rate", type=int, default=25000)
    p.add_argument("--stack_order_audio", type=int, default=1)
    p.add_argument("--val_manifest", type=str, default=None)
    p.add_argument("--val_batch_size", type=int, default=None)
    p.add_argument("--use_teacher", action="store_true")
    p.add_argument("--teacher_dim", type=int, default=768)
    p.add_argument("--semantic_motion", action="store_true", help="use semantic motion extraction (MSM) instead of pixel difference")
    p.add_argument("--output_dir", type=str, default="checkpoints", help="directory to save logs and checkpoints")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Setup output directory and logging
    os.makedirs(args.output_dir, exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(args.output_dir, "train.log"),
        filemode='a',
        format='%(asctime)s - %(levelname)s - %(message)s',
        level=logging.INFO
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    logging.getLogger('').addHandler(console)
    
    logging.info(f"Config: {args}")

    motion_extractor = SemanticMotionExtractor().to(device) if args.semantic_motion else None

    dataset = AVRVQDataset(
        manifest_path=args.manifest,
        sample_rate=args.sample_rate,
        stack_order_audio=args.stack_order_audio,
        modalities=["audio", "video"],
        return_waveform=args.use_teacher,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=AVRVQDataset.collate,
    )
    val_loader = (
        DataLoader(
            AVRVQDataset(
                manifest_path=args.val_manifest,
                sample_rate=args.sample_rate,
                stack_order_audio=args.stack_order_audio,
                modalities=["audio", "video"],
                return_waveform=args.use_teacher,
            ),
            batch_size=args.val_batch_size or args.batch_size,
            shuffle=False,
            num_workers=max(1, args.num_workers // 2),
            collate_fn=AVRVQDataset.collate,
        )
        if args.val_manifest
        else None
    )

    quant_dim = args.model_dim * (2 if args.fuse == "concat" else 1)
    teacher_proj = (
        torch.nn.Linear(args.teacher_dim, quant_dim).to(device) if args.use_teacher else None
    )
    teacher = (
        HuBERTFusionTeacher(device, orig_sample_rate=args.sample_rate)
        if args.use_teacher
        else None
    )
    model = None
    criterion = AVRVQLoss(
        depth_weight=args.depth_penalty_weight,
        depth_entropy_weight=args.depth_entropy_weight,
        depth_smooth_weight=args.depth_smooth_weight,
        depth_target=args.depth_target,
        bit_budget_weight=args.bit_budget_weight,
        bit_budget_target=args.bit_budget_target,
        bit_budget_margin=args.bit_budget_margin,
        codebook_entropy_weight=args.codebook_entropy_weight,
        codebook_size=args.codebook_size,
    )
    optim = None

    # create model lazily after seeing the first batch to match actual feature dims
    model_dim_cfg = {
        "model_dim": args.model_dim,
        "hidden_dim": args.hidden_dim,
        "num_codebooks": args.num_codebooks,
        "codebook_size": args.codebook_size,
        "commitment_cost": args.commitment_cost,
        "fuse": args.fuse,
        "importance_mode": args.importance_mode,
    }

    def build_model(audio_dim_real: int, video_dim_real: int):
        m = AVRVQ(
            audio_dim=audio_dim_real,
            video_dim=video_dim_real,
            **model_dim_cfg,
        ).to(device)
        params = list(m.parameters())
        if teacher_proj is not None:
            params += list(teacher_proj.parameters())
        opt = torch.optim.Adam(params, lr=args.lr)
        return m, opt

    # training
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    best_val_loss = float('inf')
    scaler = GradScaler("cuda" if torch.cuda.is_available() else "cpu")

    model_train = True
    if model_train:
        pass
    for epoch in range(args.epochs):
        motion_avg = 0.0
        for batch_idx, batch in enumerate(loader):
            audio = batch["audio"].to(device) if batch["audio"] is not None else None
            video = batch["video"].to(device) if batch["video"] is not None else None
            padding_mask = batch.get("padding_mask")
            if audio is None or video is None:
                continue
            audio_feat = audio.transpose(1, 2)  # [B, T, F]
            motion_signal = compute_mouth_motion(video, extractor=motion_extractor)
            motion_signal = align_signal_length(motion_signal, audio_feat.size(1))
            motion_avg = motion_signal.mean().item() if motion_signal.numel() > 0 else 0.0
            depth_motion_target = None
            if not args.no_motion_depth:
                depth_motion_target = motion_to_depth_target(
                    motion_signal, args.num_codebooks, quantile_bins=args.motion_quantile_bins
                )
            # collapse video dims to [B, T, C] by spatial mean for this simple trainer
            video_feat = video.mean(dim=[3, 4])  # [B, C, T]
            video_feat = video_feat.transpose(1, 2)  # [B, T, C]

            if model is None:
                audio_dim_real = audio_feat.shape[-1]
                video_dim_real = video_feat.shape[-1]
                model, optim = build_model(audio_dim_real, video_dim_real)
                model.train()
                logging.info(f"[init] inferred audio_dim={audio_dim_real}, video_dim={video_dim_real}")

            with autocast("cuda", enabled=torch.cuda.is_available()):
                out = model(audio_feat, video_feat)
            fused_target = out["fused"].detach()
            target_fused = fused_target
            if teacher is not None and teacher_proj is not None:
                audio_waveform = batch.get("audio_waveform")
                waveform_lengths = batch.get("waveform_lengths")
                if audio_waveform is not None and waveform_lengths is not None:
                    teacher_outputs = teacher(audio_waveform, waveform_lengths)
                    if teacher_outputs:
                        teacher_tensor = torch.zeros(
                            audio_feat.size(0), audio_feat.size(1), args.teacher_dim, device=device
                        )
                        for idx, feat in teacher_outputs:
                            aligned = HuBERTFusionTeacher.align_to_audio(feat, audio_feat.size(1)).to(device)
                            teacher_tensor[idx] = aligned
                        target_fused = teacher_proj(teacher_tensor)
            loss_dict = criterion(
                out,
                target_fused=target_fused,
                depth_target=depth_motion_target,
                padding_mask=padding_mask,
            )

            optim.zero_grad()
            scaler.scale(loss_dict["loss"]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optim)
            scaler.update()
            
            if batch_idx % 10 == 0:
                print(f"  [Epoch {epoch} Batch {batch_idx}] Loss: {loss_dict['loss'].item():.4f}")

        depth_map = out.get("depth_map")
        depth_counts = (
            depth_map.reshape(-1) if depth_map is not None else torch.tensor([])
        )
        # summarize importance depth usage and perplexity
        depth_summary = (
            ",".join(
                f"d{int(d)}:{(depth_counts == d).float().mean().item():.2f}"
                for d in torch.unique(depth_counts)[:5]
            )
            if depth_counts.numel() > 0
            else ""
        )
        perp = out.get("perplexity")
        perp_str = f"perp={perp.item():.2f}" if isinstance(perp, torch.Tensor) else "perp=-"
        avg_depth = depth_counts.float().mean().item() if depth_counts.numel() > 0 else 0.0
        # Fix: bit_estimate should be avg_depth * bits_per_codebook
        # Previously it was multiplying by num_codebooks twice effectively
        bits_per_codebook = torch.log2(torch.tensor(args.codebook_size)).item()
        bit_estimate = avg_depth * bits_per_codebook
        
        # Calculate compression ratio (Input Feature Bits / Quantized Bits)
        # Input is float32 (32 bits) * (Audio Dim + Video Dim)
        # Note: This is feature compression ratio, not raw audio compression ratio.
        if model is not None:
            input_dim = model.encoder.audio_proj.in_features + model.encoder.video_proj.in_features
            raw_bits = input_dim * 32
            compression_ratio = raw_bits / (bit_estimate + 1e-6)
        else:
            compression_ratio = 0.0

        loss_device = loss_dict["loss"].device
        depth_penalty_val = loss_dict.get(
            "depth_penalty", torch.tensor(0.0, device=loss_device)
        ).item()
        bit_penalty_val = loss_dict.get(
            "bit_budget_penalty", torch.tensor(0.0, device=loss_device)
        ).item()
        bits_from_loss = loss_dict.get("bit_estimate", torch.tensor(0.0, device=loss_device)).item()
        
        log_msg = (
            f"epoch {epoch}: loss={loss_dict['loss'].item():.4f} "
            f"(recon={loss_dict['recon_loss'].item():.4f} vq={loss_dict['vq_loss'].item():.4f}) "
            f"depth_penalty={depth_penalty_val:.4f} bit_penalty={bit_penalty_val:.4f} "
            f"{perp_str} depths={depth_summary} avg_depth={avg_depth:.2f} "
            f"bits_loss≈{bits_from_loss:.1f} bits≈{bit_estimate:.1f} (Ratio: {compression_ratio:.1f}x) motion={motion_avg:.4f}"
        )
        logging.info(log_msg)
        print(log_msg)

        # Save checkpoint
        checkpoint_path = os.path.join(args.output_dir, f"checkpoint_epoch_{epoch}.pt")
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optim.state_dict(),
            'loss': loss_dict['loss'].item(),
            'args': vars(args)
        }, checkpoint_path)
        logging.info(f"Saved checkpoint to {checkpoint_path}")

        if val_loader is not None:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for val_batch in val_loader:
                    val_audio = val_batch["audio"].to(device) if val_batch["audio"] is not None else None
                    val_video = val_batch["video"].to(device) if val_batch["video"] is not None else None
                    if val_audio is None or val_video is None:
                        continue
                    val_audio_feat = val_audio.transpose(1, 2)
                    val_motion_signal = compute_mouth_motion(val_video, extractor=motion_extractor)
                    val_motion_signal = align_signal_length(val_motion_signal, val_audio_feat.size(1))
                    val_depth_target = None
                    if not args.no_motion_depth:
                        val_depth_target = motion_to_depth_target(
                            val_motion_signal, args.num_codebooks, quantile_bins=args.motion_quantile_bins
                        )
                    val_video_feat = val_video.mean(dim=[3, 4]).transpose(1, 2)
                    with autocast("cuda", enabled=torch.cuda.is_available()):
                        val_out = model(val_audio_feat, val_video_feat)
                    val_target = val_out["fused"].detach()
                    if teacher is not None and teacher_proj is not None:
                        val_waveform = val_batch.get("audio_waveform")
                        val_lengths = val_batch.get("waveform_lengths")
                        if val_waveform is not None and val_lengths is not None:
                            teacher_outputs = teacher(val_waveform, val_lengths)
                            if teacher_outputs:
                                teacher_tensor = torch.zeros(
                                    val_audio_feat.size(0), val_audio_feat.size(1), args.teacher_dim, device=device
                                )
                                for idx, feat in teacher_outputs:
                                    aligned = HuBERTFusionTeacher.align_to_audio(
                                        feat, val_audio_feat.size(1)
                                    ).to(device)
                                    teacher_tensor[idx] = aligned
                                val_target = teacher_proj(teacher_tensor)
                    val_loss = criterion(
                        val_out,
                        target_fused=val_target,
                        depth_target=val_depth_target,
                        padding_mask=val_batch.get("padding_mask"),
                    )["loss"].item()
                    val_losses.append(val_loss)
            avg_val = sum(val_losses) / len(val_losses) if val_losses else 0.0
            logging.info(f"  validation loss={avg_val:.4f} (n={len(val_losses)})")
            print(f"  validation loss={avg_val:.4f} (n={len(val_losses)})") # Ensure console output

            # Save best model
            if avg_val < best_val_loss:
                best_val_loss = avg_val
                best_val_path = os.path.join(args.output_dir, "checkpoint_best.pt")
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'val_loss': avg_val,
                }, best_val_path)
                msg = f"*** New Best Model Saved! (Val Loss: {best_val_loss:.4f}) ***"
                logging.info(msg)
                print(msg)
            
            model.train()


if __name__ == "__main__":
    main()
