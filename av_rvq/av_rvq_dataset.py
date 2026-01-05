"""
Lightweight AV-RVQ dataset supporting arbitrary audio sample rate (e.g., 25 kHz).
Expects manifest in the same format as AV-HuBERT: first line root, then lines with
<id>\t<video_path>\t<audio_path>\t<num_frames>.
"""
import os
import logging
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import librosa
from scipy.io import wavfile

from .. import utils as custom_utils

logger = logging.getLogger(__name__)


def load_manifest(manifest_path: str) -> Tuple[str, List[Tuple[str, str]], List[int]]:
    names, sizes = [], []
    with open(manifest_path) as f:
        root = f.readline().strip()
        for line in f:
            items = line.strip().split("\t")
            if len(items) < 4:
                continue
            vid_path, aud_path, frames = items[1], items[2], int(items[3])
            names.append((vid_path, aud_path))
            sizes.append(frames)
    return root, names, sizes


def stack_frames(feats: np.ndarray, stack_order: int) -> np.ndarray:
    feat_dim = feats.shape[1]
    if len(feats) % stack_order != 0:
        res = stack_order - len(feats) % stack_order
        feats = np.concatenate([feats, np.zeros([res, feat_dim], dtype=feats.dtype)], axis=0)
    feats = feats.reshape((-1, stack_order, feat_dim)).reshape(-1, stack_order * feat_dim)
    return feats


class AVRVQDataset(Dataset):
    def __init__(
        self,
        manifest_path: str,
        sample_rate: int = 25000,
        stack_order_audio: int = 1,
        image_mean: float = 0,
        image_std: float = 1,
        image_crop_size: int = 88,
        image_aug: bool = False,
        normalize_audio: bool = False,
        modalities: Optional[List[str]] = None,
        return_waveform: bool = False,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.stack_order_audio = stack_order_audio
        self.normalize_audio = normalize_audio
        self.modalities = set(modalities or ["audio", "video"])
        self.return_waveform = return_waveform
        self.root, self.names, self.sizes = load_manifest(manifest_path)
        if image_aug:
            self.transform = custom_utils.Compose([
                custom_utils.Normalize(0.0, 255.0),
                custom_utils.RandomCrop((image_crop_size, image_crop_size)),
                custom_utils.HorizontalFlip(0.5),
                custom_utils.Normalize(image_mean, image_std),
            ])
        else:
            self.transform = custom_utils.Compose([
                custom_utils.Normalize(0.0, 255.0),
                custom_utils.CenterCrop((image_crop_size, image_crop_size)),
                custom_utils.Normalize(image_mean, image_std),
            ])
        logger.info(f"Loaded {len(self.names)} samples from {manifest_path}, sample_rate={sample_rate}")

    def __len__(self) -> int:
        return len(self.names)

    def load_video(self, path: str) -> np.ndarray:
        feats = custom_utils.load_video(os.path.join(self.root, path))
        feats = self.transform(feats)
        feats = np.expand_dims(feats, axis=-1)
        return feats

    def load_audio(self, path: str) -> Tuple[np.ndarray, np.ndarray]:
        sr, wav = wavfile.read(os.path.join(self.root, path))
        if sr != self.sample_rate:
            raise ValueError(f"Expected sample_rate {self.sample_rate}, got {sr} for {path}")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = wav.astype(np.float32)
        if wav.dtype == np.int16 or wav.dtype == np.int32:
            max_val = np.iinfo(wav.dtype).max
            wav = wav / max_val
        
        # Use librosa to compute log-filterbank features (similar to python_speech_features.logfbank)
        hop_length = int(0.01 * sr)
        win_length = int(0.025 * sr)
        n_mels = 26
        n_fft = 1
        while n_fft < win_length:
            n_fft *= 2
            
        melspec = librosa.feature.melspectrogram(
            y=wav, sr=sr, n_fft=n_fft, hop_length=hop_length, win_length=win_length, n_mels=n_mels, fmin=0, fmax=sr/2, window='hamming'
        )
        # logfbank uses log(feat), librosa uses power_to_db or log
        feats = np.log(melspec + 1e-10).T.astype(np.float32)
        
        feats = stack_frames(feats, self.stack_order_audio)
        return feats, wav

    def __getitem__(self, index: int) -> Dict[str, Any]:
        vid_path, aud_path = self.names[index]
        video_feats = self.load_video(vid_path) if "video" in self.modalities else None
        audio_result = self.load_audio(aud_path) if "audio" in self.modalities else None
        audio_feats, audio_waveform = (audio_result if isinstance(audio_result, tuple) else (audio_result, None))
        if audio_feats is not None:
            audio_feats = torch.from_numpy(audio_feats.astype(np.float32))
            if self.normalize_audio:
                with torch.no_grad():
                    audio_feats = F.layer_norm(audio_feats, audio_feats.shape[1:])
        if video_feats is not None:
            video_feats = torch.from_numpy(video_feats.astype(np.float32))
        audio_waveform_tensor = None
        if self.return_waveform and audio_waveform is not None:
            audio_waveform_tensor = torch.from_numpy(audio_waveform.astype(np.float32))
        return {
            "id": index,
            "audio": audio_feats,  # [T, F] float
            "video": video_feats,  # [T, H, W, 1] float
            "audio_waveform": audio_waveform_tensor,
        }

    @staticmethod
    def collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch = [b for b in batch if b is not None]
        if len(batch) == 0:
            return {}
        audio = [b["audio"] for b in batch]
        video = [b["video"] for b in batch]
        audio_present = audio[0] is not None
        video_present = video[0] is not None

        def pad_seq(seq_list, is_audio=True):
            lengths = [len(s) for s in seq_list]
            max_len = max(lengths)
            feat_shape = seq_list[0].shape[1:]
            out = seq_list[0].new_zeros(len(seq_list), max_len, *feat_shape)
            for i, s in enumerate(seq_list):
                out[i, : len(s)] = s
            if is_audio:
                out = out.transpose(1, 2)  # [B, T, F] -> [B, F, T]
            else:
                out = out.permute(0, 4, 1, 2, 3)  # [B, T, H, W, 1] -> [B, 1, T, H, W]
            padding_mask = torch.zeros(len(seq_list), max_len, dtype=torch.bool)
            for i, l in enumerate(lengths):
                if l < max_len:
                    padding_mask[i, l:] = True
            return out, padding_mask

        def pad_waveforms(waveforms: List[torch.Tensor]):
            lengths = [len(w) for w in waveforms]
            max_len = max(lengths)
            pad = torch.stack(
                [F.pad(w, (0, max_len - len(w))) for w in waveforms]
            )
            return pad, torch.tensor(lengths, dtype=torch.long)

        collated = {}
        if audio_present:
            collated_audio, padding_mask = pad_seq(audio, is_audio=True)
            collated["audio"] = collated_audio
        else:
            collated["audio"] = None
            padding_mask = None
        if video_present:
            collated_video, padding_mask_v = pad_seq(video, is_audio=False)
            collated["video"] = collated_video
            padding_mask = padding_mask if padding_mask is not None else padding_mask_v
        if audio_present and video_present:
            audio_len = collated["audio"].shape[-1]
            video_len = collated["video"].shape[2]
            min_len = min(audio_len, video_len)
            if audio_len != min_len:
                collated["audio"] = collated["audio"][..., :min_len]
            if video_len != min_len:
                collated["video"] = collated["video"][..., :min_len, :, :]
            if padding_mask is not None:
                collated["padding_mask"] = padding_mask[..., :min_len]
        # Keep the aligned/truncated padding_mask if we created one above; otherwise
        # fall back to the original padding_mask.
        if "padding_mask" not in collated:
            collated["padding_mask"] = padding_mask
        collated["id"] = torch.tensor([b["id"] for b in batch], dtype=torch.long)
        waveforms = [b["audio_waveform"] for b in batch if b.get("audio_waveform") is not None]
        if len(waveforms) == len(batch):
            collated["audio_waveform"], collated["waveform_lengths"] = pad_waveforms(waveforms)
        else:
            collated["audio_waveform"] = None
            collated["waveform_lengths"] = None
        return collated
