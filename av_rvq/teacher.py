"""
HuBERT-based fused teacher for AV-RVQ.
Produces audio representations from raw waveform, aligned to the AV-RVQ frame rate.
"""
import torch
import torch.nn.functional as F
from typing import List, Tuple

import torchaudio
from transformers import HubertModel, Wav2Vec2FeatureExtractor


class HuBERTFusionTeacher(torch.nn.Module):
    def __init__(
        self,
        device: torch.device,
        orig_sample_rate: int,
        target_sample_rate: int = 16000,
    ) -> None:
        super().__init__()
        self.device = device
        self.target_sample_rate = target_sample_rate
        self.resampler = torchaudio.transforms.Resample(orig_sample_rate, target_sample_rate)
        self.extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            "facebook/hubert-base-ls960"
        )
        self.model = HubertModel.from_pretrained("facebook/hubert-base-ls960").to(device)
        self.model.eval()

    def forward(self, waveforms: torch.Tensor, lengths: torch.Tensor) -> List[Tuple[int, torch.Tensor]]:
        """Returns HuBERT features per sample index."""
        feats = []
        for i, length in enumerate(lengths.tolist()):
            wav = waveforms[i, :length]
            if wav.numel() == 0:
                continue
            wav = wav - wav.mean()
            resampled = self.resampler(wav.unsqueeze(0)).squeeze(0)
            arr = resampled.cpu().numpy().tolist()
            inputs = self.extractor(arr, sampling_rate=self.target_sample_rate, return_tensors="pt")
            with torch.no_grad():
                out = self.model(inputs.input_values.to(self.device))
            feat = out.last_hidden_state.squeeze(0).cpu()
            feats.append((i, feat))
        return feats

    @staticmethod
    def align_to_audio(teacher_feats: torch.Tensor, target_len: int) -> torch.Tensor:
        if teacher_feats.numel() == 0 or target_len == 0:
            return teacher_feats.new_zeros(target_len, teacher_feats.size(-1))
        src = teacher_feats.transpose(0, 1).unsqueeze(0)
        aligned = F.interpolate(src, size=target_len, mode="linear", align_corners=False)
        return aligned.squeeze(0).transpose(0, 1)
