# Copyright (c) 2025
# Multi-modal Driven Residual Vector Quantization (AV-RVQ)
# 
# This module implements a novel approach to audio-visual encoding
# using importance-aware variable bitrate residual vector quantization.

from .rvq import ResidualVectorQuantizer, AdaptiveRVQ
from .importance_map import ImportanceMapPredictor, MultiModalImportanceNet
from .av_rvq_model import AVRVQ, AVRVQEncoder, AVRVQDecoder
try:
    from .av_rvq_dataset import AVRVQDataset
except ImportError:
    AVRVQDataset = None
from .losses import AVRVQLoss
try:
    from .teacher import HuBERTFusionTeacher
except ImportError:
    HuBERTFusionTeacher = None

__all__ = [
    'ResidualVectorQuantizer',
    'AdaptiveRVQ', 
    'ImportanceMapPredictor',
    'MultiModalImportanceNet',
    'AVRVQ',
    'AVRVQEncoder',
    'AVRVQDecoder',
    'AVRVQDataset',
    'AVRVQLoss',
    'HuBERTFusionTeacher',
]
