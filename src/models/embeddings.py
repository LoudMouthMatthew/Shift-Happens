"""Evaluation-only, identity-preserving extraction for frozen waveform models."""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import torch
from torch import nn

from src.masking.lead_masks import LEAD_CONFIGS, apply_lead_mask


@dataclass(frozen=True)
class EmbeddingResult:
    """CPU features aligned row-for-row with dataset-qualified record keys."""

    embeddings: torch.Tensor
    record_keys: tuple[str, ...]
    lead_count: int
    lead_names: tuple[str, ...]
    representation: str = "pooled_pre_dropout_v1"


def extract_embeddings(model: nn.Module, batches: Iterable[Mapping], *,
                       lead_count: int) -> EmbeddingResult:
    """Extract pooled features without labels, fitting, or changing model state.

    Requires every module in eval mode and a forward_features(x, time_mask)
    method. Batches follow collate_ecg: waveform, time_mask, record_key.
    Inputs move to the model's device, retaining their dtype. Official lead
    masking is applied here, so callers should supply full 12-lead waveforms.
    Duplicate keys are rejected across the entire iterable. Output order is
    loader iteration order, not sorted order. Empty inputs fail explicitly.
    """
    if type(lead_count) is not int or lead_count not in LEAD_CONFIGS:
        raise ValueError("lead_count must be one of 12, 6, 4, 3, 2")
    if any(module.training for module in model.modules()):
        raise ValueError("Call model.eval() before extracting embeddings")
    if not callable(getattr(model, "forward_features", None)):
        raise TypeError("model must expose forward_features")
    device = next(model.parameters()).device
    chunks, keys, seen = [], [], set()
    with torch.inference_mode():
        for batch in batches:
            x, mask, ids = batch['waveform'], batch['time_mask'], batch['record_key']
            if x.ndim != 3 or x.shape[1] != 12 or x.shape[0] == 0:
                raise ValueError("waveform must be nonempty [B,12,T]")
            if isinstance(ids, (str, bytes)) or len(ids) != x.shape[0]:
                raise ValueError("record_key must contain one stable key per row")
            for key in ids:
                if not isinstance(key, str) or '/' not in key or not all(key.split('/', 1)):
                    raise ValueError("record keys must be dataset-qualified: dataset/record")
                if key in seen:
                    raise ValueError(f"Duplicate record key: {key}")
                seen.add(key)
            if not torch.isfinite(x).all():
                raise ValueError("waveform must be finite")
            features = model.forward_features(
                apply_lead_mask(x.to(device), lead_count), mask.to(device))
            if features.ndim != 2 or features.shape[0] != len(ids) or not torch.isfinite(features).all():
                raise ValueError("Expected finite [B,D] embeddings")
            chunks.append(features.detach().cpu())
            keys.extend(ids)
    if not chunks:
        raise ValueError("Cannot extract an empty loader")
    # Clone outside inference mode so downstream probe training can use features.
    return EmbeddingResult(torch.cat(chunks).clone(), tuple(keys), lead_count,
                           tuple(LEAD_CONFIGS[lead_count]))
