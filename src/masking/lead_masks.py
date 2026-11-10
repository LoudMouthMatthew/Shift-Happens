"""Canonical official lead masks. Input shape is always [..., 12, T]."""
from __future__ import annotations
from collections.abc import Sequence
from typing import Final
import torch
from torch import Tensor

LEAD_ORDER: Final = ("I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6")
LEAD_CONFIGS: Final = {
    12: LEAD_ORDER,
    6: ("I","II","III","aVR","aVL","aVF"),
    4: ("I","II","III","V2"),
    3: ("I","II","V2"),
    2: ("I","II"),
}
DEFAULT_LEAD_CONFIGURATIONS: Final = (12,6,4,3,2)
_INDEX = {name:i for i,name in enumerate(LEAD_ORDER)}

def validate_lead_configuration(count:int)->None:
    if count not in LEAD_CONFIGS:
        raise ValueError(f"Unsupported lead configuration {count!r}; expected {tuple(LEAD_CONFIGS)}")

def lead_mask(count:int, *, device=None, dtype=torch.float32)->Tensor:
    validate_lead_configuration(count)
    mask=torch.zeros(12,device=device,dtype=dtype)
    mask[[_INDEX[x] for x in LEAD_CONFIGS[count]]]=1
    return mask

def apply_lead_mask(waveform:Tensor, configuration:int|Sequence[int]|Tensor)->Tensor:
    if waveform.ndim not in (2,3) or waveform.shape[-2] != 12:
        raise ValueError(f"waveform must be [12,T] or [B,12,T], got {tuple(waveform.shape)}")
    if isinstance(configuration,int):
        m=lead_mask(configuration,device=waveform.device,dtype=waveform.dtype)
        shape=[1]*waveform.ndim; shape[-2]=12
        return waveform*m.view(*shape)
    if waveform.ndim != 3:
        raise ValueError("Per-example configurations require [B,12,T]")
    configs=configuration.detach().cpu().tolist() if isinstance(configuration,Tensor) else list(configuration)
    if len(configs) != waveform.shape[0]:
        raise ValueError("Number of configurations must equal batch size")
    masks=torch.stack([lead_mask(int(x),device=waveform.device,dtype=waveform.dtype) for x in configs])
    return waveform*masks.unsqueeze(-1)

def sample_lead_configurations(batch_size:int, *, configurations:Sequence[int]=DEFAULT_LEAD_CONFIGURATIONS,
                               probabilities:Sequence[float]|None=None, generator:torch.Generator|None=None)->Tensor:
    if batch_size <= 0 or not configurations:
        raise ValueError("batch_size and configurations must be nonempty/positive")
    configs=tuple(int(x) for x in configurations)
    for x in configs: validate_lead_configuration(x)
    if len(set(configs)) != len(configs):
        raise ValueError("Lead configurations must be unique")
    if probabilities is None:
        probs=torch.full((len(configs),),1/len(configs),dtype=torch.float64)
    else:
        if len(probabilities) != len(configs): raise ValueError("probability length mismatch")
        probs=torch.tensor(probabilities,dtype=torch.float64)
        if not torch.isfinite(probs).all() or (probs<0).any() or float(probs.sum())<=0:
            raise ValueError("Invalid probabilities")
        probs=probs/probs.sum()
    idx=torch.multinomial(probs,batch_size,replacement=True,generator=generator)
    return torch.tensor(configs,dtype=torch.int64)[idx]
