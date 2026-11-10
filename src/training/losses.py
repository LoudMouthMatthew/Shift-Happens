"""Masked multi-label BCE-with-logits loss."""
from __future__ import annotations
from collections.abc import Sequence
import torch
from torch import Tensor, nn
import torch.nn.functional as F

class MaskedBCEWithLogitsLoss(nn.Module):
    def __init__(self,pos_weight:Tensor|None=None):
        super().__init__(); self.register_buffer("pos_weight",pos_weight)
    def forward(self,logits:Tensor,targets:Tensor,label_mask:Tensor|None=None)->Tensor:
        if logits.shape != targets.shape: raise ValueError("logits/targets shape mismatch")
        if label_mask is None: label_mask=torch.ones_like(targets)
        if label_mask.shape != targets.shape: raise ValueError("label_mask shape mismatch")
        if not torch.isfinite(label_mask).all() or not torch.all((label_mask==0)|(label_mask==1)):
            raise ValueError("label_mask must be finite binary")
        known=label_mask.bool()
        if not known.any(): raise ValueError("label_mask contains no known targets")
        safe=torch.where(known,targets,torch.zeros_like(targets))
        if not torch.isfinite(safe[known]).all() or not torch.all((safe[known]==0)|(safe[known]==1)):
            raise ValueError("Known targets must be finite binary")
        per=F.binary_cross_entropy_with_logits(logits,safe,pos_weight=self.pos_weight,reduction="none")
        return per[known].mean()

def build_multilabel_loss(*,pos_weight:Tensor|Sequence[float]|None=None,device=None)->MaskedBCEWithLogitsLoss:
    if pos_weight is None: weight=None
    elif isinstance(pos_weight,Tensor): weight=pos_weight.detach().clone().float()
    else: weight=torch.tensor(pos_weight,dtype=torch.float32)
    if weight is not None:
        if weight.ndim!=1 or not torch.isfinite(weight).all() or (weight<=0).any():
            raise ValueError("pos_weight must be finite positive [K]")
        if device is not None: weight=weight.to(device)
    loss=MaskedBCEWithLogitsLoss(weight)
    return loss.to(device) if device is not None else loss
