"""Atomic project checkpoints with RNG and experiment metadata."""
from __future__ import annotations
import os, random
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer

def capture_rng_state()->dict[str,Any]:
    s={"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state()}
    if torch.cuda.is_available(): s["cuda"]=torch.cuda.get_rng_state_all()
    if hasattr(torch,"mps") and hasattr(torch.mps,"get_rng_state") and torch.backends.mps.is_available():
        s["mps"]=torch.mps.get_rng_state()
    return s

def restore_rng_state(s:dict[str,Any])->None:
    random.setstate(s["python"]); np.random.set_state(s["numpy"]); torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available(): torch.cuda.set_rng_state_all(s["cuda"])
    if "mps" in s and hasattr(torch,"mps") and hasattr(torch.mps,"set_rng_state") and torch.backends.mps.is_available():
        torch.mps.set_rng_state(s["mps"])

def save_checkpoint(path, *, model:nn.Module, optimizer:Optimizer|None=None, scheduler=None,
                    epoch:int,best_metric:float|None,config=None,metadata=None,trainer_state=None,
                    include_rng_state:bool=True)->Path:
    dst=Path(path); dst.parent.mkdir(parents=True,exist_ok=True)
    payload={"format_version":1,"epoch":int(epoch),"best_metric":best_metric,
             "model_state_dict":model.state_dict(),
             "optimizer_state_dict":optimizer.state_dict() if optimizer else None,
             "scheduler_state_dict":scheduler.state_dict() if scheduler else None,
             "config":config or {},"metadata":metadata or {},"trainer_state":trainer_state or {}}
    if include_rng_state: payload["rng_state"]=capture_rng_state()
    tmp=dst.with_suffix(dst.suffix+".tmp"); torch.save(payload,tmp); os.replace(tmp,dst); return dst

def load_checkpoint(path, *, model:nn.Module, optimizer:Optimizer|None=None, scheduler=None,
                    map_location="cpu",strict:bool=True,restore_rng:bool=False)->dict[str,Any]:
    src=Path(path)
    if not src.exists(): raise FileNotFoundError(src)
    payload=torch.load(src,map_location=map_location,weights_only=False)
    if payload.get("format_version")!=1: raise ValueError("Unsupported checkpoint format")
    model.load_state_dict(payload["model_state_dict"],strict=strict)
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if restore_rng and "rng_state" in payload: restore_rng_state(payload["rng_state"])
    return payload
