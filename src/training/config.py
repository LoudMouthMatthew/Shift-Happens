"""YAML config loading and recursive merge."""
from copy import deepcopy
from pathlib import Path
from typing import Any
import yaml

def deep_merge(base:dict[str,Any],override:dict[str,Any])->dict[str,Any]:
    out=deepcopy(base)
    for k,v in override.items():
        out[k]=deep_merge(out[k],v) if isinstance(v,dict) and isinstance(out.get(k),dict) else deepcopy(v)
    return out

def load_yaml(path)->dict[str,Any]:
    p=Path(path)
    if not p.exists(): raise FileNotFoundError(p)
    data=yaml.safe_load(p.read_text()) or {}
    if not isinstance(data,dict): raise ValueError(f"Expected YAML mapping in {p}")
    return data

def load_merged_config(default_path,architecture_path=None)->dict[str,Any]:
    config=load_yaml(default_path)
    return deep_merge(config,load_yaml(architecture_path)) if architecture_path is not None else config
