"""Reproducibility helpers."""
import os, random
import numpy as np
import torch

def seed_everything(seed:int, *, deterministic:bool=False)->None:
    if seed < 0: raise ValueError("seed must be non-negative")
    # This affects child/future Python processes; it cannot retroactively alter
    # hash randomization in the already-running interpreter.
    os.environ["PYTHONHASHSEED"]=str(seed)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True,warn_only=True)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True

def seed_worker(worker_id:int)->None:
    del worker_id
    seed=torch.initial_seed()%(2**32)
    np.random.seed(seed); random.seed(seed)
