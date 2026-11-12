#!/usr/bin/env python3
"""Production entry-point gate.

The shared training/evaluation subsystem is integrated, but full experiment
execution remains intentionally disabled until methodology and production
hyperparameters are frozen.
"""
import argparse,pprint
from pathlib import Path
from src.training.config import load_merged_config
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(); p.add_argument("--default-config",default="configs/default.yaml")
    p.add_argument("--architecture-config",required=True)
    p.add_argument("--strategy",choices=["standard","structured_lead_dropout"],required=True)
    p.add_argument("--holdout",choices=["PTB-XL","Georgia","Chapman-Shaoxing","Ningbo"],required=True)
    p.add_argument("--show-config",action="store_true"); p.add_argument("--validate-only",action="store_true")
    a=p.parse_args()
    default=Path(a.default_config); arch=Path(a.architecture_config)
    if not default.is_absolute(): default=ROOT/default
    if not arch.is_absolute(): arch=ROOT/arch
    cfg=load_merged_config(default,arch); cfg["training_strategy"]=a.strategy; cfg["holdout_dataset"]=a.holdout
    if a.show_config: pprint.pp(cfg)
    if a.validate_only: print("PASS: configuration loaded and merged"); return
    raise SystemExit("Production training remains gated until methodology and pilot hyperparameters are frozen.")
if __name__=="__main__": main()
