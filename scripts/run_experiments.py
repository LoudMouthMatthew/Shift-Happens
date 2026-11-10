#!/usr/bin/env python3
"""Generate the canonical 16 deep-training commands; does not execute them."""
import itertools,shlex,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ARCHITECTURES={"rescnn":"configs/rescnn.yaml","waveform_transformer":"configs/transformer.yaml"}
STRATEGIES=("standard","structured_lead_dropout")
HOLDOUTS=("PTB-XL","Georgia","Chapman-Shaoxing","Ningbo")
def commands():
    return [[sys.executable,str(ROOT/"scripts/train.py"),"--default-config",str(ROOT/"configs/default.yaml"),
             "--architecture-config",str(ROOT/cfg),"--strategy",strategy,"--holdout",holdout]
            for (_,cfg),strategy,holdout in itertools.product(ARCHITECTURES.items(),STRATEGIES,HOLDOUTS)]
def main():
    rows=commands(); assert len(rows)==16
    for i,row in enumerate(rows,1): print(f"{i:02d}: {shlex.join(row)}")
    print("\nGenerated 16 canonical deep-training configurations.")
if __name__=="__main__": main()
