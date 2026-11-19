#!/usr/bin/env python3
"""Repeatable CI/local verification for the integrated training subsystem."""
import compileall,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def run(cmd): print("+"," ".join(cmd)); subprocess.run(cmd,cwd=ROOT,check=True)
def main():
    if (not compileall.compile_dir(ROOT/"src",quiet=1)
            or not compileall.compile_dir(ROOT/"scripts",quiet=1)
            or not compileall.compile_dir(ROOT/"tests",quiet=1)):
        raise SystemExit("Compilation failed")
    run([sys.executable,"-m","pytest","-q",
         "tests/test_lead_masks.py","tests/test_losses.py","tests/test_seed.py","tests/test_checkpointing.py",
         "tests/test_config.py","tests/test_training_step.py","tests/test_training_rescnn_integration.py",
         "tests/test_experiment_matrix.py","tests/test_resume_equivalence.py",
         "tests/test_legacy_checkpoint_compatibility.py","tests/test_perturbations.py",
         "tests/test_augmentation_training.py"])
    run([sys.executable,"-m","scripts.smoke_test","--device","cpu"])
    out=subprocess.run([sys.executable,"-m","scripts.run_experiments"],cwd=ROOT,check=True,capture_output=True,text=True).stdout
    if "Generated 16 canonical deep-training configurations." not in out: raise SystemExit("Matrix verification failed")
    print("PASS: integrated Person E verification")
if __name__=="__main__": main()
