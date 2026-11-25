CPU_C_CODE_SHA = 'ff99b8c41c3071f7a5718e36a47691766dabc49227a45b1d435d4e318e78e7a5'
# CPU C V14 — Cell 1: fresh-runtime authentication and exact source
import os, sys, time, json, hashlib, subprocess, tempfile, getpass
from pathlib import Path
from datetime import datetime, timezone
from google.colab import auth, userdata
from google.cloud import storage
import google.auth
from google.auth.transport.requests import Request
PROJECT='shift-happens-514706'
BUCKET='shift-happens-514706-data'
COMMIT='4d64b1cdd2910f1da7f99a583e31c8d15929b2ac'
ROOT=Path('/content/shift_cpu_c_v14'); ROOT.mkdir(exist_ok=True)
REPO=ROOT/'repo'; PREFIX='extensions/cpu_diagnostics_v14'
MAX_HOURS=12; N_BOOTSTRAP=2000; SEED=2026
START=time.monotonic(); DEADLINE=START+MAX_HOURS*3600
CORES=len(os.sched_getaffinity(0))
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]=str(CORES)
def utc(): return datetime.now(timezone.utc).isoformat()
def log(s): print(f'[{utc()}] {s}',flush=True)
def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
auth.authenticate_user()
credentials,_=google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform'])
credentials.refresh(Request()); client=storage.Client(project=PROJECT,credentials=credentials); bucket=client.bucket(BUCKET)
assert bucket.exists()
assert bucket.blob('extensions/cpu_analysis_v11/independent_integrity_audit/summary/summary.json').download_as_bytes(checksum='auto')
log('GCS authentication and object read: PASS')
def clean(p):
    if not p.is_dir(): return False
    try:
        return subprocess.check_output(['git','rev-parse','HEAD'],cwd=p,text=True,stderr=subprocess.DEVNULL).strip()==COMMIT and not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=p,text=True).strip()
    except subprocess.CalledProcessError: return False
if not clean(REPO):
    if REPO.exists(): REPO=ROOT/('repo_'+str(time.time_ns()))
    token=None
    for name in ('GITHUB_TOKEN','GH_TOKEN','GITHUB_PAT','GitHub_TOKEN'):
        try:
            token=userdata.get(name)
            if token: break
        except Exception: pass
    token=(token or os.environ.get('GITHUB_TOKEN') or os.environ.get('GH_TOKEN') or getpass.getpass('GitHub token with read access: ')).strip()
    assert token
    REPO.mkdir()
    with tempfile.TemporaryDirectory() as d:
        ask=Path(d)/'askpass'; ask.write_text('#!/bin/sh\ncase "$1" in *Username*) echo x-access-token;; *Password*) printf "%s\\n" "$SHIFT_GIT_TOKEN";; *) exit 1;; esac\n'); ask.chmod(0o700)
        env=dict(os.environ,GIT_ASKPASS=str(ask),GIT_TERMINAL_PROMPT='0',SHIFT_GIT_TOKEN=token)
        try:
            for args in (['init','-q'],['remote','add','origin','https://github.com/LoudMouthMatthew/Shift-Happens.git'],['fetch','--depth=1','origin',COMMIT],['checkout','--detach',COMMIT]):
                p=subprocess.run(['git','-c','credential.helper=',*args],cwd=REPO,env=env,capture_output=True,text=True,timeout=600)
                if p.returncode: raise RuntimeError(p.stderr.replace(token,'[REDACTED]'))
        finally:
            env.pop('SHIFT_GIT_TOKEN',None); token=None
assert clean(REPO)
for name in list(sys.modules):
    if name=='src' or name.startswith('src.'): del sys.modules[name]
sys.path.insert(0,str(REPO)); os.chdir(REPO)
import numpy as np, pandas as pd, sklearn, scipy, psutil
from threadpoolctl import threadpool_limits
threadpool_limits(limits=CORES)
from src.data.splits import load_rotation, label_columns, rotation_filename, SPLITS_DIR
from src.evaluation.results import load_predictions, align_predictions, _rotation
from src.evaluation.bootstrap import bootstrap_arrays, _scopes
from src.baselines.xgboost_baseline import cache_metadata, read_features
from src.baselines.features import feature_names
LABELS=list(label_columns()); assert LABELS==['y_NSR','y_SB','y_STach','y_TAb']
SOURCES={'PTB-XL':21836,'Georgia':10329,'Chapman-Shaoxing':10232,'Ningbo':33256}
MANIFESTS={}; ROT={}
for s,n in SOURCES.items():
    r=_rotation({'held_out_dataset':s,'smoke':False}); assert len(r)==75653 and (r.split=='test').sum()==n
    ROT[s]=r; MANIFESTS[s]=sha(SPLITS_DIR/rotation_filename(s,False)); log(f'{s} frozen manifest PASS')
ENV={'commit':COMMIT,'manifests':MANIFESTS,'label_map':sha(REPO/'manifests/labels/label_map.json'),'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__,'cores':CORES,'ram_gib':psutil.virtual_memory().available/2**30,'bootstrap':N_BOOTSTRAP,'seed':SEED}
log(f'CPU C CELL 1 PASS: {CORES} cores, {ENV["ram_gib"]:.1f} GiB RAM; no raw waveforms or training')
