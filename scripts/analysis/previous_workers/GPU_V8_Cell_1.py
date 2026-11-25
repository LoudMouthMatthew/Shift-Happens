# SHIFT HAPPENS — GPU V8 / CELL 1 — existing A100 only
# No training, no raw data transfer, no changes to active CPU workers.
# Edit the planning rates below if actual Colab consumption differs.
MAX_HOURS = 24.0
BALANCE_CU = 313.90
RESERVE_CU = 75.0
GPU_CU_PER_HOUR = 12.0       # conservative planning assumption, NOT measured
OTHER_CU_PER_HOUR = 2.0      # combined CPU A/B planning assumption
# Keep True while CPU B is running. No automatic takeover of its accepted jobs.
CPU_B_ACTIVE = True
ENABLE_REPLICATION_CONFIRMATION = True
ENABLE_AUGMENTED_EXTENSIONS = True

import os, sys, json, time, hashlib, subprocess, shutil, base64, traceback, io
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
import psutil
import google.auth
import google_crc32c
from google.colab import auth
from google.cloud import storage
from google.auth.transport.requests import Request
from google.api_core.exceptions import PreconditionFailed

PROJECT = 'shift-happens-514706'
BUCKET_NAME = 'shift-happens-514706-data'
COMMIT = '4d64b1cdd2910f1da7f99a583e31c8d15929b2ac'
FROZEN_COMMIT = '73a98b52d4013ce0c06640b3518286d003236348'
ROOT = Path('/content/shift_a100_recovery')
REPO = ROOT / 'repo'
WORK = ROOT / 'gpu_v8'
WORK.mkdir(exist_ok=True)
PREFIX = 'extensions/gpu_inference_v8'
START = time.monotonic()
assert 0 < MAX_HOURS <= 24 and GPU_CU_PER_HOUR > 0 and OTHER_CU_PER_HOUR >= 0
assert BALANCE_CU > RESERVE_CU >= 0
HOURS = min(MAX_HOURS, (BALANCE_CU-RESERVE_CU)/(GPU_CU_PER_HOUR+OTHER_CU_PER_HOUR))
DEADLINE = START + HOURS*3600
SESSION = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
def utc(): return datetime.now(timezone.utc).isoformat()
def log(s): print(f'[{utc()}] {s}', flush=True)
def digest(b): return hashlib.sha256(b).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''): h.update(block)
    return h.hexdigest()
def jb(x): return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def fp(x): return digest(jb(x))
class BudgetStop(Exception): pass
class Blocked(Exception): pass
def check_budget():
    if time.monotonic() >= DEADLINE-180: raise BudgetStop('Cooperative budget limit; preserve completed work')

def connect():
    c,_=google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform'])
    c.refresh(Request()); s=storage.Client(project=PROJECT,credentials=c); b=s.bucket(BUCKET_NAME)
    assert b.exists()
    assert b.blob('extensions/cpu_analysis_v11/independent_integrity_audit/summary/summary.json').download_as_bytes(checksum='auto')
    return s,b
try: client,bucket=connect()
except Exception:
    auth.authenticate_user(); client,bucket=connect()
log('GCS authentication PASS')
assert REPO.is_dir(), 'Existing A100 repository missing; do not silently restore a different tree'
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==COMMIT
assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=REPO,text=True).strip()
# Ensure no training process is still running before allocating GPU memory.
for p in psutil.process_iter(['pid','cmdline']):
    try:
        args=p.info['cmdline'] or []
        if any(a in ('scripts.train','scripts/train.py') or a.endswith('/scripts/train.py') for a in args):
            raise RuntimeError(f'Trainer still running: PID {p.pid}')
    except (psutil.NoSuchProcess,psutil.AccessDenied): pass
assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
assert torch.cuda.get_device_properties(0).total_memory>=75*1024**3
assert shutil.disk_usage(WORK).free>=30*1024**3
for key in list(sys.modules):
    if key=='src' or key.startswith('src.') or key=='scripts.train': del sys.modules[key]
sys.path.insert(0,str(REPO)); os.chdir(REPO)
from scripts.train import _build_model
from src.data.loader import ECGDataset, collate_ecg
from src.data.splits import load_rotation, label_columns, mask_columns, rotation_filename, SPLITS_DIR
from src.evaluation.results import load_predictions, align_predictions, _rotation
from src.evaluation.metrics import compute_metrics, select_f1_thresholds
from src.masking.lead_masks import LEAD_ORDER, LEAD_CONFIGS, apply_lead_mask
from src.training.checkpointing import load_checkpoint
from src.augmentation.perturbations import apply_perturbations, PERTURBATIONS
from src.training.config import load_yaml
from src.analysis.source_probe import make_provenance, REPRESENTATION
LABELS=list(label_columns()); assert LABELS==['y_NSR','y_SB','y_STach','y_TAb'] and not mask_columns()
SOURCES={'PTB-XL':21836,'Georgia':10329,'Chapman-Shaoxing':10232,'Ningbo':33256}
ROT={s:load_rotation(s,smoke=False) for s in SOURCES}
MH={s:sha(SPLITS_DIR/rotation_filename(s,False)) for s in SOURCES}
LH=sha(REPO/'manifests/labels/label_map.json')
for s,r in ROT.items():
    assert len(r)==75653 and r.record_key.is_unique
    assert np.array_equal(r.dataset==s,r.split=='test') and int((r.split=='test').sum())==SOURCES[s]
    for col in ['group_id','patient_id','physical_sha256']:
        known=r[r[col]!='']; keys=[col] if col=='physical_sha256' else ['dataset',col]
        assert not (known.groupby(keys).split.nunique()>1).any()
    log(f'Frozen rotation {s} PASS')
audit=json.loads((ROOT/'a100_v7_data_audit.json').read_text())
assert audit['expected']==audit['present']==75653
assert all(not audit[k] for k in ['empty_headers','empty_signals','missing_headers','missing_signals','malformed'])
DATA_ROOT=Path(audit['root']).resolve(); assert DATA_ROOT.is_dir()
# Validate the actual frozen loader, not guessed .mat paths.
for s in SOURCES:
    r=ROT[s]; rows=r[r.split=='test'].iloc[[0,SOURCES[s]//2,SOURCES[s]-1]]
    ds=ECGDataset(rows.to_dict('records'),data_root=DATA_ROOT,label_columns=LABELS,label_mask_columns=[],verify_waveform_hash=True)
    for i in range(len(ds)):
        a=ds[i]; assert a['record_key']==rows.iloc[i].record_key and a['waveform'].shape==(12,5000) and a['time_mask'].dtype==torch.bool
    log(f'Physical waveform loader {s}: 3/3 PASS')
AUG_PATH=REPO/'configs/augmentation_mild.yaml'
assert sha(AUG_PATH)=='08c03781a0774d58d69ea7198ffc46378ef57dd16b26af52144501f83dc6943c'
AUG=load_yaml(AUG_PATH)['perturbations']
NAMED={'I_V2':('I','V2'),'II_V2':('II','V2'),'I_II_V3':('I','II','V3'),'I_II_V2_V5':('I','II','V2','V5')}
CPU_B_PROTOCOL='e50233023d7b524fa3845b736f5db6b7b809e8a10b444b75e3c87ba2a84c4a20'
SOURCE_HASHES={p:sha(REPO/p) for p in ['scripts/train.py','src/data/loader.py','src/data/preprocessing.py','configs/data.json','src/models/residual_cnn.py','src/models/waveform_transformer.py','src/masking/lead_masks.py','src/augmentation/perturbations.py','src/evaluation/results.py','src/evaluation/metrics.py','src/analysis/source_probe.py','src/training/checkpointing.py']}
# Pinned export evidence: generated from the 07:28 UTC consolidated ZIP.
# Inserted below: exact evaluation JSON hashes for every evaluated run.
PINNED_EVALUATIONS = {'extensions/augmentation_mild_v1/rescnn_standard_chapman_shaoxing/evaluation/evaluation.json': 'bd3b89d0f839409dbf6fde5958a6fce4c7e0e99af39788857ffae73a393c6c1d', 'extensions/augmentation_mild_v1/rescnn_standard_chapmanshaoxing/evaluation/evaluation.json': 'd75a1bedf93a44f2f58b92aeb7da45eaf954e30ae8af3c6d1bafd345c1fa62b1', 'extensions/augmentation_mild_v1/rescnn_standard_georgia/evaluation/evaluation.json': '87fa369eae84ff6a8d4732d2b2fc59ed673714b2382f3f1f41837404a7d6e115', 'extensions/augmentation_mild_v1/rescnn_standard_ningbo/evaluation/evaluation.json': '0baef68231329a078fec00608c79801f146fac234d1c3677cdd24f781e624454', 'extensions/augmentation_mild_v1/rescnn_standard_ptbxl/evaluation/evaluation.json': 'bba0cc4474f991f544f970cd59cec523613eefc9330323940382648c3b3412d3', 'extensions/augmentation_mild_v1/rescnn_structured_chapman_shaoxing/evaluation/evaluation.json': '3f13ada6dec9a6712b378db603a56a7375eef223981cd91fddc517a970993f23', 'extensions/augmentation_mild_v1/rescnn_structured_chapmanshaoxing/evaluation/evaluation.json': '80651667d24056c41110ddd4a1f36bc32a4b909a98af5c20830265f88cd2fb63', 'extensions/augmentation_mild_v1/rescnn_structured_georgia/evaluation/evaluation.json': '4b17f14bcd68cacd9d959d52aa887fa53229cbfb7c2dfae69704b5d4ca439bd8', 'extensions/augmentation_mild_v1/rescnn_structured_ningbo/evaluation/evaluation.json': '4b48c2246e85df7ed2a3371df8e0a9818231ad5b4d877916a63b44d84565cc44', 'extensions/augmentation_mild_v1/rescnn_structured_ptbxl/evaluation/evaluation.json': 'd819f953754eadf2bf19f161129b0640057dfdc088e5f77b6dd0a95e0bb6fb86', 'extensions/augmentation_mild_v1/transformer_standard_georgia/evaluation/evaluation.json': '6066503d1d8df7ef9b9c601706e42d0ed4aa333070d763b193cc16f7ec1a6e73', 'extensions/augmentation_mild_v1/transformer_standard_ningbo/evaluation/evaluation.json': '70b1d8bd5ee8342b1d67a08dc25e7617ac3ca5853c4cca4d8cd7529464d8d487', 'extensions/augmentation_mild_v1/transformer_standard_ptbxl/evaluation/evaluation.json': '56493b9b83aff053c5edb68d49616cc748940814b68b6ec4cefc10a32d41a117', 'extensions/augmentation_mild_v1/transformer_structured_georgia/evaluation/evaluation.json': '04e01fe28349d47f550f7a1504405632a73572605a7687c45006a5d23e5f11fb', 'extensions/augmentation_mild_v1/transformer_structured_ningbo/evaluation/evaluation.json': 'c4a6674dec75fb1d7cce4e8e5f61041a0d8e3d6f4fb2fc4dbfa6d74b305a9618', 'extensions/augmentation_mild_v1/transformer_structured_ptbxl/evaluation/evaluation.json': 'ced5ee0fad506805df60b27c18e5168e27cccb0084674efc55b87e6e600b7576', 'extensions/augmentation_mild_v1/waveform_transformer_standard_chapman_shaoxing/evaluation/evaluation.json': '49a245b0633a539bb10403554fab72ee0d2a931df5939c844a7f1715bc5ee72e', 'extensions/augmentation_mild_v1/waveform_transformer_structured_chapman_shaoxing/evaluation/evaluation.json': 'ed533b695eea04c2690dc9eef127d4f2a73633b10a12921c154c45710545e3ef', 'production/rescnn_standard_chapman_shaoxing/evaluation/evaluation.json': 'd92f82b69e31af6949ac88f5451bab323031c7e34936ca34a33c240691d3827d', 'production/rescnn_standard_georgia/evaluation/evaluation.json': 'b287a04e9775f696c67dc9738b81ae6a4e80f5f64f58156a34289b247e7285d7', 'production/rescnn_standard_ningbo/evaluation/evaluation.json': '7850721234a235605ec71dc4df3b42ab6c5457a240b09289b6db9361cbea8144', 'production/rescnn_standard_ptbxl/evaluation/evaluation.json': 'ce2414d863bbeb0303aedb138c0ab314f77f223f3b22e696a8b672893c4939da', 'production/rescnn_structured_chapman_shaoxing/evaluation/evaluation.json': '98de67559ec05e515043b0708a21130fe7acba45bd458f0619af100419f9b09e', 'production/rescnn_structured_georgia/evaluation/evaluation.json': 'fb5cb36488c3283ddc4636d4fdc6dad07ffbf30b4ce96e46d978c096ad570157', 'production/rescnn_structured_ningbo/evaluation/evaluation.json': '33683f7b228afcb23a85b7e7e3098b8ccc32a9c94ca8d48b6904a98ce48743e2', 'production/rescnn_structured_ptbxl/evaluation/evaluation.json': '63bca6f7681f3cc91eb973d946d51f8d8dd3078a6eec191ec6b252f7a803762e', 'production/transformer_standard_chapman_shaoxing/evaluation/evaluation.json': '56172068677e30cdd3f6d34b350eb9e83e8e72b70a5642376ea0302be52e1dbe', 'production/transformer_standard_georgia/evaluation/evaluation.json': 'fecc9ab3feb0c9415e5b8c664d03b7664931d956c59afc7bcb4bded412b8308f', 'production/transformer_standard_ningbo/evaluation/evaluation.json': '9c2de584133269f26c26d421dbe8c68d43ea0970e513282f662c6846847c4339', 'production/transformer_standard_ptbxl/evaluation/evaluation.json': '69ac6f659db4682768950a1902773fd1ded84698cf2128eea4ab0474d1d9a856', 'production/transformer_structured_chapman_shaoxing/evaluation/evaluation.json': '3f7ea76175023e0ca4075ce247b52f49b0904bcd847528f670b26d2fdf40de5c', 'production/transformer_structured_georgia/evaluation/evaluation.json': 'e08c91905dd9b632b5f5a82117091e370747e67184fc8235c8b77588bf7cd828', 'production/transformer_structured_ningbo/evaluation/evaluation.json': '18e9789d4a9e884fdffd4158c73b0b12263c3dece6cc0c5df41000c87f43d1b5', 'production/transformer_structured_ptbxl/evaluation/evaluation.json': 'e8a71c32a2e734ed0d55535b73a9e3fcda8ee9417a43e8a8d1f0930651048e34', 'replication/seed43/rescnn_standard_chapman_shaoxing/evaluation/evaluation.json': '25be9760c9292b6435ecc14387f2ff64bf2e34e47118b0443e1a3bcf1329469d', 'replication/seed43/rescnn_standard_georgia/evaluation/evaluation.json': 'efaa4eaea2f64271aa4494e05af6a22299c1c9d7338ceaa7be4189535c637f76', 'replication/seed43/rescnn_standard_ningbo/evaluation/evaluation.json': '0c1611ac9ea3d6ea2e4d784ae650b7afbee4f3f127cb02fce748486657cb6fd6', 'replication/seed43/rescnn_standard_ptbxl/evaluation/evaluation.json': '51ecbd092af0566ba1310ce908dbe1df28dac67a22c93a7efe7e84a14da2c88f', 'replication/seed43/rescnn_structured_chapman_shaoxing/evaluation/evaluation.json': '6a9d571ad56c3112fe3eee68f88468423ebd46e06b8331099f30e6d1a8a70d87', 'replication/seed43/rescnn_structured_georgia/evaluation/evaluation.json': '00a1d90cd72db04f07e4488b6b6e8026c0d326a4ecdb4f24e984ffed0f2b5f91', 'replication/seed43/rescnn_structured_ningbo/evaluation/evaluation.json': '4d37f084bc29fddffe51712c46a0893990026d107b60af25c4e8bb1d75659419', 'replication/seed43/rescnn_structured_ptbxl/evaluation/evaluation.json': '9b08e84bd91233cddb4b3247e3aca4d30a9cb0d93a1f1c6c3bb3e261415829fd', 'replication/seed43/transformer_standard_chapman_shaoxing/evaluation/evaluation.json': '47d68f92ba2d8b2a76d934350a16054152fb47100ae219da23e44f77ea4ad15c', 'replication/seed43/transformer_standard_georgia/evaluation/evaluation.json': '5c3c6f618952abda145be0d757c4a8b66b5053d518d4a8f5f97db3925e392a72', 'replication/seed43/transformer_standard_ningbo/evaluation/evaluation.json': '9224a6c4bfe5755c1ff9fabb9e62eb6b0330cc3a88526ec0031f8d95ac437b86', 'replication/seed43/transformer_standard_ptbxl/evaluation/evaluation.json': 'df0173f60aa3f501b9b917e70eba7168525d66605fd8c307d9b0129751d78447', 'replication/seed43/transformer_structured_chapman_shaoxing/evaluation/evaluation.json': '6f0d88275e46ad6a301b09da97a20dcbecc803fdb907ec351022afeffcef4a39', 'replication/seed43/transformer_structured_georgia/evaluation/evaluation.json': '345b6f6a161d9c357f62a1e5ad6c30df900704209545a03d597869ea3627e457', 'replication/seed43/transformer_structured_ningbo/evaluation/evaluation.json': '65ced2c06f7c7215d5421622b36afe98360b01c2fa89a69f51ca5f461cf94899', 'replication/seed43/transformer_structured_ptbxl/evaluation/evaluation.json': 'f82025359f4d891e2246299c2bbb1da1cb467368e7a84b57d84b78825b7ff4e1', 'replication/seed44/rescnn_standard_ningbo/evaluation/evaluation.json': '4fa13846aff8c2c008f6a3666c932b0cf835f7a40ba8cfec762865dcd3a8eb98', 'replication/seed44/rescnn_standard_ptbxl/evaluation/evaluation.json': 'd029d7e446734e0d89969d1da988cc5df0c579ca80126dd71f63a003f3d4320c', 'replication/seed44/rescnn_structured_ningbo/evaluation/evaluation.json': '76926f298a761fd5a118a8ad5c7e04c12bc76121949c44a296b20b2519b6a7c7', 'replication/seed44/rescnn_structured_ptbxl/evaluation/evaluation.json': '08817b84900fdb1a3b188dd71f00ddc1e71d089cdb831f85d4753b67dec9c32c', 'replication/seed44/transformer_standard_ningbo/evaluation/evaluation.json': '63eab2431f20c399a98b1e678442fe22a1e7534d071d5a34a907d91c6bb22a00', 'replication/seed44/transformer_standard_ptbxl/evaluation/evaluation.json': 'e466c4571de50f069de4727bf26795d9cdf329e66a3d1459f95eb6edaa04a217', 'replication/seed44/transformer_structured_ningbo/evaluation/evaluation.json': '6c20f3ac9c096783afda007400fff3847d1b0d47df4f4bccbfb150e86065a131', 'replication/seed44/transformer_structured_ptbxl/evaluation/evaluation.json': 'a4b242840011f6826244ca0c88ec21bf9060e9b24f6514da84ac80c0db917426'}
PROTOCOL={'version':'gpu_v8_rq_primary_1','source_commit':COMMIT,'source_hashes':SOURCE_HASHES,'manifest_hashes':MH,'label_map_sha256':LH,'named_masks':NAMED,'perturbations':AUG,'perturbation_seed':2026,'seed_namespace':CPU_B_PROTOCOL,'thresholds_named':'matching development val only','thresholds_corruption':'unchanged saved clean per-lead validation cutoffs','clean_corrupt_backend':'same GPU, precision, batch size, checkpoint, records','source_embeddings':'development train and val only, pooled pre-dropout','precision_modes':['fp32','historical_cuda'],'acceptance_atol':2e-4,'acceptance_rtol':2e-4,'no_training':True,'no_test_tuning':True,'torch':str(torch.__version__),'gpu':torch.cuda.get_device_name(0)}
PROTOCOL_SHA=fp(PROTOCOL)
# Budget is planning only: Colab does not expose a dependable account CU API.
log(f'GPU V8 preflight PASS | protocol {PROTOCOL_SHA}')
log(f'Configured ceiling {MAX_HOURS:.1f} h; estimated affordable window {HOURS:.2f} h | reserve {RESERVE_CU:.2f} CU')
log(f'Planning rates GPU={GPU_CU_PER_HOUR:.2f}, other={OTHER_CU_PER_HOUR:.2f} CU/h (not measured)')
log('No training, no waveform download/extraction, no original GCS changes.')
