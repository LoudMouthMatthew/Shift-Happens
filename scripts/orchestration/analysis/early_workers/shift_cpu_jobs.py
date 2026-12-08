# CELL 3 — Install the validated operator script. It does NOT edit the GitHub project.
"""Shift-Happens CPU analysis jobs; Colab operator script, not repo modifications."""
from __future__ import annotations
import argparse
import base64
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback

from google.cloud import storage

REPO = Path('/content/Shift-Happens')
WORK = Path('/content/shift_cpu')
BUCKET = 'shift-happens-514706-data'
COMMIT = '4d64b1cdd2910f1da7f99a583e31c8d15929b2ac'
GROOT = 'extensions/cpu_analysis_v1'
GCTRL = f'{GROOT}/control'
XROOT = f'{GROOT}/xgboost'
BROOT = f'{GROOT}/bootstrap'
DATASET_ORDER = ('PTB-XL', 'Georgia', 'Chapman-Shaoxing', 'Ningbo')
LEADS = (12, 6, 4, 3, 2)
STRATEGIES = ('standard', 'structured_lead_dropout')
ARCHS = ('rescnn', 'waveform_transformer')
ENV_PACKAGES = ('numpy','scipy','pandas','scikit-learn','wfdb','torch','xgboost','matplotlib','pillow')

# Limit BLAS/OpenMP oversubscription on the 2-vCPU Colab instance.
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

sys.path.insert(0, str(REPO))
os.chdir(REPO)
CLIENT = storage.Client()
B = CLIENT.bucket(BUCKET)
LOG = WORK / 'logs'
LOG.mkdir(parents=True,exist_ok=True)


def stamp():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def say(message):
    print(f'[{stamp()}] {message}', flush=True)


def digest(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(8*1024*1024),b''):
            h.update(part)
    return h.hexdigest()


def slug(name):
    return name.lower().replace('-','').replace(' ','_')


def gblob(name):
    return B.blob(name)


def gexists(name):
    return gblob(name).exists()


def put_file(path, name, *, expected=None, overwrite=False):
    path = Path(path)
    check = digest(path)
    if expected is not None and check != expected:
        raise ValueError(f'Local committed hash mismatch: {path}')
    b = gblob(name)
    if not overwrite and b.exists():
        b.reload()
        if not b.metadata or b.metadata.get('sha256') != check:
            raise ValueError(f'GCS object already exists with different or unverifiable hash: gs://{BUCKET}/{name}')
        return check
    b.metadata = {'sha256':check}
    # Immutable data creates must fail on races. Mutable progress/control can be replaced.
    b.upload_from_filename(str(path), if_generation_match=None if overwrite else 0, timeout=900)
    b.reload()
    if not b.metadata or b.metadata.get('sha256') != check or b.size != path.stat().st_size:
        raise RuntimeError(f'GCS upload did not verify: {name}')
    return check


def put_json(value, name, *, immutable=False):
    path = WORK / 'temp' / (str(os.getpid())+'_'+hashlib.sha256(name.encode()).hexdigest() + '.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    try:
        put_file(path,name,overwrite=not immutable)
    finally:
        path.unlink(missing_ok=True)


def get_file(name, dst, expected_sha=None):
    dst = Path(dst)
    dst.parent.mkdir(parents=True,exist_ok=True)
    temp = dst.with_name(dst.name+'.downloading')
    temp.unlink(missing_ok=True)
    b = gblob(name)
    b.reload()
    b.download_to_filename(str(temp),timeout=900)
    sha = digest(temp)
    if expected_sha and sha != expected_sha:
        temp.unlink(missing_ok=True)
        raise ValueError(f'Download hash mismatch for gs://{BUCKET}/{name}')
    if b.metadata and b.metadata.get('sha256') and sha != b.metadata['sha256']:
        temp.unlink(missing_ok=True)
        raise ValueError(f'Download object metadata hash mismatch: {name}')
    os.replace(temp,dst)
    return dst


def environment_identity():
    return {'commit':COMMIT,'operator_code_sha256':digest(Path(__file__)),'python_major_minor':list(sys.version_info[:2]),
            'versions':{p:importlib.metadata.version(p) for p in ENV_PACKAGES}}


def verify_environment():
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()!=COMMIT:
        raise RuntimeError('Wrong Git source commit, refusing to run')
    current=environment_identity()
    remote=f'{GCTRL}/environment.json'
    if gexists(remote):
        # environment.json from earlier CPU work must match, to preserve resume provenance.
        old=json.loads(gblob(remote).download_as_text())
        if old!=current:
            raise RuntimeError('Environment differs from original CPU run. Restore exact package versions from '
                               f'gs://{BUCKET}/{remote}. Refusing incompatible resume.\n'
                               f'CURRENT: {json.dumps(current)}\nEXPECTED: {json.dumps(old)}')
    else:
        try:
            put_json(current,remote,immutable=True)
        except Exception:
            # Another CPU worker may have created the same immutable environment just now.
            if not gexists(remote) or json.loads(gblob(remote).download_as_text())!=current:
                raise
    say(f'PASS: source {COMMIT[:12]}, package environment verified.')


def phase_committed_files(state, phase):
    if phase=='features':
        if state.get('workflow')!='xgboost-extraction':
            raise ValueError('Wrong extraction snapshot workflow')
        files={c['path']:c['sha256'] for c in state.get('chunks',[])}
        files.update(state.get('artifacts',{}))
    else:
        if state.get('workflow')!='xgboost-baseline':
            raise ValueError('Wrong baseline snapshot workflow')
        files={}
        for u in state.get('units',[]):
            for path,sha in u['files'].items():
                if path in files and files[path]!=sha:
                    raise ValueError('Duplicate committed object with conflicting SHA')
                files[path]=sha
    if any(Path(p).is_absolute() or '..' in Path(p).parts for p in files):
        raise ValueError('Unsafe path in snapshot state')
    return files


class PhaseSync:
    """Publishes committed immutable files BEFORE mutable progress.json."""
    def __init__(self, phase, hold, directory):
        assert phase in ('features','fit')
        self.phase=phase
        self.directory=Path(directory)
        self.remote=f'{XROOT}/{slug(hold)}/{phase}'
        self.sent={}
        self.last_progress_sha=None
        self._lock=threading.Lock()

    def restore(self):
        local=self.directory/'progress.json'
        if local.exists():
            say(f'Using existing local {self.phase} state; no overwrite: {local}')
            return True
        remote=f'{self.remote}/progress.json'
        if not gexists(remote):
            if self.directory.exists() and any(self.directory.iterdir()):
                raise RuntimeError(f'Local {self.phase} directory has files but no progress state: {self.directory}')
            return False
        state=json.loads(gblob(remote).download_as_text())
        files=phase_committed_files(state,self.phase)
        self.directory.mkdir(parents=True,exist_ok=True)
        say(f'Restoring {len(files)} committed {self.phase} artifacts from GCS...')
        for j,(relative,sha) in enumerate(sorted(files.items()),1):
            get_file(f'{self.remote}/{relative}', self.directory/relative, sha)
            if j%50==0:
                say(f'  restored {j}/{len(files)} files')
        get_file(remote,local)
        # POSIX advisory locks cannot be transferred across VMs. Restore a fresh unlocked lock file.
        lock_name='.extraction.lock' if self.phase=='features' else '.baseline.lock'
        lock=self.directory/lock_name
        lock.touch(exist_ok=True)
        if state.get('stage') not in ('complete',):
            # The underlying implementation safely regenerates INCOMPLETE on resume.
            pass
        say(f'Restored {self.phase} progress stage={state.get("stage")}')
        return True

    def sync(self):
        with self._lock:
            p=self.directory/'progress.json'
            if not p.exists():
                return
            raw=p.read_bytes()    # source uses atomic progress writes
            psha=hashlib.sha256(raw).hexdigest()
            if self.last_progress_sha==psha:
                return
            state=json.loads(raw)
            files=phase_committed_files(state,self.phase)
            updated=0
            for relative,sha in files.items():
                if self.sent.get(relative)==sha:
                    continue
                path=self.directory/relative
                if not path.is_file():
                    # A later state may appear while a publish is running; never back up it prematurely.
                    raise RuntimeError(f'Committed local file missing: {path}')
                put_file(path,f'{self.remote}/{relative}',expected=sha)
                self.sent[relative]=sha
                updated+=1
            temp=WORK/'temp'/f'{self.phase}_{id(self)}.json'
            temp.parent.mkdir(parents=True,exist_ok=True)
            temp.write_bytes(raw)
            try:
                put_file(temp,f'{self.remote}/progress.json',expected=psha,overwrite=True)
            finally:
                temp.unlink(missing_ok=True)
            self.last_progress_sha=psha
            detail = ({'committed_chunks':len(state['chunks']), 'planned_chunks':len(state['plan']),
                       'assembled_caches':len(state['artifacts'])}
                      if self.phase=='features' else
                      {'committed_units':len(state['units']), 'planned_units':len(state['plan'])})
            put_json({'status':state.get('stage'), 'phase':self.phase, 'holdout':self.remote.split('/')[-2],
                      'detail':detail,'updated_utc':stamp()}, f'{GCTRL}/xgboost_progress.json')
            say(f'{self.phase} GCS checkpoint: {len(files)} committed files; {updated} uploaded; stage={state.get("stage")}')

    def seal_complete(self):
        self.sync()
        state=json.loads((self.directory/'progress.json').read_text())
        if state.get('stage')!='complete' or (self.directory/'INCOMPLETE').exists():
            raise RuntimeError(f'{self.phase} not safely complete')
        files=phase_committed_files(state,self.phase)
        if len(files)==0:
            raise RuntimeError('Cannot seal empty snapshot')
        # One paginated GCS listing is much faster than thousands of blob.reload calls.
        remote_files = {obj.name.removeprefix(self.remote+'/'):obj
                        for obj in CLIENT.list_blobs(BUCKET, prefix=self.remote+'/')}
        for relative,sha in files.items():
            obj=remote_files.get(relative)
            if obj is None or not obj.metadata or obj.metadata.get('sha256')!=sha:
                raise ValueError(f'GCS committed file missing or wrong digest: {relative}')
        progress_sha=digest(self.directory/'progress.json')
        marker={'workflow':self.phase,'holdout':self.remote.split('/')[-2],
                'source_commit':COMMIT,'progress_sha256':progress_sha,
                'files_verified':len(files),'completed_utc':stamp()}
        name=f'{self.remote}/COMPLETE.json'
        if gexists(name):
            previous=json.loads(gblob(name).download_as_text())
            for key in ('workflow','holdout','source_commit','progress_sha256','files_verified'):
                if previous.get(key)!=marker[key]:
                    raise RuntimeError(f'Existing completion marker differs: {name}')
        else:
            put_json(marker,name,immutable=True)
        say(f'PASS: {self.phase} GCS COMPLETE: {len(files)} files')


def run_logged(cmd, *, phase=None, hold=None, sync_obj=None):
    say('COMMAND: '+' '.join(map(str,cmd)))
    childenv=os.environ.copy()
    childenv['PYTHONUNBUFFERED']='1'
    proc=subprocess.Popen(cmd,cwd=REPO,env=childenv,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,encoding='utf-8',errors='replace',bufsize=1)
    stop=threading.Event(); sync_errors=[]
    if sync_obj:
        def backup_loop():
            while not stop.wait(45):
                success=False
                for attempt in range(3):
                    try:
                        sync_obj.sync()
                        success=True
                        break
                    except Exception as exc:
                        say(f'WARNING: {phase} backup attempt {attempt+1}/3 failed: {exc}')
                        time.sleep(5*(attempt+1))
                if not success:
                    sync_errors.append(f'GCS backup repeatedly failed for {phase}')
                    proc.terminate()
                    break
        t=threading.Thread(target=backup_loop,daemon=True); t.start()
    try:
        for line in proc.stdout:
            print(f'[{hold}/{phase}] {line.rstrip()}',flush=True)
        code=proc.wait()
    finally:
        stop.set()
        if sync_obj:
            t.join(timeout=90)
            # Local progress is valid even when child fails; checkpoint it before surfacing failure.
            sync_obj.sync()
    if sync_errors:
        raise RuntimeError('; '.join(sync_errors))
    if code!=0:
        raise RuntimeError(f'{hold}/{phase} subprocess exited {code}. See above; GCS progress was backed up.')
    if sync_obj:
        sync_obj.seal_complete()


def boot_inventory(scope):
    from src.evaluation.results import load_predictions
    seeds=(42,43,44)
    all_roots={}
    for gsroot in ('production/','replication/'):
        for obj in CLIENT.list_blobs(BUCKET,prefix=gsroot):
            if not obj.name.endswith('/predictions/test_2.npz'):
                continue
            root=obj.name.removesuffix('/predictions/test_2.npz')
            if root in all_roots:
                raise RuntimeError(f'Duplicate run: {root}')
            all_roots[root]=obj.name
    if len(all_roots)!=40:
        raise RuntimeError(f'Expected exactly 40 original/replication roots, found {len(all_roots)}')
    mapping={}
    for i,runroot in enumerate(sorted(all_roots),1):
        local=WORK/'bootstrap_inputs'/runroot/'test_2.npz'
        if not local.exists():
            get_file(all_roots[runroot],local)
        prediction=load_predictions(local)
        x=prediction['metadata']['experiment']
        if prediction['metadata']['lead_count']!=2 or prediction['metadata']['split']!='test' or x['smoke']:
            raise RuntimeError(f'Not a full held-out 2-lead test bundle: {runroot}')
        key=(x['seed'],x['held_out_dataset'],x['architecture'],x['training_strategy'])
        if key in mapping:
            raise RuntimeError(f'Duplicate scientific configuration: {key}')
        if x['seed'] not in seeds or x['held_out_dataset'] not in DATASET_ORDER or x['architecture'] not in ARCHS or x['training_strategy'] not in STRATEGIES:
            raise RuntimeError(f'Unexpected scientific identity: {key}')
        mapping[key]=runroot
        if i%10==0:
            say(f'Bootstrap inputs downloaded and validated: {i}/40')
    if len(mapping)!=40:
        raise RuntimeError('Expected 40 unique scientific identities')
    return mapping


def boot_run():
    from src.evaluation.results import load_predictions
    from src.evaluation.bootstrap import paired_bootstrap,write_bootstrap
    scope=os.environ.get('SH_BOOT_SCOPE','primary_2lead')
    if scope not in ('primary_2lead','strategy_all_leads','full_matrix'):
        raise ValueError('Invalid SH_BOOT_SCOPE')
    n=int(os.environ.get('SH_BOOT_N','2000'))
    if n<100: raise ValueError('SH_BOOT_N must be >= 100')
    bs_seed=int(os.environ.get('SH_BOOT_SEED','2026'))
    prefix=f'{BROOT}/n{n}_bootstrap{bs_seed}'
    mapping=boot_inventory(scope)
    jobs=[]
    for seed in (42,43,44):
        for held in DATASET_ORDER:
            for arch in ARCHS:
                std=mapping.get((seed,held,arch,'standard'))
                struct=mapping.get((seed,held,arch,'structured_lead_dropout'))
                if (std is None)!=(struct is None):
                    raise ValueError(f'Unmatched standard/structured: {seed}/{held}/{arch}')
                if std is not None:
                    for lead in (2,) if scope=='primary_2lead' else LEADS:
                        jobs.append(('strategy',seed,held,arch,'structured',lead,std,struct))
    if len([j for j in jobs if j[5]==2])!=20:
        raise ValueError('Expected 20 matched two-lead strategy pairs')
    if scope=='full_matrix':
        for seed in (42,43,44):
            for held in DATASET_ORDER:
                for strategy in STRATEGIES:
                    cnn=mapping.get((seed,held,'rescnn',strategy))
                    tf=mapping.get((seed,held,'waveform_transformer',strategy))
                    if (cnn is None)!=(tf is None):
                        raise ValueError(f'Unmatched architectures: {seed}/{held}/{strategy}')
                    if cnn is not None:
                        for lead in LEADS:
                            jobs.append(('architecture',seed,held,strategy,'architectures',lead,cnn,tf))
        for (seed,held,arch,strategy),run in sorted(mapping.items()):
            for lead in (6,4,3,2):
                jobs.append(('lead',seed,held,arch,strategy,lead,run,run))
    say(f'Bootstrap scope={scope}: {len(jobs)} comparisons, {n} resamples each')
    begin=time.monotonic()
    for index,(kind,seed,held,arch,strategy,lead,refroot,candroot) in enumerate(jobs,1):
        relation=f'{kind}/seed{seed}/{slug(held)}/{slug(arch)}_{slug(strategy)}/lead{lead}'
        remote=f'{prefix}/{relation}'
        reflead=12 if kind=='lead' else lead
        paths=[]
        for root,l in ((refroot,reflead),(candroot,lead)):
            local=WORK/'bootstrap_inputs'/root/f'test_{l}.npz'
            if not local.exists():
                get_file(f'{root}/predictions/test_{l}.npz',local)
            paths.append(local)
        input_hashes=[digest(path) for path in paths]
        marker=f'{remote}/COMPLETE.json'
        if gexists(marker):
            m=json.loads(gblob(marker).download_as_text())
            if m.get('commit')!=COMMIT or m.get('input_sha256')!=input_hashes or m.get('n_bootstrap')!=n or m.get('bootstrap_seed')!=bs_seed:
                raise RuntimeError(f'Existing bootstrap marker incompatible: {marker}')
            for f,sha in m['files'].items():
                obj=gblob(f'{remote}/{f}');obj.reload()
                if not obj.metadata or obj.metadata.get('sha256')!=sha:
                    raise RuntimeError(f'Incomplete old bootstrap output: {remote}/{f}')
            say(f'Bootstrap {index}/{len(jobs)} SKIP VERIFIED COMPLETE: {relation}')
            continue
        out=WORK/'bootstrap_outputs'/f'n{n}_seed{bs_seed}'/relation
        if out.exists():
            # A crash may have occurred after writing the CSV but before the GCS
            # completion marker. Quarantine, NEVER delete or overwrite it. Recompute;
            # immutable GCS object hashes must match or the rerun fails loudly.
            quarantine = WORK / 'quarantine' / 'bootstrap' / f'{os.getpid()}_{int(time.time())}' / relation
            quarantine.parent.mkdir(parents=True,exist_ok=True)
            out.rename(quarantine)
            say(f'Quarantined unsealed local bootstrap output at {quarantine}; safely recomputing.')
        result=paired_bootstrap(paths[0],paths[1],kind=kind,seed=bs_seed,n_bootstrap=n,alpha=.05)
        write_bootstrap(result,out)
        files={name:digest(out/name) for name in ('bootstrap.csv','bootstrap.json')}
        for name,sha in files.items():
            put_file(out/name,f'{remote}/{name}',expected=sha)
        marker_obj={'commit':COMMIT,'kind':kind,'experiment_seed':seed,'holdout':held,
                    'n_bootstrap':n,'bootstrap_seed':bs_seed,'input_sha256':input_hashes,
                    'files':files,'completed_utc':stamp()}
        put_json(marker_obj,marker,immutable=True)
        rows=[r for r in result['rows'] if r['diagnosis']=='macro' and r['metric']=='auroc']
        if len(rows)!=1: raise RuntimeError('Expected one macro AUROC row')
        row=rows[0]
        elapsed=(time.monotonic()-begin)/60
        say(f'Bootstrap {index}/{len(jobs)} PASS {relation}: macro delta={row["delta"]:+.4f} '
            f'95% CI [{row["delta_ci_low"]:+.4f}, {row["delta_ci_high"]:+.4f}]; elapsed={elapsed:.1f}m')
        put_json({'status':'running','scope':scope,'finished':index,'total':len(jobs),
                  'last':relation,'updated_utc':stamp()},f'{GCTRL}/bootstrap_status.json')
    put_json({'status':'complete','scope':scope,'finished':len(jobs),'total':len(jobs),
              'updated_utc':stamp()},f'{GCTRL}/bootstrap_status.json')
    say(f'Bootstrap COMPLETE ({len(jobs)} comparisons). Results: gs://{BUCKET}/{prefix}/')


def archive_ready():
    archive=WORK/'raw'/ 'physionet.rar'
    archive.parent.mkdir(parents=True,exist_ok=True)
    b=gblob('physionet.rar');b.reload()
    if not b.crc32c:
        raise RuntimeError('Archive GCS CRC32C absent; do not use unchecked raw data')
    if not archive.exists() or archive.stat().st_size!=b.size:
        tmp=archive.with_name('physionet.rar.part')
        tmp.unlink(missing_ok=True)
        say(f'Downloading {b.size/1024**3:.2f} GiB raw ECG archive from GCS...')
        if shutil.which('gcloud'):
            subprocess.run(['gcloud','storage','cp','gs://'+BUCKET+'/physionet.rar',str(tmp)],check=True)
        else:
            b.download_to_filename(str(tmp),timeout=1800)
        if tmp.stat().st_size!=b.size:
            raise RuntimeError('Archive downloaded size differs')
        os.replace(tmp,archive)
    # End-to-end CRC32C against object metadata (size alone is insufficient).
    import google_crc32c
    check=google_crc32c.Checksum()
    say('Verifying local PhysioNet RAR CRC32C...')
    with archive.open('rb') as f:
        for chunk in iter(lambda:f.read(32*1024*1024),b''):
            check.update(chunk)
    actual=base64.b64encode(check.digest()).decode('ascii')
    if actual!=b.crc32c:
        raise RuntimeError('PhysioNet archive CRC32C MISMATCH; refuse extraction')
    say('PASS: archive size + CRC32C checked.')
    return archive


def extract_raw():
    archive=archive_ready()
    base=WORK/'raw'/'unpacked'
    marker=WORK/'raw'/'extraction_complete.json'
    if marker.exists():
        note=json.loads(marker.read_text())
        root=Path(note['data_root'])
        if not root.is_dir():
            raise RuntimeError('Extraction marker exists but data root is missing')
        say(f'Using existing completed raw extraction: {root}')
        return root
    if base.exists() and any(base.iterdir()):
        raise RuntimeError(f'An incomplete raw extraction exists at {base}. Do not reuse it without '
                           'review; move/delete ONLY that scratch extraction folder and rerun.')
    base.mkdir(parents=True,exist_ok=True)
    if shutil.which('unrar'):
        command=['unrar','x','-idq','-o-',str(archive),str(base)+'/']
    elif shutil.which('7z'):
        command=['7z','x','-y',str(archive),'-o'+str(base)]
    elif shutil.which('unar'):
        command=['unar','-quiet','-no-directory','-o',str(base),str(archive)]
    else:
        say('Installing unar RAR extraction utility on CPU runtime...')
        subprocess.run(['apt-get','update','-qq'],check=True)
        subprocess.run(['apt-get','install','-y','-qq','unar'],check=True)
        command=['unar','-quiet','-no-directory','-o',str(base),str(archive)]
    say('Extracting raw ECG archive. This may be slow on CPU; no GCS writes...')
    log=LOG/'raw_extraction.log'
    with log.open('w') as f:
        proc=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT)
        while proc.poll() is None:
            time.sleep(60)
            free=shutil.disk_usage(WORK).free/1024**3
            say(f'Raw extraction running: free disk {free:.1f} GiB; PID {proc.pid}')
            if free<8:
                proc.terminate()
                raise RuntimeError('Disk safety floor reached; extraction stopped. Inspect storage.')
        rc=proc.wait()
    if rc!=0:
        raise RuntimeError(f'Archive extraction exited {rc}. Last log:\n'+ '\n'.join(log.read_text(errors='replace').splitlines()[-12:]))
    from src.data.splits import load_split
    candidates=[d for d in base.rglob('training') if d.is_dir()]
    chosen=[]
    for d in candidates:
        good=True
        for held in DATASET_ORDER:
            row=load_split(held,'test').iloc[0]
            if not (d/str(row['relative_header'])).with_suffix('.hea').is_file():
                good=False;break
        if good:chosen.append(d)
    if len(chosen)!=1:
        raise RuntimeError(f'Cannot uniquely locate raw training root, found {len(chosen)} matching directories. '
                           f'Candidate training directories: {[str(x) for x in candidates[:10]]}')
    root=chosen[0]
    marker.write_text(json.dumps({'data_root':str(root),'archive_gcs_crc32c':gblob('physionet.rar').crc32c},indent=2)+'\n')
    say(f'PASS: raw data present for 4 dataset rotations: {root}')
    return root


def xgb_run():
    root=extract_raw()
    begin=time.monotonic()
    for j,held in enumerate(DATASET_ORDER,1):
        say(f'===== XGBOOST ROTATION {j}/4: {held} =====')
        parent=WORK/'xgboost'/slug(held)
        fe=PhaseSync('features',held,parent/'features')
        fi=PhaseSync('fit',held,parent/'fit')
        fe_resume=fe.restore()
        args=[sys.executable,'-m','scripts.run_xgboost','extract',
              '--holdout',held,'--data-root',str(root),'--output-dir',str(fe.directory),
              '--chunk-size','256']
        if fe_resume:args.append('--resume')
        say(f'Extracting verified 120-feature × 5-lead cache for {held}...')
        run_logged(args,phase='features',hold=held,sync_obj=fe)
        fi_resume=fi.restore()
        args=[sys.executable,'-m','scripts.run_xgboost','run',
              '--holdout',held,'--feature-dir',str(fe.directory), '--output-dir',str(fi.directory),
              '--seed','42','--threshold-policy','per-lead']
        if fi_resume:args.append('--resume')
        run_logged(args,phase='fit',hold=held,sync_obj=fi)
        elapsed=(time.monotonic()-begin)/3600
        say(f'PASS: XGBOOST {j}/4 rotations complete, {j*5}/20 fits; elapsed={elapsed:.2f}h')
        put_json({'status':'running','completed_rotations':j,'complete_fits':j*5,
                  'total_fits':20,'last_holdout':held,'updated_utc':stamp()},f'{GCTRL}/xgboost_status.json')
    put_json({'status':'complete','completed_rotations':4,'complete_fits':20,
              'total_fits':20,'updated_utc':stamp()},f'{GCTRL}/xgboost_status.json')
    say(f'XGBOOST COMPLETE: 20/20 saved independent fits. Output: gs://{BUCKET}/{XROOT}/')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('bootstrap','xgboost','status'))
    args=parser.parse_args()
    if args.action=='status':
        for label in ('bootstrap','xgboost'):
            p=f'{GCTRL}/{label}_status.json'
            if gexists(p):say(f'{label}: {gblob(p).download_as_text()}')
            else:say(f'{label}: not yet started')
        return
    verify_environment()
    job_name=args.action
    status_remote=f'{GCTRL}/{job_name}_status.json'
    # If a worker is re-run, completed outputs are verified/skipped individually.
    put_json({'status':'starting','updated_utc':stamp()},status_remote)
    try:
        if args.action=='bootstrap':boot_run()
        else:xgb_run()
    except BaseException as e:
        put_json({'status':'FAILED','updated_utc':stamp(),'error':repr(e)},status_remote)
        say(f'FAILED {args.action}: {e}')
        traceback.print_exc()
        raise


if __name__=='__main__':
    main()
