# Supplemental independent point and bootstrap checks. Uses archive loader from audit_predictions.py.
from pathlib import Path
exec(Path(__file__).with_name('audit_predictions.py').read_text().split('rows=[];errors=[];checks=[];regens=[];tasks=[]')[0])
import ast
from sklearn.metrics import balanced_accuracy_score
# Four earlier CPU single-model inference manifests.
points=[];contrasts=[];errs=[]
def cpu_chunk(r,s,split):
 m=json.loads(ref(r));rr=frames[s,split];keys=rr.record_key.to_numpy(str);assert m['n_records']==len(keys) and m['inputs']['split']==split;out=[];pos=0
 for c in m['chunks']:
  i,j=c['start'],c['stop'];assert i==pos and j>i;pos=j;a=np.load(io.BytesIO(ref(c['artifact'])),allow_pickle=False);assert np.array_equal(a['record_keys'],keys[i:j]);p=a['values'];assert p.shape==(j-i,4) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all();out.append(p)
 assert pos==len(rr);return np.concatenate(out)
for n in sorted(idx):
 if 'cpu_analysis_v15_rq1/items/unseen/' not in n or not n.endswith('.json'):continue
 a=js(n);b=a['inputs'];t=b['task'];r=a['result'];refs=t['manifest_refs']['test']
 if len(refs)!=2:continue
 try:
  base=[x['evaluation']['name'].removesuffix('/evaluation/evaluation.json') for x in b['runs']];s=b['runs'][0]['identity'][2];lead=t['lead'];ps=[]
  for x,y in zip(refs,base):
   assert json.loads(ref(x))['inputs']['run']['directory']==y;ps.append(cpu_chunk(x,s,'test'))
  ps += [official(x,lead,'test') for x in base]+[official(x,12,'test') for x in base];rr=frames[s,'test'];y=rr[L].to_numpy(int);v=np.array([rankvec([Rank(y[:,j],p[:,j]) for j in range(4)],np.ones(len(rr),np.int64)) for p in ps]);
  for k,role in enumerate(r['roles']):
   for z in r['point_metrics'][role]:
    j=scopes.index((z['diagnosis'],z['metric']));points.append(dict(task=n,role=role,diagnosis=z['diagnosis'],metric=z['metric'],saved=z['value'],recomputed=v[k,j],error=abs(v[k,j]-z['value'])))
  for z in r['rows']:
   j=scopes.index((z['diagnosis'],z['metric']));v0=np.array(r['contrasts'][z['contrast']])@v[:,j];contrasts.append(dict(task=n,contrast=z['contrast'],diagnosis=z['diagnosis'],metric=z['metric'],error=abs(v0-z['delta'])))
 except Exception as e:errs.append({'task':n,'error':repr(e)});print('CPU error',n,repr(e),flush=True)
pd.DataFrame(points).to_csv(O/'cpu_fallback_point_audit.csv',index=False);pd.DataFrame(contrasts).to_csv(O/'cpu_fallback_contrast_audit.csv',index=False);(O/'cpu_fallback_errors.json').write_text(json.dumps(errs,indent=2));print('fallback',len(points),len(contrasts),errs,flush=True)
# Full independent source-probe paired bootstrap, for all 60 saved probes and all 116 comparisons.
source=(D/'shift_final_workers/CPU_B_V17_Cell_1.py').read_text();tree=ast.parse(source)
def lit(name):return ast.literal_eval(next(x.value for x in tree.body if isinstance(x,ast.Assign) and any(isinstance(y,ast.Name) and y.id==name for y in x.targets)))
pins=lit('PROBE_PINS');controls=lit('CONTROL_PINS');probes={k:json.loads(ref(v))['result'] for k,v in pins.items()};ctrl={k:json.loads(ref(v))['result'] for k,v in controls.items()};probedist={};primary=[];pairout=[]
# Use identical first-appearance group numbering and PCG64 draws, but compute per-source recalls with dense block multiplication.
for s,c in ctrl.items():
 rr=frames[s,'val'].sort_values('record_key',kind='stable');y=np.array([c['classes'].index(x) for x in rr.dataset]);assert fp(rr.record_key.tolist())==c['val_keys_sha256'];ids=[k for k,r in probes.items() if r['identity'][2]==s];pred=[np.asarray(c['predicted'],int)];names=[('control','label_only')]
 for cid in ids:
  r=probes[cid];assert r['val_keys_sha256']==c['val_keys_sha256'];
  for mode in ['neural','combined','centered']:pred.append(np.asarray(r['predicted'][mode],int));names.append((cid,mode))
 u=group(rr);G=u.max()+1;counts=np.zeros((G,3));np.add.at(counts,(u,y),1);good=np.zeros((G,len(pred),3))
 for j,p in enumerate(pred):np.add.at(good[:,j,:],(u,y),(p==y).astype(float))
 rng=np.random.Generator(np.random.PCG64(2026));rep=[]
 for start in range(0,2000,100):
  w=np.array([np.bincount(rng.integers(0,G,size=G),minlength=G) for _ in range(100)],dtype=float);den=w@counts;z=(w@good.reshape(G,-1)).reshape(100,len(pred),3);rep.append((z/den[:,None,:]).mean(2))
 a=np.concatenate(rep);assert np.isfinite(a).all();mp=dict(zip(names,a.T));
 for cid in ids:
  r=probes[cid];v={'label_only':mp['control','label_only'],'neural_only':mp[cid,'neural'],'neural_plus_diagnoses':mp[cid,'combined'],'pattern_centered':mp[cid,'centered']};v.update(neural_minus_label_only=v['neural_only']-v['label_only'],combined_minus_label_only=v['neural_plus_diagnoses']-v['label_only'],centered_minus_neural=v['pattern_centered']-v['neural_only']);probedist[cid]=v
  for k,x in v.items():
   z=r['bootstrap']['intervals'][k];lo,hi=np.quantile(x,[.025,.975]);se=x.std(ddof=1);primary.append(dict(id=cid,probe=k,ci_low_error=abs(lo-z['ci_low']),ci_high_error=abs(hi-z['ci_high']),se_error=abs(se-z['se'])))
 print('source probe bootstrap',s,len(ids),flush=True)
# Use consolidated table as expected results, not as computational input.
p=pd.read_csv('/tmp/v19/stage1/tables/rq2_pairs.csv');mp={'neural_candidate_minus_reference':'neural_only','combined_candidate_minus_reference':'neural_plus_diagnoses','centered_candidate_minus_reference':'pattern_centered'}
for r in p.itertuples():
 x=probedist[r.candidate][mp[r.probe]]-probedist[r.reference][mp[r.probe]];lo,hi=np.quantile(x,[.025,.975]);pairout.append(dict(kind=r.kind,reference=r.reference,candidate=r.candidate,probe=r.probe,ci_low_error=abs(lo-r.ci_low),ci_high_error=abs(hi-r.ci_high),se_error=abs(x.std(ddof=1)-r.se)))
pd.DataFrame(primary).to_csv(O/'rq2_primary_independent_bootstrap.csv',index=False);pd.DataFrame(pairout).to_csv(O/'rq2_paired_independent_bootstrap.csv',index=False);print('RQ2',len(primary),len(pairout),flush=True)
