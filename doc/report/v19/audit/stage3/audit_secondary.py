from pathlib import Path
exec(Path(__file__).with_name('regenerate_rank_bootstrap.py').read_text().split('rows=[];errs=[]')[0])
T=Path('/tmp/v19/stage1/tables'); ds={};taskkeys={};rows=[];errs=[];primary=[]
for n in sorted(idx):
 if '/cpu_analysis_v15_rq3/items/corruption/' not in n or not n.endswith('.json'):continue
 a=js(n)
 if a.get('status')!='PASS':continue
 try:
  t=a['inputs']['task'];key=t['group_id'],t['perturbation'];taskkeys[Path(n).stem]=key;s,ps=task_data(n,a);rep=np.array([score(s,p) for p in ps]);r=a['result'];dist={name:np.einsum('m,mbs->bs',np.array(c,float),rep) for name,c in r['contrasts'].items()};ds[key]=dist
 except Exception as e:errs.append((n,repr(e)))
print('primary groups',len(ds),'errors',len(errs),flush=True)
for z in pd.read_csv(T/'rq3_secondary.csv').itertuples():
 try:
  j=scopes.index((z.diagnosis,z.metric));c=z.contrast.removeprefix('candidate_minus_reference_');x=ds[z.candidate,z.perturbation][c][:,j]-ds[z.reference,z.perturbation][c][:,j];lo,hi=np.quantile(x,[.025,.975]);rows.append(dict(candidate=z.candidate,reference=z.reference,perturbation=z.perturbation,contrast=c,diagnosis=z.diagnosis,metric=z.metric,ci_low_error=abs(lo-z.ci_low),ci_high_error=abs(hi-z.ci_high),se_error=abs(x.std(ddof=1)-z.se)))
 except Exception as e:errs.append((str(z.Index),repr(e)))
for z in pd.read_csv(T/'rq3.csv').itertuples():
 if z.contrast!='augmentation_robustness_interaction':continue
 try:
  j=scopes.index((z.diagnosis,z.metric));key=taskkeys[z.task_key];x=ds[key][z.contrast][:,j];lo,hi=np.quantile(x,[.005,.995]);primary.append(dict(group=key[0],perturbation=z.perturbation,diagnosis=z.diagnosis,metric=z.metric,ci99_low_error=abs(lo-z.ci99_low),ci99_high_error=abs(hi-z.ci99_high)))
 except Exception as e:errs.append((str(z.Index),repr(e)))
pd.DataFrame(rows).to_csv(O/'rq3_secondary_independent_bootstrap.csv',index=False);pd.DataFrame(primary).to_csv(O/'rq3_99_independent_bootstrap.csv',index=False);(O/'rq3_supplemental_errors.json').write_text(json.dumps(errs,indent=2));print(len(rows),len(primary),len(errs),flush=True)
