from pathlib import Path
exec(Path(__file__).with_name('regenerate_rank_bootstrap.py').read_text().split('rows=[];errs=[]')[0])
import re
rows=[];errs=[];skip=[];interactions=[];evals={}
for n in idx:
 if not n.endswith('/evaluation/evaluation.json') or 'augmentation_mild_v1' in n or '/xgboost/' in n:continue
 e=js(n);x=e['experiment'];key=(x['architecture'],x['training_strategy'],x['held_out_dataset'],x['seed']);assert key not in evals;evals[key]=n.removesuffix('/evaluation/evaluation.json')
for n in sorted(idx):
 if not n.endswith('.json'):continue
 if not any(x in n for x in ['/items/robustness_interaction_L','/items/augmentation_bootstrap_L','cpu_analysis_v15_rq1/items/augmentation/','cpu_analysis_v16_rq1/items/new_replication/','cpu_analysis_v17_rq1/items/new_replication/']):continue
 a=js(n)
 if a.get('status')!='PASS':skip.append((n,a.get('status')));continue
 try:
  r=a['result'];b=a.get('inputs',a.get('spec'));old='cpu_analysis_v14/' in n;four='/items/robustness_interaction_L' in n;new='/items/new_replication/' in n
  if old:
   lead=int(re.search(r'_L(\d+)/',n).group(1));base=[x['evaluation_object']['name'].removesuffix('/evaluation/evaluation.json') for x in b['runs']];e=b['runs'][0]['experiment'];s=e['held_out_dataset'];arch=e['architecture'];seed=e['seed']
   if four:ps=[official(base[0],12,'test'),official(base[0],lead,'test'),official(base[1],12,'test'),official(base[1],lead,'test')]
   else:ps=[official(x,lead,'test') for x in base]
   rep=np.array([score(s,p) for p in ps]);d=np.einsum('m,mbs->bs',np.array(r['coefficients'],float),rep);dist={'robustness_interaction' if four else 'augmentation_associated_delta':d}
  elif new:
   t=b.get('task',b.get('metadata'));arch=t['architecture'];s=t['held_out_dataset'];seed=t['seed'];lead=t['lead'];base=[evals[arch,st,s,seed] for st in ['standard','structured_lead_dropout']];ps=[official(x,lead,'test') for x in base]+([official(x,12,'test') for x in base] if lead!=12 else []);rep=np.array([score(s,p) for p in ps]);dist={c:np.einsum('m,mbs->bs',np.array(k,float),rep) for c,k in r['contrasts'].items()}
  else:
   t=b['task'];lead=t['lead'];e=b['runs'][0]['identity'];arch,_,s,seed=e;base=[x['evaluation']['name'].removesuffix('/evaluation/evaluation.json') for x in b['runs']];ps=[official(x,lead,'test') for x in base];rep=np.array([score(s,p) for p in ps]);dist={c:np.einsum('m,mbs->bs',np.array(k,float),rep) for c,k in r['contrasts'].items()}
  for z in r['rows']:
   c=z.get('contrast',next(iter(dist)));j=scopes.index((z['diagnosis'],z['metric']));x=dist[c][:,j];lo,hi=np.quantile(x,[.025,.975]);rows.append(dict(task=n,contrast=c,diagnosis=z['diagnosis'],metric=z['metric'],ci_low_error=abs(lo-z['ci_low']),ci_high_error=abs(hi-z['ci_high']),se_error=abs(x.std(ddof=1)-z['se'])))
   if c=='robustness_interaction':interactions.append(dict(architecture=arch,held_out_dataset=s,seed=seed,lead=lead,diagnosis=z['diagnosis'],metric=z['metric'],delta=z['delta'],ci_low=z['ci_low'],ci_high=z['ci_high'],se=z['se'],source=n))
 except Exception as e:errs.append((n,repr(e)));print('ERROR',n,repr(e),flush=True)
 if len(rows)%100==0:print(len(rows),len(errs),flush=True)
pd.DataFrame(rows).to_csv(O/'additional_rank_bootstrap_audit.csv',index=False);pd.DataFrame(interactions).to_csv(O/'official_robustness_interactions.csv',index=False);(O/'additional_rank_bootstrap_errors.json').write_text(json.dumps(errs,indent=2));(O/'additional_rank_bootstrap_skips.json').write_text(json.dumps(skip,indent=2));print('done',len(rows),len(errs),len(skip),flush=True)
