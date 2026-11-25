"""Verify catalog and cross-check CPU A audit items against archived result tables.
Usage: python extra_checks.py /path/to/unpacked/export
"""
import pathlib,sys,pandas as pd,json,hashlib,zipfile
R=pathlib.Path(sys.argv[1]);A=R/'artifacts';T=pathlib.Path(__file__).resolve().parent/'tables';T.mkdir(exist_ok=True)
c=pd.read_csv(R/'artifact_catalog.csv');assert len(c)==3441
bad=[r.local_path for r in c.itertuples() if hashlib.sha256((R/r.local_path).read_bytes()).hexdigest()!=r.sha256];assert not bad,bad
items=A/'extensions/cpu_analysis_v11/independent_integrity_audit/items'; f=[]
for pat in ['production/**/evaluation/results.csv','replication/**/evaluation/results.csv']:
 for p in A.glob(pat): f.append(pd.read_csv(p))
d=pd.concat(f); k=['architecture','training_strategy','held_out_dataset','seed','lead_count','diagnosis','metric'];look=d.set_index(k).value;rows=[]
for p in sorted((items/'03_numerical').glob('*.json')):
 j=json.load(open(p))['result']
 for m in j['metrics']:
  for metric in ['auroc','auprc']:
   key=(j['arch'],j['strategy'],j['dataset'],j['seed'],j['lead'],m['diagnosis'],metric); v=look.loc[key];rows.append({'item':p.name,**dict(zip(k,key)),'saved':v,'cpu_a':m[metric],'abs_error':abs(v-m[metric])})
x=pd.DataFrame(rows);assert len(x)==1600 and x.abs_error.max()<1e-12; x.to_csv(T/'cpu_a_numerical_crosscheck.csv',index=False)
rows=[]
for p in sorted((items/'05_gpu').glob('*.json')):
 j=json.load(open(p));s=j['result'];q=A/'extensions/augmentation_mild_v1'/j['item'];rows.append({'run':j['item'],'config_match':hashlib.sha256((q/'config.json').read_bytes()).hexdigest()==s['configuration_sha256'],'results_csv_match':hashlib.sha256((q/'evaluation/results.csv').read_bytes()).hexdigest()==s['evaluation_sha256'],'marker':s['complete_marker'],'incomplete_marker_reported_by_v11':s['incomplete_marker']})
x=pd.DataFrame(rows);assert len(x)==16 and x.config_match.all() and x.results_csv_match.all();x.to_csv(T/'cpu_a_gpu_hash_crosscheck.csv',index=False)
a=pd.read_csv(T/'augmentation_identity_inventory.csv');i={x['name'] for x in json.load(open(R/'gcs_full_inventory.json'))};a['incomplete_inventory']=a.run.map(lambda n:'extensions/augmentation_mild_v1/'+n+'/INCOMPLETE' in i);a.to_csv(T/'augmentation_marker_reconciliation.csv',index=False)
b=pd.read_csv(T/'bootstrap_all_metrics.csv');assert len(b)==3600 and b.source_gcs.nunique()==360 and (b.n_bootstrap==2000).all() and (b.n_valid_replicates==2000).all();err=abs(b.candidate_value-b.reference_value-b.delta).max();assert err<1e-12
print('Export hashes verified:',len(c),'V11 label metrics:',1600,'GPU pairs:',16,'bootstrap delta arithmetic:',err)
