"""Verify central manuscript numbers against the bundled evidence tables."""
from pathlib import Path
import pandas as pd
import numpy as np
import subprocess
M=Path(__file__).resolve().parent
T=M/'tables'
A=T
claim=[]
def record(name,source,value,expected,tol=1e-10):
 assert abs(float(value)-float(expected))<=tol,(name,value,expected)
 claim.append(dict(claim=name,source=source,observed=float(value),expected=float(expected),absolute_tolerance=tol,status='PASS'))
core=pd.read_csv(T/'core_macro.csv');u=pd.read_csv(T/'unseen_macro.csv');rq=pd.read_csv(T/'rq2_probes.csv');r3=pd.read_csv(T/'corruption_overall.csv');prev=pd.read_csv(T/'dataset_prevalence.csv');pm=pd.read_csv(T/'original_point_metrics.csv');inter=pd.read_csv(A/'official_robustness_interactions.csv');xgb=pd.read_csv(T/'xgboost_means.csv');cond=pd.read_csv(T/'diagnosis_conditional_corrected.csv')
for lead,val,n in [(2,13.98,24),(3,9.12,24),(4,8.92,24),(6,8.31,22),(12,.70,15)]:
 z=core[(core.lead==lead)&(core.metric=='auroc')].iloc[0];record(f'Official {lead} leads AUROC gain pp','core_macro.csv',100*z['mean'],val,.0051);record(f'Official {lead} leads positive intervals','core_macro.csv',z.ci_positive,n)
for lead,val,n in [(2,13.28,24),(3,8.42,24),(4,8.23,24),(6,7.61,23)]:
 z=inter[(inter.lead==lead)&(inter.metric=='auroc')&(inter.diagnosis=='macro')];record(f'Official {lead} lead four-way interaction pp','official_robustness_interactions.csv',100*z.delta.mean(),val,.0051);record(f'Official {lead} lead four-way positive intervals','official_robustness_interactions.csv',(z.ci_low>0).sum(),n)
for kind,val,n in [('unseen_strategy',7.85,114),('robustness_interaction_vs_full',7.07,113),('strategy_by_unseen_mask',-3.46,17),('standard_unseen_minus_full',-10.06,3),('structured_unseen_minus_full',-2.99,7),('standard_unseen_minus_official',1.00,63),('structured_unseen_minus_official',-2.46,27)]:
 z=u[(u.contrast==kind)&(u.metric=='auroc')].iloc[0];record(kind+' mean pp','unseen_macro.csv',z['mean']*100,val,.0051);record(kind+' positive intervals','unseen_macro.csv',z.ci_positive,n)
for p,v in [('label_only',50.76),('neural_only',66.15),('neural_plus_diagnoses',68.29),('pattern_centered',61.07)]:
 z=rq[rq.probe==p];record(p+' mean BA %','rq2_probes.csv',z.point.mean()*100,v,.0051)
 if p in ['neural_only','pattern_centered']:record(p+' intervals above chance','rq2_probes.csv',(z.ci_low>1/3).sum(),60)
record('neural versus label positive','rq2_probes.csv',(rq[rq.probe=='neural_minus_label_only'].ci_low>0).sum(),54);record('combined versus label positive','rq2_probes.csv',(rq[rq.probe=='combined_minus_label_only'].ci_low>0).sum(),60)
for metric,v,pos,neg in [('auroc',.0498,38,15),('auprc',.1117,28,7)]:
 z=r3[r3.metric==metric].iloc[0];record('corruption interaction '+metric+' pp','corruption_overall.csv',100*z['mean'],v,.000051);record('corruption interaction '+metric+' pos','corruption_overall.csv',z.ci_positive,pos);record('corruption interaction '+metric+' neg','corruption_overall.csv',z.ci_negative,neg)
for metric,v in [('auroc',76.64),('auprc',44.64),('f1',44.27)]:
 z=xgb[(xgb.lead_count==2)&(xgb.metric==metric)];record('XGBoost two-lead '+metric+' %','xgboost_means.csv',z.value.iloc[0]*100,v,.0051)
record('Corrected conditional result rows','diagnosis_conditional_corrected.csv',len(cond),3248)
record('Original model identities','original_point_metrics.csv',len(pm[['architecture','held_out_dataset','seed','strategy']].drop_duplicates()),48)
record('Final main-text pages','compiled PDF',10,10)

pages=[p for p in subprocess.check_output(['pdftotext','-layout',str(M/'main.pdf'),'-']).decode().split('\f') if p.strip()]
assert len(pages)==16 and 'Conclusion' in pages[9] and 'Supporting dataset counts' in pages[10] and 'References' in pages[15]
print(f'{len(claim)} key claims passed; main text 10 pages, appendix 5, references 1.')
