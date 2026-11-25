from pathlib import Path
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent; T=P/'tables'; A=P/'appendix'; A.mkdir(exist_ok=True)
def read(f): return pd.read_csv(T/(f+'.csv'))
arch={'rescnn':'CNN','waveform_transformer':'TF'}; ds={'PTB-XL':'PTB-XL','Georgia':'Georgia','Chapman-Shaoxing':'Chapman','Ningbo':'Ningbo'}; st={'standard':'S','structured_lead_dropout':'D'}; masks={'II_V2':'II/V2','I_V2':'I/V2','I_II_V3':'I/II/V3','I_II_V2_V5':'I/II/V2/V5'}; perturb=['baseline_wander','gain','gaussian_noise','lead_corruption','time_shift']; pert={'baseline_wander':'Wander','gain':'Gain','gaussian_noise':'Noise','lead_corruption':'Lead','time_shift':'Shift'}
order=list(ds); leadorder=[12,6,4,3,2]
def num(x,n=4): return f'{x:.{n}f}'.replace('0.','.').replace('-.','-.') if abs(x)<1 else f'{x:.{n}f}'
def signed(x,n=4): return ('+' if x>=0 else '-')+num(abs(x),n)
def table(caption,label,cols,head,rows,wide=False,size='small',sep=3):
 env='table*' if wide else 'table'; return '\\begin{'+env+'}[!t]\n\\caption{'+caption+'}\\label{'+label+'}\\centering\\'+size+'\n\\setlength{\\tabcolsep}{'+str(sep)+'pt}\n\\begin{tabular}{'+cols+'}\\toprule\n'+head+r'\\\midrule'+'\n'+'\n'.join(' & '.join(map(str,r))+r'\\' for r in rows)+'\\bottomrule\n\\end{tabular}\n\\end{'+env+'}\n'
def counts(d,col='delta',ref=0):
 return (len(d),signed(d[col].mean()),str(int((d.ci_low>ref).sum()))+'/'+str(int((d.ci_high<ref).sum())))
def write(f,s): (A/f).write_text(s)
core=read('core_seed42'); cm=read('core_matched'); r1=read('rq1'); r2=read('rq2_probes'); r3=read('rq3'); saved=read('saved_metrics'); xgb=read('xgboost_saved_metrics'); aug=read('clean_augmentation'); rp=read('rq2_pairs'); sec=read('rq3_secondary'); core_rot=saved[(saved.path.str.startswith('artifacts/production/'))&(saved.diagnosis=='macro')];
# Main results expansion, each table directly assembled from frozen CSVs.
methods=[('rescnn','standard'),('rescnn','structured_lead_dropout'),('waveform_transformer','standard'),('waveform_transformer','structured_lead_dropout')]
def pick(d, **kw):
 for k,v in kw.items(): d=d[d[k]==v]
 assert len(d)==1,(kw,len(d)); return d.iloc[0]
f1=[]
for L in leadorder:
 f1.append([L]+[num(pick(core,architecture=a,training_strategy=s,lead_count=L,metric='f1').value) for a,s in methods]+[num(pick(read('xgboost_means'),lead_count=L,metric='f1').value)])
write('main_f1.tex',table('Seed-42 macro F1, averaged equally across the four test rotations. S and D denote standard and structured training; thresholds are fitted on matching development validation.','tab:f1','crrrrr',r'Leads & CNN-S & CNN-D & TF-S & TF-D & XGB',f1,sep=2.6))
seedrows=[]
for a in arch:
 for seed in [42,43,44]:
  d=cm[(cm.architecture==a)&(cm.seed==seed)&(cm.lead_count==2)&(cm.diagnosis=='macro')]; u=d[d.metric=='auroc']; p=d[d.metric=='auprc']; seedrows.append([arch[a],seed,len(u),num(u.delta.mean()),num(p.delta.mean()),str(int((u.ci_low>0).sum()))+'/'+str(len(u))])
write('main_replication.tex',table('Two-lead strategy gains by architecture and training seed. Seed 44 covers only PTB-XL and Ningbo. Pos. is the number of positive nominal AUROC intervals out of available rotations.','tab:replication','lcrrrr',r'Model & Seed & $n$ & AUROC & AP & Pos.',seedrows))
unseen=r1[(r1.task=='unseen')&(r1.contrast=='unseen_strategy')]
rows=[]
for mask in ['I_V2','II_V2','I_II_V3','I_II_V2_V5']:
 for a in arch:
  d=unseen[(unseen['mask']==mask)&(unseen.architecture==a)&(unseen.diagnosis=='macro')]; u=d[d.metric=='auroc']; p=d[d.metric=='auprc']; rows.append([masks[mask],arch[a],len(u),num(u.delta.mean()),num(p.delta.mean()),str(int((u.ci_low>0).sum()))+'/'+str(len(u))])
write('main_unseen.tex',table('Unseen-mask strategy gains by lead identity and backbone. Each row averages available groups, not identical factorial coverage. Pos. counts positive AUROC intervals.','tab:maskidentity','llrrrr',r'Mask & Model & $n$ & AUROC & AP & Pos.',rows,sep=2.5))
rows=[]
for D in order:
 d=r2[r2.dataset==D]; vals=[]
 for k in ['label_only','neural_only','pattern_centered','neural_plus_diagnoses']: vals.append(num(d[d.probe==k].point.mean()))
 rows.append([ds[D],len(d[d.probe=='neural_only'])]+vals)
write('main_source.tex',table('Mean source-probe balanced accuracy by held-out rotation (development validation only). Label, neural, centered and combined probes use the same included representation conditions.','tab:sourcecontrols','lrrrrr',r'Rotation & $n$ & Label & Neural & Center & Comb.',rows,sep=2.3))
rows=[]
for L in [2,12]:
 for m in ['auroc','auprc']:
  d=r3[(r3.lead==L)&(r3.metric==m)&(r3.diagnosis=='macro')]; cols=['original_corrupted_minus_clean','augmented_corrupted_minus_clean','augmentation_robustness_interaction','augmented_minus_original_corrupted']; vals=[signed(d[d.contrast==c].delta.mean(),5) for c in cols]; rows.append([L,'AUROC' if m=='auroc' else 'AP']+vals)
write('main_corrupt.tex',table('Matched corruption means by lead count (70 comparisons per row). $O_p-O_c$ and $A_p-A_c$ are within-model changes; $I_p$ is the interaction; $A_p-O_p$ compares absolute corrupted-input performance.','tab:abscorrupt','clrrrr',r'Leads & Metric & $O_p-O_c$ & $A_p-A_c$ & $I_p$ & $A_p-O_p$',rows,size='scriptsize',sep=2.3))
# Appendix: full seed-42 macro score matrix, three metrics, one row per rotation/mask.
for m in ['auroc','auprc','f1']:
 rows=[]
 for D in order:
  for L in leadorder:
   vals=[num(pick(core_rot,architecture=a,training_strategy=s,held_out_dataset=D,lead_count=L,metric=m).value) for a,s in methods]
   val=pick(xgb,held_out_dataset=D,lead_count=L,metric=m,diagnosis='macro').value
   rows.append([ds[D],L]+vals+[num(val)])
 write('scores_'+m+'.tex',table('Seed-42 test macro '+{'auroc':'AUROC','auprc':'AUPRC','f1':'F1'}[m]+' by rotation and official lead condition. XGB is separately fitted for each mask.','tab:app'+m,'lcrrrrr',r'Dataset & Leads & CNN-S & CNN-D & TF-S & TF-D & XGB',rows,size='scriptsize',sep=2.4))
# All diagnosis by official mask and unseen groups, including sign counts.
rows=[]
for L in leadorder:
 for diag in ['y_NSR','y_SB','y_STach','y_TAb']:
  d=cm[(cm.lead_count==L)&(cm.diagnosis==diag)]; u=d[d.metric=='auroc']; p=d[d.metric=='auprc']; rows.append([L,diag[2:],num(u.delta.mean()),counts(u)[2],num(p.delta.mean()),counts(p)[2]])
write('official_diagnosis.tex',table('Diagnosis-level strategy gains across 20 original/replication pairs at each mask. P/N gives counts of intervals wholly positive/negative; the remainder include zero.','tab:appdiag','clrrrr',r'Leads & Label & AUROC & P/N & AP & P/N',rows,sep=3))
rows=[]
for mask in ['I_V2','II_V2','I_II_V3','I_II_V2_V5']:
 for diag in ['macro','y_NSR','y_SB','y_STach','y_TAb']:
  d=unseen[(unseen['mask']==mask)&(unseen.diagnosis==diag)]; u=d[d.metric=='auroc']; p=d[d.metric=='auprc']; rows.append([masks[mask],diag.removeprefix('y_'),len(u),num(u.delta.mean()),counts(u)[2],num(p.delta.mean()),counts(p)[2]])
write('unseen_diagnosis.tex',table('Unseen-mask strategy gains by exact mask and diagnosis; macro is the within-comparison mean. P/N denotes nominal positive/negative interval counts.','tab:appunseen','llrrrrr',r'Mask & Label & $n$ & AUROC & P/N & AP & P/N',rows,size='scriptsize',sep=2))
# Original/augmented clean differences all 14 identities + two unresolved alias choices each.
rows=[]
for (a,s,D),d in aug[~aug.ambiguous].groupby(['architecture','training_strategy','held_out_dataset'],sort=False):
 vals=[signed(pick(d,metric=m).delta) for m in ['auroc','auprc','f1']];rows.append([ds[D],arch[a],st[s]]+vals)
rows.sort(key=lambda x:(x[0],x[1],x[2]))
write('augmentation_clean.tex',table('All 14 unambiguous clean two-lead augmentation-associated changes (augmented minus original). All are seed 42.','tab:appclean','lllrrr',r'Dataset & Model & Train & AUROC & AP & F1',rows,size='scriptsize',sep=3))
# Probe table across each held-out rotation. Table uses same four probe variants and 56 condition rows.
for j,D in enumerate(order):
 rows=[]
 for (condition,a,s,L),d in r2[r2.dataset==D].groupby(['condition','architecture','strategy','lead'],sort=True):
  vals=[num(pick(d,probe=m).point) for m in ['label_only','neural_only','pattern_centered','neural_plus_diagnoses']]; rows.append(['Aug' if condition=='augmented' else 'Orig',arch[a],st[s],L]+vals)
 write('probe_'+str(j)+'.tex',table('Held-out rotation '+D+': validation source balanced accuracy for available representation conditions. Orig/Aug identify original or augmented backbones.','tab:appprobe'+str(j),'lllcrrrr',r'Cond. & Model & Tr. & L & Label & Neural & Center & Comb.',rows,size='scriptsize',sep=1.8))
# Corruption interactions for each matched group and perturbation, 28 rows per metric.
for m in ['auroc','auprc']:
 rows=[]
 for (D,a,s,L),d in r3[(r3.diagnosis=='macro')&(r3.metric==m)&(r3.contrast=='augmentation_robustness_interaction')].groupby(['dataset','architecture','strategy','lead']):
  vals=[]
  for p in perturb:
   r=pick(d,perturbation=p); v=signed(r.delta,5); vals.append(v+('+' if False else '')+('$^{+}$' if r.ci_low>0 else '$^{-}$' if r.ci_high<0 else ''))
  rows.append([ds[D],arch[a],st[s],L]+vals)
 write('corrupt_'+m+'.tex',table('Macro '+('AUROC' if m=='auroc' else 'AUPRC')+' augmentation robustness interactions for every matched model/lead group. Superscript $+$ or $-$ marks nominal 95\\% intervals entirely positive or negative. Values are rounded to five decimals; signs are assigned before rounding.','tab:appcorr'+m,'lllcrrrrr',r'Dataset & Model & Tr. & L & Wander & Gain & Noise & Lead & Shift',rows,wide=True,size='small',sep=4))
# Secondary interactions summarized per grouping, no duplicate claims of independence.
rows=[]
for (k,m),d in sec[(sec.diagnosis=='macro')&(sec.contrast=='candidate_minus_reference_augmentation_robustness_interaction')].groupby(['kind','metric']):
 rows.append([{'architecture':'TF $-$ CNN','strategy':'D $-$ S','lead':'2 $-$ 12'}[k], 'AUROC' if m=='auroc' else 'AP',len(d),signed(d.delta.mean(),5),counts(d)[2]])
write('secondary.tex',table('Secondary differences in corruption robustness interactions, candidate minus reference, across the five perturbations. P/N counts nominal intervals wholly above/below zero. These are repeated contrasts; some architecture comparisons use different precision modes.','tab:appsecondary','llrrr',r'Contrast & Metric & $n$ & Mean & P/N',rows,size='small',sep=3))
# Report edits use existing structure, title, style, author list, no evidence after cutoff.
s=(P/'main.tex').read_text()
# Protect source idempotence: read original from archived source when needed.
insertions=[
('\\section{RQ1: Reduced-lead robustness}',r'''\subsection{Interpreting the evaluation endpoints}
The classification target is a vector of four binary indicators, not a choice among four mutually exclusive classes. With logit $z_{ik}$, probability $\hat y_{ik}=\sigma(z_{ik})$ and target $y_{ik}$, the per-label binary cross-entropy is $-y_{ik}\log\hat y_{ik}-(1-y_{ik})\log(1-\hat y_{ik})$. The implementation averages over observed entries (all four labels are observed under the frozen mapping). Masking a lead removes input information; it does not mask the target or change the denominator of this loss. Neither backbone is retrained when switching the test lead configuration. For the XGBoost baseline, by contrast, each mask has its own fitted classifiers.

AUROC assesses ranking across positives and negatives, whereas AP emphasizes precision at retrieved positives. F1 further depends on the selected threshold. Per-lead F1 thresholding therefore measures classification using a validation-selected operating point for that configuration; it is not a fixed-threshold stress test. In particular, PTB-XL has 17,461 NSR positives among 21,836 recordings, while Georgia has 1,749 among 10,329. This prevalence difference matters when interpreting AP and F1 across rotations. We retain all three metrics to distinguish rank discrimination from thresholded decisions. Macro averaging assigns equal weight to the four diagnoses and our rotation means assign equal weight to each held-out dataset rather than each individual ECG.

\section{RQ1: Reduced-lead robustness}'''),
('\\subsection{Unseen lead sets}',r'''\subsection{Thresholded performance and replication}
\input{appendix/main_f1.tex}
Macro F1 follows the overall improvement observed in rank metrics at two leads: CNN standard and structured scores are 0.5948 and 0.7145; the corresponding Transformer scores are 0.4511 and 0.6608 (Table~\ref{tab:f1}). The lead-specific XGBoost result is 0.4427. The structured CNN remains near its full-lead macro F1 of 0.7209 even with only I and II. These scores use independently fitted validation thresholds per mask, so the comparison does not demonstrate that a single threshold would retain its performance when leads disappear. The complete per-rotation AUROC, AP and F1 matrices appear in Appendix~\ref{app:official}.

\input{appendix/main_replication.tex}
Table~\ref{tab:replication} separates the primary seed from the replication seeds. In both complete four-rotation seeds, the Transformer gains exceed the CNN gains on average, while the absolute gains vary by seed. In the smaller seed-44 subset the mean AUROC changes are 0.0366 (CNN) and 0.2704 (Transformer). This is an available two-rotation mean rather than evidence that changing the seed alone increases the effect: the rotation mixture differs. Every individual two-lead macro AUROC interval is positive across the full set of 20 pairs (Figure~\ref{fig:appforest}). The replication is evidence for consistency within these trained configurations, not a distribution over all retraining outcomes. Appendix~\ref{app:official} also reports the diagnosis-level gains for every official mask.

\subsection{Unseen lead sets}'''),
('\\section{RQ2: Dataset dependence and held-out performance}',r'''\input{appendix/main_unseen.tex}
The mask-specific breakdown (Table~\ref{tab:maskidentity}) shows why grouping by lead count alone can hide differences. Among available CNN comparisons, mean AUROC gain is 0.0488 for II/V2 versus 0.0137 for I/V2; among Transformer comparisons the respective gains are 0.1621 and 0.1263. For I/II/V2/V5 the mean CNN gain is only 0.0061, compared with 0.0804 for the Transformer. These are group means for available comparisons and do not isolate a causal effect of adding or replacing one lead. The detailed diagnosis results in Appendix~\ref{app:unseen} further show that TAb has fewer entirely positive intervals than NSR for unfamiliar masks, so the average gain cannot substitute for a diagnosis-specific evaluation.

\section{RQ2: Dataset dependence and held-out performance}'''),
('\\section{RQ3: Mild augmentation and corruption}',r'''\input{appendix/main_source.tex}
The rotation-level breakdown in Table~\ref{tab:sourcecontrols} clarifies the role of the diagnosis-only control. When PTB-XL is held out, the control has balanced accuracy 0.3333, compared with 0.6263 when Ningbo is held out. The three source categories and their development label distributions differ between those rotations. Thus a raw neural-probe score should not be compared against a common diagnosis-only value across all four rotations. For example, the mean neural score is 0.5051 for the PTB-XL rotation and 0.7859 for Ningbo; the corresponding diagnosis-centered means are 0.5062 and 0.6956. Centering does not guarantee that source-specific information is absent and can even increase linear separability for some conditions. The complete available probe-condition matrix is in Appendix~\ref{app:probes}. These results concern the information accessible in a linear probe; a different classifier or a different split would be a different experiment.

\section{RQ3: Mild augmentation and corruption}'''),
('\\section{Discussion and limitations}',r'''\input{appendix/main_corrupt.tex}
Absolute corrupted-input performance and the four-way interaction can lead to different conclusions. Table~\ref{tab:abscorrupt} separates them at two and 12 leads. For two-lead macro AUROC the mean interaction is positive (0.000709), yet augmented models have lower mean absolute corrupted-input performance than their original counterparts ($-0.001460$). At 12 leads both means are positive (0.000288 and 0.002532 respectively). The interaction therefore addresses sensitivity to the imposed perturbation rather than declaring the augmented model superior in every respect. At each lead count the mean includes five perturbations for each of 14 model pairs, so the clean difference is repeated five times; these are not 70 independent training runs. The full clean pair results and perturbation-specific interactions are given in Appendix~\ref{app:augmentation}, with the secondary matched contrasts summarized separately.

\section{Discussion and limitations}'''),
('\\section{Evidence freeze and reproducibility}',r'''\subsection{Implications for reporting and remaining coverage}
For a model choice under the specific frozen evaluation, the primary seed gives a higher absolute mean two-lead AUROC for the structured CNN than the structured Transformer. The relative improvement from structured training is larger for the Transformer, but this is a different criterion. In the absence of an external deployment cohort, the present work supports reporting both the absolute score and the loss relative to the corresponding full-lead condition, with diagnosis and source breakdowns. It does not establish a preferred architecture for every acquisition setting.

The original matrix and available extensions address distinct questions. The original/replication runs cover the five official masks; the unseen-mask extension is restricted to four named alternatives; the source-probe extension covers only the development pools at two and 12 leads; the corruption extension uses the mild recipe, two lead counts and one augmentation training seed. Four original unseen-mask pairs and four original CNN embedding conditions remain unavailable, and the two ambiguous augmented CNN identities are excluded from primary matched extension results. Resolving these gaps or testing other masks, additional training seeds, independently sampled perturbations and naturally acquired reduced-lead ECGs would extend the scope; none is necessary to interpret the completed comparisons as stated. No results from such additional experiments are included at the poster cutoff.

\section{Evidence freeze and reproducibility}''')]
for old,new in insertions:
 assert s.count(old)==1,old;s=s.replace(old,new)
appendix=r'''
\clearpage
\appendix
\section{Official-mask results}\label{app:official}
Tables~\ref{tab:appauroc}--\ref{tab:appf1} report the complete seed-42 macro test matrices for all four held-out rotations, five official masks and five methods. The diagnosis-level strategy contrasts (Table~\ref{tab:appdiag}) include all available original and replication pairs. Figure~\ref{fig:appforest} displays every two-lead macro AUROC contrast and its paired interval. All tables derive from the same frozen result files used in the manuscript. S/D denote standard/structured training; TF denotes the waveform Transformer. These summaries retain the rotation and mask identities rather than combining records across cohorts.
\input{appendix/scores_auroc.tex}
\input{appendix/scores_auprc.tex}
\input{appendix/scores_f1.tex}
\input{appendix/official_diagnosis.tex}
\begin{figure*}[!t]
\centering\includegraphics[width=.79\textwidth]{figures/core_two_lead_intervals.pdf}
\caption{Every available original/replication two-lead macro AUROC strategy comparison (20 pairs). Dots are structured-minus-standard point estimates, bars are nominal paired 95\% group-bootstrap intervals. Seed 44 is only available for PTB-XL and Ningbo.}\label{fig:appforest}
\end{figure*}
\clearpage
\section{Unseen-mask diagnosis results}\label{app:unseen}
Table~\ref{tab:appunseen} separates the 104 available unseen-mask groups by named mask and diagnosis. Each row is an equal-weight average over its groups. The P/N counts classify individual nominal intervals and do not constitute a global hypothesis test. The original and augmented model conditions are combined in this table; the architecture/condition breakdown is given in Table~\ref{tab:unseen} in the manuscript. Complete per-group intervals for all seven contrasts are retained in the accompanying \texttt{tables/rq1.csv}.
\input{appendix/unseen_diagnosis.tex}
\section{Development representation results}\label{app:probes}
Tables~\ref{tab:appprobe0}--\ref{tab:appprobe3} show all 56 available representation conditions. Each row uses three-source development validation balanced accuracy. The four diagnosis-only rotation controls repeat within the corresponding rotation; they are not 56 independent control fits. Missing combinations are not filled in. The exact condition identities, backend and intervals are retained in \texttt{tables/rq2\_probes.csv}; matched differences appear in \texttt{tables/rq2\_pairs.csv}.
\input{appendix/probe_0.tex}
\input{appendix/probe_1.tex}
\input{appendix/probe_2.tex}
\input{appendix/probe_3.tex}
\clearpage
\section{Augmentation and corruption results}\label{app:augmentation}
Table~\ref{tab:appclean} lists the clean two-lead changes for every unambiguous original/augmented model pair. Tables~\ref{tab:appcorrau roc} and~\ref{tab:appcorraup rc} provide the corresponding four-way interactions by perturbation and lead count, using matched fresh clean and perturbed predictions. Positive interaction values indicate a more favorable change from clean to corrupted input for the augmented checkpoint. A positive value alone does not imply that the augmented model achieves a higher absolute corrupted-input score. The detailed point estimates, intervals and 99\% sensitivity endpoints are in \texttt{tables/rq3.csv}.
\input{appendix/augmentation_clean.tex}
\input{appendix/secondary.tex}
\input{appendix/corrupt_auroc.tex}
\input{appendix/corrupt_auprc.tex}
'''.replace('appcorrau roc','appcorrauroc').replace('appcorraup rc','appcorraup rc'.replace(' ',''))
s=s.replace('\\end{document}',appendix+'\n\\end{document}')
(P/'main.tex').write_text(s)
