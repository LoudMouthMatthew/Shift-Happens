from pathlib import Path
p=Path('main.tex');s=p.read_text();s=s.replace('\\newcommand{\\theHalgorithm}{\\arabic{algorithm}}','\\newcommand{\\theHalgorithm}{\\arabic{algorithm}}\n\\makeatletter\n\\newenvironment{resultstable}{\\par\\medskip\\noindent\\begin{minipage}{\\columnwidth}\\def\\@captype{table}}{\\end{minipage}\\par\\medskip}\n\\makeatother')
# All narrow appendix tables in normal reading order, captions use existing ICML styles.
for f in Path('appendix').glob('*.tex'):
 t=f.read_text()
 if f.name.startswith('main_'):
  t=t.replace('[!t]','[htbp]')
 elif '\\begin{table}' in t:
  t=t.replace('\\begin{table}[!t]','\\begin{resultstable}').replace('\\end{table}','\\end{resultstable}')
 f.write_text(t)
# Split each full-width corruption matrix by source into two narrow tables, retain 5-decimal precision.
for m in ['auroc','auprc']:
 f=Path('appendix/corrupt_'+m+'.tex');t=f.read_text(); header,tail=t.split('\\midrule\n',1); rows,footer=tail.split('\\bottomrule',1); lines=[x for x in rows.splitlines() if x.strip()]; assert len(lines)==28
 # Groups alphabetical by dataset. Partition by 14 rows; preserve exact order and row identity.
 for i in range(2):
  l=lines[14*i:14*(i+1)]
  caption='Macro '+('AUROC' if m=='auroc' else 'AUPRC')+' corruption robustness interactions ('+str(i+1)+'/2). Superscript $+$/$-$: nominal interval wholly above/below zero. Five-decimal values; CI signs assigned before rounding.'
  # encode model+training into a single abbreviated column, use short dataset name and strip leading plus on positive values (sign implicit).
  out=[]
  for row in l:
   cells=row.removesuffix('\\\\').split(' & '); assert len(cells)==9,cells
   cells[0]={'Chapman':'Chap.','Georgia':'GA','Ningbo':'NB','PTB-XL':'PTB'}[cells[0]]
   cells=[cells[0],cells[1]+'-'+cells[2],cells[3]]+[c.removeprefix('+') for c in cells[4:]]
   out.append(' & '.join(cells)+'\\\\')
  # 8 cols, compact but visually legible 8pt.
  a='\\begin{resultstable}\n\\caption{'+caption+'}\\label{tab:appcorr'+m+str(i)+'}\\centering\\scriptsize\n\\setlength{\\tabcolsep}{1.5pt}\n\\begin{tabular}{llcrrrrr}\\toprule\nData & Model & L & Wander & Gain & Noise & Lead & Shift\\\\\\midrule\n'+'\n'.join(out)+'\\bottomrule\n\\end{tabular}\n\\end{resultstable}\n'
  Path('appendix/corrupt_'+m+'_'+str(i)+'.tex').write_text(a)
 f.unlink()
# move forest plot to before unseen section, avoid float-only page; narrow inline figure below tables if it fits, wide float with surrounding material otherwise.
s=s.replace('\\clearpage\n\\section{Unseen-mask diagnosis results}', '\\section{Unseen-mask diagnosis results}')
s=s.replace('\\clearpage\n\\section{Augmentation and corruption results}', '\\section{Augmentation and corruption results}')
s=s.replace('Tables~\\ref{tab:appcorrauroc} and~\\ref{tab:appcorrauprc}', 'Tables~\\ref{tab:appcorrauroc0}--\\ref{tab:appcorrauprc1}')
s=s.replace('\\input{appendix/corrupt_auroc.tex}\n\\input{appendix/corrupt_auprc.tex}',r'''\paragraph{Perturbation-specific interactions.} In the four following tables, Chap. = Chapman-Shaoxing, GA = Georgia, NB = Ningbo, PTB = PTB-XL. CNN/TF and S/D have the same meanings as above. A positive unmarked number may still have an interval including zero.
\input{appendix/corrupt_auroc_0.tex}
\input{appendix/corrupt_auroc_1.tex}
\input{appendix/corrupt_auprc_0.tex}
\input{appendix/corrupt_auprc_1.tex}''')
p.write_text(s)
