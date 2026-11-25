from pathlib import Path
import fitz, json, numpy as np
P=Path(__file__).resolve().parent
core=fitz.open(P/'updated_core_v17.pdf')
assert len(core)==32
appendix=fitz.open(P/'handoff_v17.pdf')
core.insert_pdf(appendix)
core.set_toc([[1,'Project handoff',1],[1,'Appendix: Cumulative evidence',33]]+[[min(4,r[0]+1),r[1],r[2]+32] for r in appendix.get_toc()])
core.set_metadata({'title':'Shifts Happen: Understanding Reduced-Lead ECG Robustness Under Cross-Dataset Shift','author':'Brandon Tsai, Chien (Aaron) Lee, Yifei Wang, Yinuo (Frank) Chen, Calvin Kwong [DEN], Matthew Montoya [DEN], Will Liao [DEN]'})
core.save(P/'Shifts Happen Handoff_v17.pdf',garbage=4,deflate=True)
