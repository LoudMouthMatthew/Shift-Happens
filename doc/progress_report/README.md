# Progress report - November 14, 2026

English report using the proposal's existing ICML 2021 two-column template and
author list. Four pages including references. This is a team-review draft, not
a claim that all catch-up gates or final experiments have finished.

PDF: `output/pdf/shift_happens_progress_report.pdf`.
Editable source: `doc/progress_report/main.tex`; bibliography: `main.bib`.
The style and bibliography style are unchanged copies of the proposal template.
No separate assignment rubric or page limit was supplied; four pages is a layout
outcome, not a claimed course requirement.

## Evidence used

Repository snapshot: `origin/STAG` at `4490360` (reviewed November 14).

| Report content | Source within STAG |
|---|---|
| A loader, preprocessing | `src/data/README.md`, `configs/data.json` |
| Counts, labels, splits, QA | `manifests/qa/qa_summary.md`, `manifests/labels/label_map.json`, `doc/B_process.md` |
| C model and acceptance | `doc/person_c.md`, `doc/person_c_real_acceptance.md` |
| D model and CPU/CUDA history | `doc/person_d.md` |
| E integration and outstanding validation | `doc/final_integration_checklist.md`, `src/training/`, `scripts/train.py` |
| F baseline values and historical protocol | `doc/person_f_baseline.md` |
| F metric conventions | `doc/person_f_metrics.md`, `doc/person_f_evaluation.md`, `src/evaluation/robustness.py` |
| Final proposed execution choices | `doc/final_methodology.md`, `configs/production_hparams.json` |

Additional inputs: user-provided project proposal (`main.pdf`), Catchup Plan,
and the Nejedly paper. Literature bibliography is reused from the proposal.
The November 14 audit independently ran tests (255 passed, 33 subtests passed;
two environment failures) and read-only split QA. Historical GPU/smoke outcomes
are attributed to handoff records, not represented as reruns. Baseline scores
were transcribed from F's document, not recalculated from unavailable predictions.

## Review before submission

- Keep deep-model scientific metrics and production experiments marked pending.
- Retain the distinction between historical 12-lead-trained XGBoost smoke and
  final lead-specific baseline protocol. No delta values are tabulated because
  the current implementation and proposal use opposite conventions.
- Verify that later experiments have not superseded this dated snapshot.
- Confirm the original author list and any course-specific submission requirements.
- Do not infer that successful engineering smokes establish model accuracy.

## Rebuild

From this directory, with a LaTeX distribution:

```sh
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Copy the resulting PDF to the output location after visual inspection. Generated
LaTeX auxiliaries need not be committed. No raw ECG or model/prediction artifacts
are part of this report.
