# Shifts Happen V17 — preliminary audit register (read-only)

## Scope and identity

Audited PDF: corrected 48-page `Shifts Happen Handoff_v17.pdf`, SHA-256 `f47ff420898cc0d2e41b125cdb171e042250cc34dd30e318634127b90505edc9`. The PDF in the GitHub import archive has the same digest. All 48 pages were rendered and visually surveyed; page text was extracted for searching and targeted close reading. The present register is a first-pass issue list, NOT a completed sentence-by-sentence certification. No report, LaTeX, frozen data, code, or GitHub files were edited. Page references below are physical PDF pages, not printed numbering.

Evidence inspected: GitHub frozen scientific commit `73a98b52d4013ce0c06640b3518286d003236348` (methodology, preprocessing, loader, model definitions, label map, XGBoost features/estimator settings, production learning rates); extension commit `4d64b1cdd2910f1da7f99a583e31c8d15929b2ac` (model feature interface); `Shift_Happens_Research_Results.zip` (58 saved model result tables, old bootstrap table, augmentation aliases, aggregate tables); V15 completion evidence as previously reported, with CPU A's four recovery passes supplied in console logs but not yet re-collected. Citation metadata spot checks: PhysioNet Challenge 2021 version 1.0.3, official Challenge papers index, Oh et al. PMLR 174. Original full manuscript LaTeX is unavailable. The report is not assumed correct merely because prior workers passed.

## High-priority issue register

| ID | PDF page(s) | Type | Text or claim to audit | Finding and evidence | Later disposition (not applied) |
|---|---|---|---|---|---|
| A01 | 2, 11 | Confirmed factual contradiction | p. 11: “resamples to 500 Hz as required by the frozen pipeline” | `src/data/preprocessing.py`, `preprocess()` rejects `fs != config['sample_rate_hz']`; no resampling. It rejects lengths exceeding configured 5000 samples. p. 2 correctly says no silent resampling. | Correct and consolidate preprocessing once. |
| A02 | 2, 12 | Overbroad grouping claim | p. 2: “the same patient or duplicate signal cannot cross train/validation boundaries” | Known patient identifiers/exact waveform hashes define groups; the later caveat on p. 12 is important. Other cohorts lack reliable patient IDs. Cannot guarantee unseen repeat patients were separated. | Limit guarantee to frozen known groups. |
| A03 | 11, 34 | Technical imprecision | “four independent diagnosis scores”; “four independent label probabilities” | Coordinatewise sigmoid and BCE do not imply statistically independent labels or model outputs; shared backbone, co-occurrence, harmonized NSR constraints. | Use four non-mutually-exclusive binary targets and separate sigmoid scores. |
| A04 | 12, 23 | Version attribution | `forward_features` described alongside original CNN | Frozen 73a98b5 CNN/Transformer only expose `forward`; extension 4d64b1c adds `forward_features` to both. | Attribute extraction API to extension implementation, not original training code. |
| A05 | 4, 10, 27 | Interpretation risk | Source score differences framed as measuring domain shift; p. 10 claims rotation distinguishes two illustrative failure modes | Each held-out rotation has a different model/development mixture and different cohort. Across-rotation test scores alone are not a matched in-domain vs out-of-domain transfer penalty, nor a causal shift estimate. p. 4 caveat is partly correct. | Describe held-out performance heterogeneity; clearly separate any matched comparison from illustrative prose. |
| A06 | 1, 7, 22, 24, 39–40 | Scope/chronology | p. 22: “Every tested two-lead input is the official I/II subset” | True only for frozen core; I/V2 and II/V2 extension tests documented elsewhere in same V17. | Explicitly scope claim to core experiment. |
| A07 | 6, 9, 16–18, 22, 24, 41–43 | Confirmed stale contradiction | p. 22: “Mild waveform augmentation is still running and the fourteen available clean-test effects are mixed.” | V17 already contains 18 evaluated directories, 16 logical configurations, and 14 unambiguous matched corruption pairs; V15 CPU analyses were later completed/recovered. | Remove obsolete timeline; use one current evidence cutoff. |
| A08 | 10, 30, 41–42 | Provenance/denominator | 9/16 positive, mean −0.000314 clean two-lead augmentation change | Recomputed from all 18 saved tables: 14 unambiguous identities mean −0.00216871 (8/14 positive); all four choices for the two unresolved Chapman aliases give 16-identity means −0.000313626, −0.000288053, −0.001437230, −0.001411657 (9/16 positive each). The reported value is one provisional alias selection, not the uniquely established 16-run result. p. 42 correctly discloses provisional rule. | Use unambiguous primary set and separate alias sensitivity until provenance adjudicated. |
| A09 | 16, 41–42 | Mixing denominators | 16 logical identities vs 17 physical checkpoint CIs | Point estimates choose a provisional alias; CI counts include aliases and omit structured Ningbo Transformer at V17 cutoff. Those are not the same estimand or population. | Separate tables/denominators; include later Ningbo analyses after audit. |
| A10 | 6, 42–43 | Causal interpretation | Augmentation robustness effect | Original vs augmented model code commits and worker counts differ; single matched training seed and mild fixed perturbations. The report correctly notes this in places; headlines must not lose it. | Keep association, not controlled causal estimate. Use same-backend clean comparator and matched perturbation draws. |
| A11 | 1, 7–10, 30–31, 39–46 | Stale, not original fabrication | Unseen/corruption intervals and full neural probes “outstanding” | Accurate for V17's early evidence cutoff, no longer current. V15 export reported 442/451 PASS; CPU A recovery logs report all four passed. CPU B recovery pending. | Later update only after collection and independent verification. |
| A12 | 16–18, 30, 33–35, 45–48 | Evidence scope | “complete”, “verified”, “reproduced” used repeatedly for different stages | Historical 7,000 rows, current 58 evaluated run directories, metadata-only large chunk inventory, and actual numerical recomputation are distinct. p. 34 makes some distinctions but the report scatters them. | Specify evidence type and cutoff; do not equate metadata verification with independently re-running all models. |
| A13 | 17–18 | Statistical interpretation | Normal-approximation p-values from delta/bootstrap SE; Holm/BH | Report labels exploratory, not preregistered. Correlated contrasts and fixed-model uncertainty mean adjusted counts do not establish independent replication or new-source inference. | Keep actual intervals and effect sizes; optional multiplicity sensitivity only if necessary. |
| A14 | 4, 14, 16, 35–37 | Verified core; preserve | All 20 two-lead macro-AUROC gains positive, all nominal 95% CIs above zero, mean +.1379 | Directly matched archived `bootstrap_all_metrics.csv` to 40 production/replication `results.csv` tables; 7,000 result rows, 100 strategy macro-AUROC reference matches, max discrepancy 0; two-lead mean .137884, range .011834–.307369. 12-lead mean .006260, 11 positive CIs, 7 negative. | Retain with exact population and interval scope. |
| A15 | 1–3, 11–13, 33–35 | Verified design; preserve | 75,653 records; named masks, label map, architecture, learning rates | Frozen label map confirms four source counts and label support; minimum actual positive support 636 (100 was eligibility minimum). Frozen methodology and model implementations confirm five named masks, standard/structured rules, validation objective, architecture and pilot LR table. | Keep once; explicit cohort definition and limited patient identity. |
| A16 | 20–21 | Verified recipe; check all scores | 120 features, 20 lead-specific XGBoost fits, four binary models per fit | Frozen `features.py` and `xgboost_baseline.py` confirm ten features per lead, 100 estimators, depth 3, LR .05, hist, no source ID inputs. Need numerical ranking/importance audit from primary baseline artifacts. | Keep a compact fair baseline comparison; no causal architecture claims. |
| A17 | 1–2, 31–32 | Reference metadata | Nejedly et al. author order | Official Challenge index lists Petr Nejedly, Adam Ivora, Ivo Viscor, Zuzana Koscova, Radovan Smisek, Pavel Jurak, Filip Plesinger; report rearranges Smisek/Viscor/Koscova. Other selected titles exist. | Verify publisher record and every citation's exact attribution; no unsupported novelty claim. |
| A18 | 1–2 | Literature claim | Challenge source-vs-lead difference and diagnosis-specific behavior attributed to Reyna 2021; related methods descriptions | Challenge conference paper exists, official v1.0.3 lead masks agree; exact wording and result/metric context still need primary-source claim verification. Distinguish original Challenge score from our four-label macro AUROC. | Check claim-level support, not just DOI existence. |
| A19 | 26 | Remove non-scientific material | Section 16.2 “The Huang Affair”; NVIDIA speculation, location, Megaspeed/Megaslow joke | Irrelevant to scientific conclusions. Report explicitly disclaims causal evidence; not a proven GPU shortage cause. | Remove entire section from scientific handoff; keep only reproducibility essentials. |
| A20 | 29–30 | Remove non-scientific material | Q&A and “metaphysical certainty” | Presenter rehearsal and rhetorical filler; no scientific result. | Remove from manuscript. |
| A21 | 27–28 | Remove/verify | Course lecture mapping and oral presentation scripts | Course schedule is not evidence of actual lectures or experiment results. Not necessary unless course staff explicitly require a mapping. | Move separate from research manuscript or remove. |
| A22 | 1–48 | Structural | Repeated abstracts, research questions, methods, results, conclusion, incident tables and old figures | Core pages 1–9 followed by repeated paper-like sections 10–32 and cumulative appendix 33–48; some contradictory snapshots. 26,112 extracted words/tokens separated by whitespace (includes table/figure labels). | Later create coherent ≤10-page report, figures-only appendix if justified. |
| A23 | 1, 8, 10, 17–18 | Layout/readability | Text patches, interrupted sentences, clipped chart labels | Contact-sheet review and extracted page 17–18 text reveal split sentence “For multiplicity ...” across replacement prose and next page; chart extraction truncates AUROC labels on several pages; need full-resolution figure verification. | Rebuild editable manuscript rather than patch PDF. |
| A24 | 31, 33, 45–48 | Reproducibility | Repeated claims about scripts, historical filenames, appendix source | Complete original main manuscript LaTeX is unavailable; `handoff_v17.tex` is appendix source. Paths from old evidence archives may not match permanent GitHub `results/` layout. | Verify every retained path and compilation from complete new source. |

## Page-level first-pass coverage ledger

These entries indicate what was surveyed and what remains to be checked. They do not certify every sentence.

| Page | Section/content | Audit focus / status |
|---:|---|---|
| 1 | Abstract, introduction, literature | Core numerical claim supported; outdated results and excessive operational counts; verify literature claims. |
| 2 | Literature, cohort, preprocessing, models | A01/A02/A04; verify exact attribution and avoid overstated patient grouping. |
| 3 | Counts, LRs, training and progress | Frozen label map/LR/protocol agree; remove duplicate history. |
| 4 | Primary results, shift, limitations | Core two-lead contrasts match; cross-rotation interpretation A05. |
| 5 | Figure 1, Table 3, pilot | Recompute plotted series and table; move obsolete pilot if not needed. |
| 6 | Diagnosis plot, PTB-XL augmentation | Four PTB-XL deltas available; replace superseded partial snapshot; causal caveat. |
| 7 | RQ framework and plans | Stale plans; preserve correct probe leakage/source-identifiability caveats. |
| 8 | Prioritized work plan | Operational workflow, not final scientific result; remove duplicate instructions. |
| 9 | Team handoff, poster, budget | Old resource allocation and future tasks; not report body. |
| 10 | Work inventory, one-minute summary, ECG problem | Old status; illustrative shift example not measured comparison. |
| 11 | Split table, label and waveform | A01/A03; validate exact negative label interpretation, cohort sizes. |
| 12 | Prevalence, leakage, loss, CNN | Frozen code and labels checked; A04; keep CNN padding caveat. |
| 13 | Transformer, masks, hyperparameters | Frozen implementation/methodology checked; remove repeated detail. |
| 14 | Metrics, bootstrap, repeated core results | Core bootstrap numbers supported; maintain conditional scope. |
| 15 | Replication and lead degradation figures, pilot | Verify figure input/direction; redundant Fig 5/6 vs later plots. |
| 16 | Augmentation table and official-mask bootstrap | A08/A09; 20/20 low-lead CIs supported. |
| 17 | Old 14-run plot and Table 10 | Table 10 counts/means match archive; stale plot; split sentence. |
| 18 | Old heatmap, multiplicity, calibration | A13; verify calibration/threshold arithmetic and figure values. |
| 19 | Forest plot and error overlap | Two-lead CI counts supported; verify exact figure intervals and disagreement. |
| 20 | XGBoost baseline | Recipe checked; verify all baseline scores/importance; avoid causal conclusions. |
| 21 | Architecture plot, XGBoost importance | Verify grouping and gain importances; avoid physiological attribution. |
| 22 | Lead degradation, seed consistency, RQs | A06/A07 explicit contradictions; verify seed-direction counts and plot signs. |
| 23 | Calibration and threshold plots, TA account, probe design | A04; retain team feedback as interpretation only; check numbers. |
| 24 | Proposed alternate masks, perturbation protocol, repository | Stale plan; check exact perturbation probabilities/order from config/trainer. |
| 25 | Model comparison plot, team and code history | Baseline comparison not compute-matched; remove personnel history. |
| 26 | CI, GCS, Huang affair | A19; remove anecdote and speculation; confirm only necessary provenance. |
| 27 | Course connections and ethical framing | A21; no current-course emphasis claim without source. |
| 28 | Course table, poster and pitch | A21; remove rehearsal; no generic tutorial material. |
| 29 | Project decisions, Q&A | A20; remove duplicate prose and unverifiable attribution. |
| 30 | Q&A, poster figures, source paths | A11/A20; update outstanding counts after verified recovery. |
| 31 | Source paths, remaining work, references | A11/A17/A24; current GitHub layout differs from historical package. |
| 32 | References | Verify complete bibliography, titles, author order, publication details, claim support. |
| 33 | Appendix summary and cohort | A11/A22; repeat of main abstract/methods; freeze evidence cutoff. |
| 34 | Masks and integrity tables | A03/A12; distinguish old 60-table audit from current 58 deep model directories. |
| 35 | Core macro summary | Source-balanced seed-42 summary useful; independent table checks needed for every metric. |
| 36 | Official bootstrap and architecture | A14; verify all model-family summary values, not only selected ones. |
| 37 | Diagnosis and direct robustness interaction | Verify per-label signs and all four-way interval counts; avoid generalizing every label. |
| 38 | Transition, baseline, calibration | Retain threshold-policy and Brier/ECE caveats; check exact values. |
| 39 | F1/disagreement and unseen masks | A11; GPU-only 100 vs combined 104 denominators; verify all metrics and mask matching. |
| 40 | Unseen diagnoses and source probes | Stale four-probe snapshot; compare V15 controls and backend conditions later. |
| 41 | Embeddings, clean augmentation | A08/A09/A11; alias-inclusive point estimates vs physical checkpoint intervals. |
| 42 | Alias reconciliation and pilot | A08/A09; marker != verified payload. Keep provenance only once. |
| 43 | Pilot and full-cohort corruption | A10/A11; verify protocol and interactions against V15 results; pilot not confirmatory. |
| 44 | Execution history, acceptance gates | Operational record, not a new experiment. Remove from main report. |
| 45 | Handoff checklist, claims, second abstract | A11/A22/A24; old rounding audit not complete factual audit. |
| 46 | Evidence map and reproduction | Verify every retained path and script; old artifact names. |
| 47 | Robustness interaction plot and recovery status | Keep one validated figure if needed; remove old worker counts. |
| 48 | Incident ledger | Move out of scientific report; keep operational runbook separately if useful. |

## Recomputed checkpoints (not a fresh model inference audit)

- 58 saved deep-model tables, 10,150 metric rows (40 original/replication tables, 7,000 rows; 18 augmented directories, 3,150 rows).
- 3,600 rows in archived original bootstrap summary table, 100 macro-AUROC strategy rows cross-keyed by architecture, strategy, held-out dataset, seed and lead count against frozen saved results; reference scores agree exactly at CSV precision. Candidate rows likewise join one-to-one; this is not a new calculation from raw predictions.
- Two-lead mean delta +0.137884, min +0.011834, max +0.307369; 20/20 intervals above zero. At three leads mean +0.087224 (20/20 positive intervals), at four +0.084891 (20/20), six +0.080066 (18 positive, 1 negative), twelve +0.006260 (11 positive, 7 negative). All are descriptive averages across available pairs, not equally weighted population effects.
- Clean augmentation unambiguous subset and all four Chapman alias choices recomputed directly from saved aggregate result CSVs (see A08).

## Remaining audit work before any rewrite

1. Atomic claim register: every retained sentence, equation, table cell, figure value/caption, citation and interpretation checked against exact primary artifact or source, with scope and pass/fail/review designation. Distinguish factual errors, imprecision, stale information, unsupported causal claims and style issues.
2. Independently reconcile all V15 records and CPU A/B recovery; do not update the report with uncollected results or choose ambiguous checkpoints using test performance.
3. Verify all historical baseline metrics, diagnosis-level comparisons, calibration, threshold analyses, direct interactions, source probes and perturbation settings. Binary files are not all present locally; distinguish earlier verified logs and inventories from independent numerical verification now.
4. Check all bibliography claims against original papers. Official Challenge papers index: https://moody-challenge.physionet.org/2021/papers/ ; dataset version: https://physionet.org/content/challenge-2021/1.0.3/ ; Oh et al.: https://proceedings.mlr.press/v174/oh22a.html . Conference PDF text retrieved; screenshot fetch failed, so do not claim full visual paper review.
5. Later, only after authorization to edit: one coherent ICML report of at most ten main pages (conservatively include references in that limit unless user says otherwise), optional necessary figure appendix; fully editable LaTeX, same approved style and author order, concise evidence-linked sections. No revisions applied in this pass.
