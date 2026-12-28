# Claude Handoff Package: Academic PBL-III PowerPoint

## Project title

**Glacier Growth Monitoring and Risk Prediction Using Segment Anything Model (SAM) and Hybrid Ensemble Learning**

This is source material and design direction for Claude. It is not the final PowerPoint. The final deck must contain **exactly 10 slides**, including the title slide.

## Audience and presentation objective

Audience: academic faculty, project evaluators, and a technical viva panel.

Objective: explain the research problem, show the leakage-controlled design, present the SAM and ensemble evidence, and close with defensible conclusions and limitations. The deck should feel like an academic results presentation, not a product pitch.

## Non-negotiable scientific framing

The work has two complementary but experimentally separate tracks:

1. A causal WGMS tabular pipeline for front-variation regression, 3-class motion classification, retreat-severity proxy evaluation, exploratory event prediction, and unseen-glacier validation.
2. A separate SAM ViT-B satellite benchmark for glacier segmentation and morphology extraction.

The four SAM masks are **not directly fed into the reported 45,088-row tabular ensemble metrics**. State this on Slide 5 and again in the closing slide notes.

## Verified headline evidence

- Enriched modelling table: **45,088 observations, 2,482 glaciers, 41 countries, 73 columns**.
- Temporal split: **36,142 train** with end year < 2003, **1,937 validation** in 2003–2006, **7,009 test** in 2007–2025.
- Causal morphology rule: `state_year ≤ begin_year`; executed notebook audit: **0 future-linkage rows**.
- Test causal morphology coverage: **5,944 / 7,009 = 84.8%**.
- SAM four-scene mean: unprompted **IoU 0.153, Dice 0.245**; prompted **IoU 0.579, Dice 0.727**.
- SAM CPU runtime reported by the project: approximately **65.5 s/image unprompted** and **32.4 s/image prompted**.
- Full-test regression: F_ALL XGBoost / hybrid **MAE 19.806 m/yr**, **MedAE 7.439 m/yr**, **RMSE 66.235 m/yr**, **R² 0.0337**.
- Best full-test regression MedAE: F_ALL VotingRegressor **7.259 m/yr**.
- Morphology-complete subset: F3 XGBoost / hybrid **MAE 18.600 m/yr**; F3 VotingRegressor **MedAE 6.991 m/yr**.
- Full-test 3-class motion: F_ALL Random Forest **Macro-F1 0.493**, balanced accuracy **0.482**, accuracy **0.879**.
- Best reported probability ranking: F_ALL soft voting **OvR ROC-AUC 0.772**.
- Test class imbalance: approximately **90.7% retreat, 5.0% advance, 4.2% stationary**.
- Retreat-severity proxy: train-only threshold **−23.02 m/yr**; F_ALL Random Forest **Macro-F1 0.508**, **ROC-AUC 0.756**, severe-retreat F1 **0.590**.
- Exploratory documented-event task: **95 positive test intervals, 1.36%**; F3 Random Forest **ROC-AUC 0.802**.
- Mean feature-importance share: **F1 56.6%, F2 28.5%, F3 14.9%**.
- Unseen-glacier GroupKFold: Static F3 XGBoost **MAE 16.720 ± 0.987 m/yr** and **Macro-F1 0.509 ± 0.009**.

## Exact 10-slide plan

### Slide 1 — Title

**Slide title:** Glacier Growth Monitoring and Risk Prediction

**Subtitle:** Segment Anything Model and Hybrid Ensemble Learning

**Footer:** Computer Science Project-Based Learning III | Technical implementation and evaluation

**Visual:** Full-bleed `data/pbl3_sam_workspace/outputs/hero_glacier_banner.png` with a dark navy overlay. Keep this slide minimal.

**Speaker notes:** “This presentation focuses on the PBL-III implementation: causal dataset construction, prompted SAM segmentation, hybrid ensembles, and validation on future and unseen-glacier data.”

**Source note:** `data/pbl3_sam_workspace/outputs/hero_glacier_banner.png`; project title from `PBL3_Technical_Report_and_Handoff.md`.

### Slide 2 — PBL-III implementation scope

**Slide title:** PBL-III implements two technical capabilities

**Exact body copy:**

“PBL-III implements:

1. A causal feature pipeline for glacier front-rate regression and 3-class motion classification.
2. A prompted SAM pipeline for glacier mask quality and morphology extraction.
3. Evaluation protocols for future-time prediction, risk proxies, and unseen-glacier transfer.”

Small concluding line: “The current implementation keeps the vision benchmark and tabular ensemble experiments experimentally separate.”

**Visual:** Use `presentation_assets/fig_p3_architecture_pipeline.png` or a clean split composition showing the SAM branch and the WGMS ensemble branch.

**Speaker notes:** Name the implementation files verbally: `build_pbl3_dataset.py`, `run_pbl3_sam_pipeline.py`, and `run_pbl3_ensembles.py`. Explain why accuracy alone is insufficient: retreat dominates the data, so balanced accuracy, Macro-F1, and ROC-AUC are required.

**Source note:** `results/pbl3_multimodal_modelling_table.csv`; `PBL3_Technical_Report_and_Handoff.md`, Sections 1–2.

### Slide 3 — Dataset construction and validation design

**Slide title:** The implementation builds a causal 73-column modelling table

**Exact body copy:**

Main statistic: **45,088 observations | 2,482 glaciers | 41 countries | 73 columns**

Source linkage line: `modelling_table.csv + state.csv + glacier.csv + mass_balance.csv + event.csv`

Table or timeline:

| Split | Rule | Rows |
|---|---|---:|
| Train | end year < 2003 | 36,142 |
| Validation | 2003–2006 | 1,937 |
| Test | 2007–2025 | 7,009 |

Bottom note: “Model selection uses validation years. The test period remains held out.”

**Visual:** Use `figures/fig9_split_design.png` if legible. Otherwise create an editable three-segment timeline with the exact values above.

**Speaker notes:** Explain the implementation order: load the WGMS modelling table, attach causal state and glacier geometry, attach causal mass-balance and event indicators, then create split labels before training. Define the target units: front-variation rate in m/yr and motion class derived from the rate. Mention that annual mass balance remains a separate physical quantity.

**Source note:** `results/pbl3_multimodal_modelling_table.csv`; `scripts/build_pbl3_dataset.py`.

### Slide 4 — Causal feature engineering

**Slide title:** Causal linkage blocks future information

**Exact body copy:**

Use four short labels in a left-to-right flow:

1. **F1:** spatio-temporal lags, period, geography
2. **F2:** train-only K-Means and forward-only HMM filtering
3. **F3:** morphology, topography, and area change
4. **F_ALL:** combined feature set with train-median imputation

Large audit callout: **0 rows with `state_year > begin_year`**

Small line: “Morphology coverage in the test split: 5,944 / 7,009 = 84.8%.”

**Visual:** Use `figures/fig24_pbl3_morphological_feature_distributions.png` on the right or lower half. Include the causal condition visibly: `state_year ≤ begin_year`.

**Speaker notes:** Explain why full-sequence Viterbi is excluded from predictive features. PBL-III uses forward-only HMM filtering probabilities so that future observations do not enter the current prediction.

**Source note:** `scripts/build_pbl3_dataset.py`; executed checks in `notebooks/Glacier_PBL_Unit3_SAM_Hybrid_Ensemble.ipynb`.

### Slide 5 — PBL-III implementation pipeline

**Slide title:** Three scripts implement the PBL-III workflow

**Exact body copy:**

**1. Dataset builder: `scripts/build_pbl3_dataset.py`**

`WGMS tables → causal merges → F1/F2/F3/F_ALL → modelling table`

**2. SAM runner: `scripts/run_pbl3_sam_pipeline.py`**

`4 satellite scenes → unprompted/prompted SAM → IoU/Dice → geometry descriptors`

**3. Ensemble runner: `scripts/run_pbl3_ensembles.py`**

`modelling table → signed-log regression and soft-voting classification → test, risk, and GroupKFold results`

Large disclosure: **The SAM benchmark is currently separate from the tabular ensemble metrics.**

**Visual:** Use `presentation_assets/fig_p3_architecture_pipeline.png` as the main visual, with the three script names as editable labels.

**Speaker notes:** This is the implementation map. The SAM experiment demonstrates the vision component and produces interpretable geometry, while the tabular results use causal WGMS morphology/topography. Do not present the current system as an end-to-end fused model.

**Source note:** `presentation_assets/fig_p3_architecture_pipeline.png`; `PBL3_Technical_Report_and_Handoff.md`, Sections 2–3.

### Slide 6 — SAM benchmark

**Slide title:** Prompting improves SAM glacier segmentation

**Exact body copy:**

Four benchmark glaciers:

- Rhonegletscher, Switzerland, 6.56 m/px
- Grosser Aletschgletscher, Switzerland, 13.17 m/px
- Athabasca Glacier, Canada, 5.86 m/px
- Pasterze Glacier, Austria, 6.51 m/px

Metric comparison:

| Method | Mean IoU | Mean Dice | CPU time/image |
|---|---:|---:|---:|
| Unprompted grid | 0.153 | 0.245 | 65.5 s |
| Box + foreground/background prompts | 0.579 | 0.727 | 32.4 s |

**Visual:** Use `figures/fig23_sam_glacier_segmentation_comparison.png` full width or as the dominant right-side image.

**Speaker notes:** Explain that unprompted masks often select shadows, bedrock, or fragmented ice. Domain prompts provide spatial context and produce coherent glacier ROIs.

**Source note:** `results/pbl3_sam_segmentation_evaluation.csv`; `scripts/run_pbl3_sam_pipeline.py`; Figure 23.

### Slide 7 — Ensemble modelling results

**Slide title:** Signed-log ensembles reduce front-rate error

**Exact body copy:**

Target transform: `z = sign(y) × ln(1 + |y|)`

Results on the held-out test set, N = 7,009:

| Model | MAE m/yr | MedAE m/yr | R² |
|---|---:|---:|---:|
| PBL-I Linear SVR | 20.555 | 7.773 | 0.0249 |
| F_ALL XGBoost / hybrid | **19.806** | 7.439 | 0.0337 |
| F_ALL VotingRegressor | 20.427 | **7.259** | 0.0017 |

Callout: **Morphology-complete F3 subset: MAE 18.600 m/yr; MedAE 6.991 m/yr.**

**Visual:** Use `figures/fig25_pbl3_regression_ensemble_comparison.png`.

**Speaker notes:** The target spans approximately −1,735 to +1,465 m/yr with heavy tails. Signed-log modelling reduces the influence of extreme surge and calving observations. Keep the low R² visible: the model improves absolute error while extreme variance remains difficult to explain.

**Source note:** `results/pbl3_regression_ensemble_comparison.csv`; Figure 25.

### Slide 8 — Motion, severity, and event results

**Slide title:** Class-aware metrics show where ensembles help

**Exact body copy:**

Test distribution: **90.7% retreat | 5.0% advance | 4.2% stationary**

| Model | Macro-F1 | Balanced accuracy | OvR ROC-AUC |
|---|---:|---:|---:|
| PBL-I Logistic, F1 | 0.431 | 0.456 | 0.658 |
| F_ALL Random Forest | **0.493** | **0.482** | 0.766 |
| F_ALL soft voting | 0.474 | 0.444 | **0.772** |
| F_ALL calibrated hybrid | 0.488 | 0.466 | **0.772** |

Lower section, smaller text:

- Train-only severe-retreat proxy threshold: **−23.02 m/yr**
- F_ALL RF severity proxy: **Macro-F1 0.508, ROC-AUC 0.756**
- Documented-event task: **95 positive test intervals, 1.36%**, exploratory only

**Visual:** Use `figures/fig26_pbl3_classification_soft_voting_analysis.png`.

**Speaker notes:** Explain the metric tradeoff. Random Forest has the best Macro-F1, while soft voting has the best probability-ranking score. Do not call the documented-event model a GLOF predictor. The severity threshold is a train-derived proxy, not a physical hazard threshold.

**Source note:** `results/pbl3_classification_motion_comparison.csv`; `results/pbl3_risk_and_severity_evaluation.csv`; Figure 26.

### Slide 9 — Feature importance and unseen-glacier transfer

**Slide title:** Morphology matters most when history is unavailable

**Exact body copy:**

Mean feature-importance share:

- **F1 history and geography: 56.6%**
- **F2 causal cluster and HMM features: 28.5%**
- **F3 morphology and topography: 14.9%**

5-fold glacier-grouped validation without lagged history:

- Static F1 Logistic Macro-F1: **0.318 ± 0.013**
- Static F3 XGBoost Macro-F1: **0.509 ± 0.009**
- Static F3 XGBoost MAE: **16.720 ± 0.987 m/yr**

**Visual:** Use `figures/fig27_pbl3_feature_ablation_and_importance.png` as the upper visual and `figures/fig28_pbl3_unseen_glacier_grouped_cv.png` as the lower or right visual. If space is tight, prioritize Figure 28 and put the modality percentages beside it.

**Speaker notes:** History dominates when available. Morphology provides transferable structure for a glacier the model has never seen. GroupKFold holds out whole glaciers, so this is a spatial transfer test rather than a random row split.

**Source note:** `results/pbl3_feature_ablation_and_importance.csv`; `results/pbl3_grouped_cv_unseen_glaciers.csv`; Figures 27–28.

### Slide 10 — PBL-III conclusions and next implementation step

**Slide title:** PBL-III delivers a validated research prototype

**Exact body copy:**

**Implemented and evaluated**

- Causal multi-table dataset construction with temporal leakage checks.
- Prompted and unprompted SAM ViT-B execution on four real satellite scenes.
- Signed-log regression, soft-voting classification, severity proxies, and GroupKFold transfer evaluation.

**Evidence-backed findings**

- Prompted SAM is substantially stronger than unprompted grid masks on the four-scene RGB benchmark.
- F_ALL regression and classification improve robust metrics over the earlier baselines.
- Causal morphology improves transfer to unseen glaciers.

**Implementation boundaries**

- SAM evaluation covers four scenes, not the full DL4GAM-scale collection.
- SAM and tabular prediction are not yet fused end to end.
- RGB ambiguity remains important for debris-covered ice.
- Event labels are sparse and exploratory.
- Extreme front-rate outliers keep R² low.

Closing sentence: “PBL-III implements a defensible path from causal data construction and satellite segmentation to glacier prediction, while keeping the current evidence boundaries explicit.”

**Visual:** Use `presentation_assets/fig_p3_architecture_pipeline.png` as a small implementation recap, or use a clean text-led conclusion with a narrow glacier image strip. Do not make PBL-I/PBL-II progress the visual focus.

**Speaker notes:** Reiterate that the current system is a research prototype for monitoring support, not an operational early-warning service. The next implementation step is to evaluate SAM at larger scale and fuse refreshed SAM geometry with the causal tabular pipeline under the same temporal audit. Invite questions about causal validation, SAM prompting, class imbalance, and unseen-glacier generalization.

**Source note:** `PBL3_Technical_Report_and_Handoff.md`; `presentation_assets/fig_p3_pbl1_to_pbl3_gains.png`.

## Design instructions

- Use a 16:9 academic layout with deep navy, ice blue, teal, muted gold, and rust only for caveats or risk.
- Use one dominant composition per slide. Avoid repeated dashboard cards and dense UI panels.
- Use at least 42 pt for the title slide, 32 pt for slide titles, and approximately 17–22 pt for body text.
- Prefer the supplied figures over redrawing charts. If a chart is recreated, keep axes, units, metric direction, and labels identical to the CSV evidence.
- Use plain, direct slide titles. Avoid slogans and unsupported claims.
- Put the exact source path in a small footer on every evidence slide.
- Do not use “real-time,” “operational,” “GLOF predictor,” or “end-to-end SAM ensemble” for the current work.
- Use “exploratory documented-event indicator” and “train-derived retreat-severity proxy.”

## Required final deck checks

- Exactly **10 slides**, numbered 1 through 10.
- Slide 5 visibly states that SAM masks are not directly used in tabular ensemble metrics.
- All test metrics identify the test period 2007–2025 and N = 7,009 where relevant.
- MAE, MedAE, RMSE, R², IoU, Dice, Macro-F1, balanced accuracy, and ROC-AUC retain their units or definitions.
- No slide claims full-scale DL4GAM validation.
- No slide calls the event model a GLOF predictor.
- The final slide includes both achievements and limitations.
- Figures are readable at presentation distance and are not stretched.

