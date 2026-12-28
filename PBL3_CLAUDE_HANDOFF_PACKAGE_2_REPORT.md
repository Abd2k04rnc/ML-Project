# Claude Handoff Package 2: PBL-III Project Report Source Package

## Project

**Glacier Growth Monitoring and Risk Prediction Using Segment Anything Model (SAM) and Hybrid Ensemble Learning**

This package is a report-writing handoff for Claude. It contains the report logic, evidence, tables, figure assignments, implementation details, reproducibility instructions, and limitations. It is not the final report.

## 1. Report thesis

PBL-III develops and evaluates a leakage-controlled glacier-monitoring pipeline that joins causal WGMS tabular features with an independent SAM ViT-B segmentation benchmark. The tabular pipeline improves front-variation and 3-class motion prediction over PBL-I baselines, while morphology improves transfer to completely unseen glaciers. The SAM benchmark demonstrates that domain prompts are necessary for coherent glacier masks in RGB satellite imagery. The project deliberately keeps the SAM benchmark and the 45,088-row tabular ensemble experiments separate, which makes the conclusions narrower but scientifically defensible.

## 2. Recommended report structure

### Abstract

Write a 150–220 word abstract using this order:

1. Problem: glacier terminus change is difficult to monitor across heterogeneous glaciers and observation intervals.
2. Data: 45,088 WGMS observations, 2,482 glaciers, 41 countries, plus four real satellite benchmark scenes.
3. Method: causal F1/F2/F3/F_ALL feature sets, signed-log regression ensembles, soft-voting classification, and prompted/unprompted SAM ViT-B.
4. Validation: train <2003, validation 2003–2006, test 2007–2025, plus 5-fold glacier-grouped validation.
5. Results: prompted SAM mean IoU 0.579 vs 0.153 unprompted; F_ALL regression MAE 19.806 m/yr; F_ALL RF Macro-F1 0.493; unseen-glacier F3 XGBoost Macro-F1 0.509.
6. Boundary: the four SAM masks are not directly fused into the tabular model, and event prediction remains exploratory.

### 1. Introduction

Motivate three linked needs: extracting glacier geometry from imagery, forecasting front-variation rate, and distinguishing retreat from stationary or advance motion under severe imbalance. Introduce the PBL lineage rather than presenting PBL-III as a standalone system.

Suggested research questions:

- RQ1: Does domain prompting improve SAM glacier segmentation over unprompted grid mask generation on real satellite scenes?
- RQ2: Do causal sequential and morphology/topography features improve front-rate regression and motion classification over PBL-I baselines?
- RQ3: Does morphology improve generalization to glaciers excluded from training?
- RQ4: Can retreat severity and documented event intervals be evaluated without inventing unsupported physical hazard labels?

### 2. Related work and positioning

Keep this section grounded in the project’s two cited SAM comparison protocols:

- The unprompted automatic-mask baseline associated with Shankar et al. (2023) in the project notes.
- The box/point-prompted predictor protocol associated with Aria et al. (2024) in the project notes.

Do not fabricate bibliographic details. Claude should use the exact references already present in the project’s report/notebook or ask the project owner to supply complete citation metadata before final submission.

Positioning statement: this work is not a new SAM architecture. Its contribution is the integration and evaluation discipline around causal glacier features, ensemble ablation, unseen-glacier validation, and a transparent prompted-SAM benchmark.

### 3. Data and preprocessing

#### 3.1 WGMS front-variation table

The base modelling table is `results/modelling_table.csv`, carried into `results/pbl3_multimodal_modelling_table.csv`. The target is `rate`, annualized front variation in m/yr. Negative values represent retreat under the project convention. The classification target is `motion` with classes `retreat`, `stationary`, and `advance`.

The enriched table has **45,088 rows × 73 columns**, covering **2,482 glaciers and 41 countries**.

#### 3.2 Auxiliary sources

- `data/state.csv`: area, length, and elevation observations used for causal morphology.
- `data/glacier.csv`: glacier-level topographic and geographic context.
- `data/mass_balance.csv`: annual balance, ELA, and AAR features. These are kept physically separate from front-variation rate.
- `data/event.csv`: documented event records linked to intervals for a separate exploratory binary indicator.
- `data/change_band.csv`: excluded because it references `change_id` while the timestamp-bearing parent table is absent. Attaching it would break temporal causality.

#### 3.3 Temporal split

Use exactly:

| Split | Rule | Rows |
|---|---|---:|
| Train | end_year < 2003 | 36,142 |
| Validation | 2003 ≤ end_year ≤ 2006 | 1,937 |
| Test | end_year ≥ 2007 | 7,009 |

The test class distribution is approximately **90.7% retreat, 5.0% advance, and 4.2% stationary**. This is why the report must include Macro-F1, balanced accuracy, per-class scores, and ROC-AUC rather than accuracy alone.

### 4. Causal feature engineering

#### 4.1 Backward morphology linkage

`scripts/build_pbl3_dataset.py` matches the latest available state survey to each front-variation interval using a backward as-of linkage keyed by glacier and begin year. The condition is `state_year <= begin_year`. The executed notebook verifies **0 rows with `state_year > begin_year`** among causal morphology rows.

Derived geometry features include log area, log length, elevation relief, mean elevation, elongation, compactness proxy, slope proxy, state age, and causal multi-temporal area change. Test morphology coverage is **5,944 / 7,009 = 84.8%**; **57.0%** of test rows have multi-temporal area-change features.

#### 4.2 F1, F2, F3, and F_ALL

| Set | Definition | Encoded feature count in report |
|---|---|---:|
| F1 | PBL-I lags, period, coordinates, country, GTNG region | 64 |
| F2 | F1 + causal expanding history, train-only K-Means K=6, forward-only Gaussian HMM K=3 | 75 |
| F3 | F1 + causal morphology and topography | 76 |
| F_ALL | union of F1, F2, F3 with train-median imputation | 87 |

Explain the count carefully: these are encoded model features, so they need not match raw-column shorthand in the architecture graphic.

#### 4.3 Forward-only sequential features

PBL-II used retrospective Viterbi decoding for regime analysis. PBL-III does not use those full-sequence states as predictors. Instead, K-Means and a 3-state Gaussian HMM are fitted using the training period, and the model extracts forward-only filtering probabilities `P(z_t | y_1:t-1)` plus an expected rate. This prevents future observations from entering the current prediction.

### 5. SAM segmentation experiment

#### 5.1 Setup

The experiment uses the official Meta SAM ViT-B checkpoint `data/pbl3_sam_workspace/sam_vit_b_01ec64.pth` on four real 512×512 RGB satellite scenes fetched from Esri World Imagery MapServer. The scenes are:

| Glacier | Country | WGMS ID | Ground resolution |
|---|---|---:|---:|
| Rhonegletscher | Switzerland | 473 | 6.56 m/px |
| Grosser Aletschgletscher | Switzerland | 360 | 13.17 m/px |
| Athabasca Glacier | Canada | 7 | 5.86 m/px |
| Pasterze Glacier | Austria | 566 | 6.51 m/px |

Compare:

- Unprompted `SamAutomaticMaskGenerator(points_per_side=12)`.
- Prompted `SamPredictor` with a glacier ROI box and foreground/background points.

The evaluation reference is a radiometric ice ROI benchmark generated by the project pipeline. Call it a benchmark reference, not a full expert pixel annotation set, unless the project owner supplies that annotation provenance.

#### 5.2 SAM results table

| Glacier | Unprompted IoU | Unprompted Dice | Prompted IoU | Prompted Dice | Prompted ROI area km² | WGMS cumulative area change |
|---|---:|---:|---:|---:|---:|---:|
| Rhonegletscher | 0.057 | 0.108 | 0.633 | 0.775 | 4.011 | −33.36% |
| Grosser Aletsch | 0.247 | 0.396 | 0.645 | 0.784 | 26.713 | −9.66% |
| Athabasca | 0.299 | 0.461 | 0.394 | 0.566 | 2.648 | −2.07% |
| Pasterze | 0.007 | 0.014 | 0.643 | 0.783 | 3.367 | −26.76% |
| **Mean** | **0.153** | **0.245** | **0.579** | **0.727** | **9.185** | **−17.96% mean** |

The prompted result is **3.8× higher mean IoU** than the unprompted result. CPU runtime is reported as approximately **65.5 s/image unprompted** and **32.4 s/image prompted**.

#### 5.3 Interpretation and limitation

Prompting provides spatial context that suppresses high-contrast shadow and bedrock false positives. Athabasca remains weaker because debris-covered ice and bright till resemble surrounding rock in RGB. The report should recommend multi-spectral SWIR/NDSI and DEM slope or elevation-change channels for a full-scale system.

Most importantly, state explicitly: the four SAM scenes are a separate vision benchmark. Their masks do not feed the reported 45,088-row tabular ensemble metrics.

### 6. Ensemble modelling

#### 6.1 Regression

Models:

- Linear SVR baseline on signed-log target.
- Random Forest on signed-log target.
- XGBoost on signed-log target with absolute-error-oriented loss configuration.
- VotingRegressor combining RF and XGBoost.
- Validation-weighted Hybrid SVR + RF + XGBoost.

The signed-log transform is `z = sign(y) ln(1 + |y|)`. This reduces the influence of extreme rates spanning **−1,735 to +1,465 m/yr**.

#### 6.2 Regression results

| Evaluation | Model | MAE m/yr | MedAE m/yr | RMSE m/yr | R² |
|---|---|---:|---:|---:|---:|
| Full test, F1 | Linear SVR | 20.555 | 7.773 | 66.534 | 0.0249 |
| Full test, F_ALL | XGBoost | 19.806 | 7.439 | 66.235 | 0.0337 |
| Full test, F_ALL | VotingRegressor | 20.427 | **7.259** | 67.322 | 0.0017 |
| Full test, F_ALL | Hybrid | **19.806** | 7.439 | **66.235** | 0.0337 |
| Morphology subset, F1 | Linear SVR | 19.169 | 7.630 | — | — |
| Morphology subset, F3 | VotingRegressor | 19.228 | **6.991** | — | — |
| Morphology subset, F3 | XGBoost / Hybrid | **18.600** | 7.185 | — | — |

Interpretation: ensemble and signed-log gains are real but modest in MAE because the target remains heavy-tailed. The low R² is not a typo and should remain visible in the report.

#### 6.3 Classification

Models:

- Balanced Logistic Regression.
- Balanced-sub-sample Random Forest.
- Class-weighted XGBoost.
- Soft Voting RF + XGBoost.
- Calibrated Hybrid Soft Voting RF + XGBoost + Logistic Regression.

#### 6.4 Motion-class results

| Feature set | Model | Macro-F1 | Balanced accuracy | Accuracy | OvR ROC-AUC |
|---|---|---:|---:|---:|---:|
| F1 | Logistic baseline | 0.431 | 0.456 | 0.825 | 0.658 |
| F2 | Soft Voting RF + XGB | 0.481 | 0.450 | 0.896 | 0.755 |
| F3 | Calibrated Hybrid | 0.422 | 0.421 | 0.883 | 0.766 |
| F_ALL | Random Forest | **0.493** | **0.482** | 0.879 | 0.766 |
| F_ALL | Soft Voting | 0.474 | 0.444 | **0.897** | **0.772** |
| F_ALL | Calibrated Hybrid | 0.488 | 0.466 | 0.890 | **0.772** |

Explain the tradeoff: Random Forest gives the highest Macro-F1, while soft voting gives the highest probability-ranking score. These are different objectives.

### 7. Risk and documented-event evaluation

#### 7.1 Retreat-severity proxy

Avoid arbitrary physical cutoffs. Fit the 20th percentile of retreating train observations, yielding **−23.02 m/yr**, and define:

- Severe retreat proxy: ≤ −23.02 m/yr
- Moderate retreat proxy: −23.02 to −1.0 m/yr
- Stable or advance proxy: > −1.0 m/yr

Reported F_ALL results:

- Random Forest: **Macro-F1 0.508**, **ROC-AUC 0.756**, **severe-retreat F1 0.590**.
- Calibrated hybrid: **Macro-F1 0.476**, **ROC-AUC 0.757**, **severe-retreat F1 0.591**.

Call this a model-evaluation proxy, not a physical hazard label.

#### 7.2 Documented WGMS events

Link events to intervals where `begin_year <= event_year <= end_year`. There are **1,105 positive intervals overall** but only **95 positive intervals in the 7,009-row test split**, or **1.36%**. The best displayed F3 results are Random Forest **ROC-AUC 0.802**, balanced accuracy **0.640**, Macro-F1 **0.511**; Soft Voting reaches **ROC-AUC 0.781**.

Interpretation must be cautious: sparse positives, observational labels, and interval linkage make this exploratory evidence rather than a validated early-warning product.

### 8. Feature importance and ablation

Use `results/pbl3_feature_ablation_and_importance.csv` and Figure 27. Mean importance across RF/XGBoost regression and classification is approximately:

- F1 spatio-temporal / geography: **56.6%**.
- F2 causal cluster / forward-HMM: **28.5%**.
- F3 causal morphology / topography: **14.9%**.

Top individual features include `mean3_rate_slog` **13.6%**, `prev_rate_slog` **12.6%**, `begin_year` **4.3%**, and forward-HMM expected rate **2.6%**.

Interpretation: history dominates when it exists. Morphology is more valuable as a transfer feature than as the largest global importance block.

### 9. Unseen-glacier validation

Use 5-fold `GroupKFold` by `glacier_id`, removing lagged history and comparing static F1 against static F3 on morphology-complete observations.

| Task/model | Static F1 | Static F3 | Change |
|---|---:|---:|---:|
| Regression MAE, Linear SVR | 17.769 ± 1.064 | 17.496 ± 1.129 | −0.273 |
| Regression MAE, Random Forest | 17.306 ± 1.091 | 16.957 ± 1.025 | −0.349 |
| Regression MAE, XGBoost | 17.074 ± 1.068 | **16.720 ± 0.987** | −0.354 |
| Regression MAE, Hybrid | 17.202 ± 1.085 | **16.841 ± 1.055** | −0.361 |
| Classification Macro-F1, Logistic | 0.318 ± 0.013 | 0.345 ± 0.011 | +0.027 |
| Classification Macro-F1, Soft Voting | 0.486 ± 0.014 | 0.499 ± 0.009 | +0.013 |
| Classification Macro-F1, XGBoost | 0.495 ± 0.013 | **0.509 ± 0.009** | +0.014 |

The strongest narrative is that morphology helps the model describe a new glacier when it cannot rely on that glacier’s own rate history.

### 10. Reproducibility and implementation

Primary scripts:

- `scripts/build_pbl3_dataset.py`: builds the 73-column causal table.
- `scripts/run_pbl3_sam_pipeline.py`: runs the four-scene SAM comparison and writes segmentation results.
- `scripts/run_pbl3_ensembles.py`: trains/evaluates regression, classification, severity, event, and GroupKFold experiments.
- `scripts/generate_pbl3_figures.py`: generates Figures 24–28.

Primary notebook:

- `notebooks/Glacier_PBL_Unit3_SAM_Hybrid_Ensemble.ipynb`

Faculty demonstration:

- `notebooks/PBL3_Faculty_Demo.ipynb`
- `DEMO_RUNBOOK.md`
- `models/pbl3_demo_models.joblib`
- `models/pbl3_demo_confusion_matrices.json`
- `models/pbl3_demo_showcase_index.json`

Recommended demo deployment artifact:

- `simple_pbl3/models/lean_complete_F_ALL.joblib` preserves the original F_ALL predictions while reducing bundle size. The comparison report records bit-for-bit parity on all 7,009 held-out rows. This deployment optimization is separate from the research metrics and should appear in an implementation appendix, not as a new model result.

### 11. Limitations

Include these limitations explicitly:

1. The SAM benchmark contains four scenes, not the full unavailable DL4GAM Alps collection.
2. The SAM reference is a radiometric ice ROI benchmark, not a broad expert-annotated segmentation corpus unless additional provenance is supplied.
3. SAM and tabular models are not yet fused end to end.
4. RGB imagery struggles on debris-covered ice, especially Athabasca.
5. The test distribution is heavily retreat-dominated.
6. Front-rate extremes produce low R² even when MAE improves.
7. The severity threshold is a train-derived proxy, not a physical hazard threshold.
8. Documented event labels are sparse in the test split and the event task is exploratory.
9. Causal morphology coverage is incomplete, so F3 is evaluated both on the full imputed table and on the morphology-complete subset.
10. CPU SAM runtimes are measured on the project environment and should not be generalized to GPU deployment.

### 12. Discussion points

Use the following evidence-backed discussion:

- Prompting is more important than simply invoking a generic automatic mask generator when the target object has low contrast and glacier boundaries are irregular.
- The strongest tabular signal is recent front-motion history, which is physically intuitive and statistically visible in feature importance.
- F2 sequential features add meaningful context without using future information.
- Morphology has modest average importance but improves the harder spatial-transfer problem.
- Ensemble choice depends on the metric: RF leads Macro-F1, soft voting leads ROC-AUC, VotingRegressor leads MedAE, and XGBoost/hybrid leads MAE.
- The system should be described as a research prototype for monitoring support, not a production early-warning service.

### 13. Figures and captions

Use these files without redrawing them unless editability is required:

| Figure | File | Report caption focus |
|---|---|---|
| 23 | `figures/fig23_sam_glacier_segmentation_comparison.png` | Unprompted vs prompted SAM masks and geometry for four glaciers |
| 24 | `figures/fig24_pbl3_morphological_feature_distributions.png` | Causal morphology coverage, distributions, and area-change structure |
| 25 | `figures/fig25_pbl3_regression_ensemble_comparison.png` | Test MAE, MedAE, and morphology-complete subset comparison |
| 26 | `figures/fig26_pbl3_classification_soft_voting_analysis.png` | Motion Macro-F1, ROC-AUC, severity proxy, and event task |
| 27 | `figures/fig27_pbl3_feature_ablation_and_importance.png` | Top feature importance and F1/F2/F3 modality shares |
| 28 | `figures/fig28_pbl3_unseen_glacier_grouped_cv.png` | 5-fold unseen-glacier regression and classification transfer |

Supplementary assets:

- `presentation_assets/fig_p3_architecture_pipeline.png`
- `presentation_assets/fig_p3_confusion_matrices.png`
- `presentation_assets/fig_p3_live_rhone_prediction.png`
- `presentation_assets/fig_p3_pbl1_to_pbl3_gains.png`

### 14. Artifact index for citations and audit

| Evidence | Path |
|---|---|
| Current technical narrative | `PBL3_Technical_Report_and_Handoff.md` |
| Current dataset builder | `scripts/build_pbl3_dataset.py` |
| Current ensemble runner | `scripts/run_pbl3_ensembles.py` |
| Current SAM runner | `scripts/run_pbl3_sam_pipeline.py` |
| Current figure generator | `scripts/generate_pbl3_figures.py` |
| Enriched modelling table | `results/pbl3_multimodal_modelling_table.csv` |
| SAM metrics | `results/pbl3_sam_segmentation_evaluation.csv` |
| Regression metrics | `results/pbl3_regression_ensemble_comparison.csv` |
| Motion classification metrics | `results/pbl3_classification_motion_comparison.csv` |
| Risk/severity/event metrics | `results/pbl3_risk_and_severity_evaluation.csv` |
| Feature importance | `results/pbl3_feature_ablation_and_importance.csv` |
| Unseen-glacier validation | `results/pbl3_grouped_cv_unseen_glaciers.csv` |
| Executed master notebook | `notebooks/Glacier_PBL_Unit3_SAM_Hybrid_Ensemble.ipynb` |
| Faculty demo notebook | `notebooks/PBL3_Faculty_Demo.ipynb` |
| Demo instructions | `DEMO_RUNBOOK.md` |
| Deployment comparison | `simple_pbl3/comparison/MODEL_COMPARISON_REPORT.md` |

### 15. Final report quality checks for Claude

- Verify every headline number against the current CSV rather than copying from a stale PDF or backup.
- Keep the units: m/yr for front rate, mm w.e. for mass balance, km² for area, seconds/image for runtime.
- Explain the difference between IoU and Dice rather than treating them as interchangeable.
- State the test dates and row count beside every test metric table.
- Make “zero leakage” a verified condition (`state_year > begin_year` count = 0), not a vague claim.
- Never imply that SAM masks generated the tabular morphology features in the reported ensemble scores.
- Never call the severity proxy a GLOF label.
- Do not hide the low R² or the four-scene SAM scope.
- Include a reproducibility appendix listing scripts, notebooks, results, model artifacts, and expected outputs.
- If complete external references for the SAM papers are not present in the source files, flag them for bibliographic completion rather than inventing DOI, venue, or page details.

