# Claude Handoff Package 1: PBL-III PowerPoint Source Package

## Project

**Glacier Growth Monitoring and Risk Prediction Using Segment Anything Model (SAM) and Hybrid Ensemble Learning**

This package is source material and design direction for Claude. It is not the final PowerPoint. Claude should use the evidence, figures, and exact results below to create a polished 18–20 slide PBL-III faculty deck.

## 1. Central story

The project extends a glacier-monitoring pipeline from PBL-I and PBL-II into PBL-III by adding two complementary capabilities:

1. A causal, multi-modal WGMS tabular pipeline for front-variation prediction, motion classification, retreat severity, exploratory hazard-event prediction, and unseen-glacier generalization.
2. A separate pretrained SAM ViT-B satellite benchmark showing that domain prompts materially improve glacier mask quality and provide interpretable geometry for downstream monitoring.

The most important scientific framing is that these are two connected but experimentally separate tracks. The four SAM masks are not silently inserted into the 45,088-row tabular ensemble table. The tabular models use causal WGMS morphology and topography, while SAM is benchmarked independently as the vision component that can eventually automate geometry extraction at larger scale.

## 2. Claims Claude may state directly

Use the following claims with the units and scope shown. Do not strengthen them.

- The enriched table contains **45,088 observations, 2,482 glaciers, and 41 countries** across 73 columns.
- The temporal protocol is **Train: end year < 2003, Validation: 2003–2006, Test: 2007–2025**.
- The split sizes are **36,142 train, 1,937 validation, and 7,009 test observations**.
- The causal morphology rule is **state survey year ≤ prediction interval begin year**. The notebook audit reports **0 future-linkage rows**.
- F1 is the PBL-I spatio-temporal baseline. F2 adds train-only causal K-Means and forward-only HMM filtering features. F3 adds causal morphology/topography. F_ALL combines F1, F2, and F3.
- Test morphology coverage is **5,944 / 7,009 = 84.8%**. Multi-temporal causal area-change coverage is **57.0%** of the test split.
- SAM uses the official Meta **ViT-B** checkpoint on four real 512×512 RGB scenes: Rhonegletscher, Grosser Aletsch, Athabasca, and Pasterze.
- Mean SAM performance improves from **unprompted IoU 0.153 and Dice 0.245** to **prompted IoU 0.579 and Dice 0.727** on the four-scene benchmark.
- Prompted SAM takes about **32.4 seconds per image on CPU**, versus **65.5 seconds** for the unprompted grid benchmark, according to the project report.
- Athabasca is the important caveat: prompted IoU is **0.394**, showing the RGB/debris boundary problem.
- On all 7,009 test rows, F_ALL XGBoost / hybrid regression reaches **MAE 19.806 m/yr**, **MedAE 7.439 m/yr**, **RMSE 66.235 m/yr**, and **R² 0.0337**.
- F_ALL VotingRegressor reaches the best all-test **MedAE 7.259 m/yr**.
- On the morphology-complete test subset, F3 XGBoost / hybrid reaches **MAE 18.600 m/yr** and VotingRegressor reaches **MedAE 6.991 m/yr**.
- F_ALL Random Forest reaches **Macro-F1 0.493**, **balanced accuracy 0.482**, and **accuracy 0.879** for 3-class motion classification.
- F_ALL soft voting reaches the best reported **OvR ROC-AUC 0.772**. The calibrated hybrid reaches **Macro-F1 0.488** and **accuracy 0.890**.
- The test class distribution is highly imbalanced: approximately **90.7% retreat, 5.0% advance, and 4.2% stationary**.
- The train-quantile retreat-severity proxy uses the causal train 20th-percentile retreat threshold **−23.02 m/yr**. F_ALL Random Forest reaches **Macro-F1 0.508**, **ROC-AUC 0.756**, and **severe-retreat F1 0.590**.
- Documented WGMS event prediction is exploratory. Only **95 positive event intervals, 1.36% of test rows**, exist in the test split. The best displayed result is Random Forest F3 **ROC-AUC 0.802**, with the caveat that the label is sparse and observational.
- Mean ensemble importance is approximately **56.6% F1, 28.5% F2, and 14.9% F3**. Lagged rate history remains the dominant signal, while F2 and F3 add useful context.
- In 5-fold glacier-grouped validation without lagged history, morphology improves unseen-glacier XGBoost regression MAE from **17.074 to 16.720 m/yr** and unseen-glacier XGBoost classification Macro-F1 from **0.495 to 0.509**. Against the static F1 Logistic baseline, the classification lift is **0.318 to 0.509**.

## 3. Evidence hierarchy

Treat these as authoritative for the deck:

1. Current CSVs in `results/` for numerical values.
2. `PBL3_Technical_Report_and_Handoff.md` for the current methodological interpretation.
3. `notebooks/Glacier_PBL_Unit3_SAM_Hybrid_Ensemble.ipynb` for the executed analysis narrative and checks.
4. `notebooks/PBL3_Faculty_Demo.ipynb`, `DEMO_RUNBOOK.md`, and `models/pbl3_demo_showcase_index.json` for the live demonstration.
5. `figures/fig23_sam_glacier_segmentation_comparison.png` through `figures/fig28_pbl3_unseen_glacier_grouped_cv.png` and `presentation_assets/` for visuals.

Use backups only for forensic comparison. Do not cite `_backup_pre_simplification/` as the primary source.

## 4. Recommended slide sequence

### Slide 1 — Title

**Title:** Glacier Growth Monitoring and Risk Prediction

**Subtitle:** Segment Anything Model and Hybrid Ensemble Learning | PBL-III

**Small lineage line:** PBL-I supervised baselines → PBL-II clustering and HMM regimes → PBL-III vision, causal morphology, and ensembles

**Visual:** Use `data/pbl3_sam_workspace/outputs/hero_glacier_banner.png` as a quiet full-bleed glacier image with a dark translucent overlay. Keep the title minimal.

**Speaker cue:** “This phase connects satellite geometry extraction with leakage-controlled predictive modelling.”

### Slide 2 — Problem and research question

**Title:** What must a glacier monitoring system predict?

Show three questions as plain text, not as UI cards:

- How much does the glacier front move next?
- Will the next interval be retreat, stationary, or advance?
- Can the system transfer to glaciers it has never seen?

Add a smaller fourth line: “SAM addresses geometry extraction; ensembles address tabular prediction.”

**Speaker cue:** Emphasize that a high overall accuracy can hide failure on the minority advance and stationary classes, so Macro-F1 and ROC-AUC matter.

### Slide 3 — PBL-I to PBL-III progression

**Title:** The project grew from baselines into a multi-modal system

Use `presentation_assets/fig_p3_pbl1_to_pbl3_gains.png`.

Call out four values from the graphic: MAE **20.55 → 19.81**, Macro-F1 **0.431 → 0.493**, ROC-AUC **0.658 → 0.772**, unseen-glacier Macro-F1 **0.318 → 0.509**.

**Speaker cue:** “The improvement is incremental rather than magical. The project adds information, controls leakage, and evaluates the harder unseen-glacier setting.”

### Slide 4 — Data sources and scope

**Title:** 45,088 WGMS observations form the modelling backbone

Use a concise source list:

- WGMS front-variation observations: target rate in m/yr and motion class
- `state.csv`: causal glacier area, length, and elevation geometry
- `glacier.csv`: topographic and regional context
- `mass_balance.csv`: physically separate annual mass-balance variables
- `event.csv`: documented events for an exploratory hazard indicator
- Four real satellite scenes for the independent SAM benchmark

Show **45,088 | 2,482 | 41 countries** as the main numeric line.

### Slide 5 — Validation design

**Title:** The test set is a future-time holdout

Use a single horizontal timeline or the split graphic from `figures/fig9_split_design.png` if legible.

Exact labels: Train **<2003, N=36,142**; Validation **2003–2006, N=1,937**; Test **2007–2025, N=7,009**.

Add the line: “Every feature must be available by the prediction interval’s begin year.”

**Speaker cue:** Mention that no test tuning is used.

### Slide 6 — Zero-leakage feature construction

**Title:** Causal features prevent future information from entering the past

Use a simple diagram with the following labels:

`state_year ≤ begin_year` → backward morphology linkage → causal area growth → train-only K-Means → forward-only HMM filtering

Include the explicit audit result: **0 rows with state_year > begin_year**.

Do not call the HMM features “Viterbi features.” The project explicitly avoids full-sequence Viterbi for prediction because Viterbi uses future observations.

### Slide 7 — Two experimental tracks

**Title:** Vision and tabular prediction remain separate by design

Use `presentation_assets/fig_p3_architecture_pipeline.png`.

Speaker note must say: “The SAM benchmark demonstrates automated geometry extraction. The 45,088-row ensemble table uses causal WGMS morphology and topography. The four SAM masks are not directly fed into the tabular results.”

This distinction is essential to scientific honesty.

### Slide 8 — Feature sets

**Title:** Four feature sets isolate where the gains come from

Use a compact table:

| Set | Content | Test coverage |
|---|---|---|
| F1 | Spatio-temporal lags, period, geography, country/region | 100% |
| F2 | F1 + causal glacier history, K-Means, forward-HMM | 96.3% usable with prior lags |
| F3 | F1 + causal morphology and topography | 84.8% causal morphology |
| F_ALL | F1 + F2 + F3 with train-median imputation | 100% |

Explain that the feature-count labels in the technical report refer to encoded model features, while the architecture graphic uses raw-feature shorthand. Avoid mixing those counts.

### Slide 9 — SAM benchmark setup

**Title:** Domain prompts turn SAM into a useful glacier segmenter

Use `figures/fig23_sam_glacier_segmentation_comparison.png` or the optimized copy in `presentation_assets/`.

Show the four glaciers and their ground sampling resolutions:

- Rhonegletscher, Switzerland, 6.56 m/px
- Grosser Aletsch, Switzerland, 13.17 m/px
- Athabasca, Canada, 5.86 m/px
- Pasterze, Austria, 6.51 m/px

Caption: “Unprompted grid masks often select shadows, bedrock, or fragmented ice. Box plus foreground/background prompts produce a coherent glacier ROI.”

### Slide 10 — SAM results

**Title:** Prompting raises mean IoU from 0.153 to 0.579

Use a two-column before/after metric treatment:

- Unprompted grid: IoU **0.153**, Dice **0.245**, about **65.5 s/image**
- Prompted predictor: IoU **0.579**, Dice **0.727**, about **32.4 s/image**

Show the individual prompted IoUs if space permits: Rhone **0.633**, Aletsch **0.645**, Athabasca **0.394**, Pasterze **0.643**.

### Slide 11 — SAM limitation and morphology output

**Title:** Debris-covered ice remains the hard case

Use Athabasca as the visual anchor. State that the prompted IoU is **0.394** because debris and bright till share RGB appearance with adjacent rock.

List extracted descriptors: ROI area, perimeter, compactness, elongation, and comparison to WGMS multi-temporal area change.

Do not imply that the SAM benchmark solves full multi-spectral glacier mapping. State the next step: add SWIR/NDSI and DEM channels for debris-covered tongues.

### Slide 12 — Regression model design

**Title:** Signed-log targets make tree ensembles less sensitive to surge outliers

Show the transform exactly:

`z = sign(y) × ln(1 + |y|)`

Explain in one sentence: front-variation rates range from **−1,735 to +1,465 m/yr** with extreme kurtosis, so raw-target MSE trees overreact to rare extremes.

Mention the compared models: Linear SVR, Random Forest, XGBoost, VotingRegressor, and validation-weighted Hybrid SVR + RF + XGBoost.

### Slide 13 — Regression results

**Title:** F_ALL reduces test MAE to 19.81 m/yr

Use `figures/fig25_pbl3_regression_ensemble_comparison.png`.

Highlight:

- PBL-I Linear SVR: **20.555 m/yr MAE**
- F_ALL XGBoost / hybrid: **19.806 m/yr MAE**
- F_ALL VotingRegressor: **7.259 m/yr MedAE**
- Morphology-complete F3 XGBoost / hybrid: **18.600 m/yr MAE**

Include a caveat in notes: **R² is only about 0.034** on the full test set because heavy-tailed glacier rates remain difficult to explain. MAE/MedAE are the more interpretable operational metrics here.

### Slide 14 — Classification results

**Title:** Ensembles improve minority-class-aware motion scores

Use `figures/fig26_pbl3_classification_soft_voting_analysis.png`.

Highlight:

- PBL-I Logistic baseline: **Macro-F1 0.431**, **ROC-AUC 0.658**
- F_ALL Random Forest: **Macro-F1 0.493**
- F_ALL Soft Voting: **ROC-AUC 0.772**
- F_ALL calibrated hybrid: **Macro-F1 0.488**, **accuracy 0.890**

Add the class imbalance line: **90.7% retreat, 5.0% advance, 4.2% stationary**. State that accuracy alone is not enough.

### Slide 15 — Risk and hazard interpretation

**Title:** Risk outputs are proxies with explicit labels

Use the right panel of Figure 26 or `presentation_assets/fig_p3_confusion_matrices.png`.

Explain the retreat-severity proxy: the threshold **−23.02 m/yr** comes from the train-only 20th percentile among retreating observations. It is a severity proxy, not a physical GLOF threshold.

For documented events, state: **95 positive test intervals, 1.36%**. The event result is exploratory and should not be presented as a deployed early-warning system.

### Slide 16 — Feature importance

**Title:** Recent glacier motion history remains the strongest signal

Use `figures/fig27_pbl3_feature_ablation_and_importance.png`.

Call out the top two features: `mean3_rate_slog` **13.6%** and `prev_rate_slog` **12.6%** mean ensemble importance.

Show modality shares: F1 **56.6%**, F2 **28.5%**, F3 **14.9%**.

Interpretation: morphology is not the largest global signal when history exists, but it matters for transfer to glaciers without lagged history.

### Slide 17 — Unseen-glacier generalization

**Title:** Morphology helps when lagged history disappears

Use `figures/fig28_pbl3_unseen_glacier_grouped_cv.png`.

Highlight 5-fold GroupKFold results:

- Static F1 Logistic Macro-F1: **0.318 ± 0.013**
- Static F3 Logistic Macro-F1: **0.345 ± 0.011**
- Static F3 Soft Voting: **0.499 ± 0.009**
- Static F3 XGBoost: **0.509 ± 0.009**
- Static F3 XGBoost regression MAE: **16.720 ± 0.987 m/yr**

Explain that the folds hold out whole glaciers, so the result tests spatial transfer rather than memorization of the same glacier’s history.

### Slide 18 — Live held-out demonstration

**Title:** A held-out Rhone observation shows the full inference path

Use `presentation_assets/fig_p3_live_rhone_prediction.png` and follow `DEMO_RUNBOOK.md`.

Expected example shown in the asset:

- Actual WGMS rate for 2023–2024: **−113.93 m/yr**
- Linear SVR: **−45.24 m/yr**
- XGBoost / hybrid: **−31.87 m/yr**
- VotingRegressor: **−25.74 m/yr**
- Random Forest: **−20.75 m/yr**

The classification models all identify retreat for this case, with retreat probability increasing from the balanced Logistic model to XGBoost. Present this as a qualitative held-out demo, not as a claim that every individual prediction is accurate.

### Slide 19 — What the project proves and what it does not

**Title:** Evidence-backed conclusions and boundaries

Use two short columns of prose:

**Established by the experiments**

- Prompted SAM is substantially better than unprompted grid masks on the four-scene RGB benchmark.
- Signed-log boosted trees and ensembles improve robust error metrics over PBL-I baselines.
- Causal morphology improves transfer to unseen glaciers.
- The full pipeline can run from saved artifacts and reproduce the displayed demo.

**Still limited**

- SAM benchmark size is four scenes, not the full DL4GAM Alps dataset.
- SAM and tabular models are not yet fused end to end.
- Event labels are sparse and exploratory.
- Extreme surge/calving rates keep R² low.

### Slide 20 — Closing and next step

**Title:** The next system is a causal, multi-spectral, glacier-aware monitor

Close with three concrete next steps:

1. Scale SAM evaluation to the full labelled glacier scene collection.
2. Add multi-spectral and DEM channels for debris-covered ice.
3. Fuse refreshed SAM geometry with the causal tabular pipeline under the same temporal audit.

End with the one-sentence takeaway: “PBL-III shows how satellite segmentation and leakage-controlled ensembles can work together without overstating what the current evidence proves.”

## 5. Visual asset map

| Purpose | File |
|---|---|
| Architecture and separation of tracks | `presentation_assets/fig_p3_architecture_pipeline.png` |
| SAM four-scene comparison | `figures/fig23_sam_glacier_segmentation_comparison.png` |
| Causal morphology distributions | `figures/fig24_pbl3_morphological_feature_distributions.png` |
| Regression results | `figures/fig25_pbl3_regression_ensemble_comparison.png` |
| Classification and risk results | `figures/fig26_pbl3_classification_soft_voting_analysis.png` |
| Feature importance | `figures/fig27_pbl3_feature_ablation_and_importance.png` |
| Unseen-glacier GroupKFold | `figures/fig28_pbl3_unseen_glacier_grouped_cv.png` |
| Live Rhone held-out prediction | `presentation_assets/fig_p3_live_rhone_prediction.png` |
| Confusion matrices | `presentation_assets/fig_p3_confusion_matrices.png` |
| PBL-I to PBL-III gains | `presentation_assets/fig_p3_pbl1_to_pbl3_gains.png` |
| Title/hero image | `data/pbl3_sam_workspace/outputs/hero_glacier_banner.png` |

## 6. Design direction for Claude

- Use a restrained glacier palette: deep navy, ice blue, teal, muted gold, and one rust accent for risk/caveat callouts.
- Prefer one strong composition per slide. Avoid dashboard-like card grids.
- Keep slide titles as plain subjects or supported findings. Avoid slogans.
- Keep the main font large enough for a classroom or viva room. Use the supplied figures at full width whenever possible rather than recreating their charts.
- Put sources in small footer text using project-relative paths, for example: `Source: results/pbl3_classification_motion_comparison.csv; Figure 26`.
- Keep the “SAM is separate from the tabular ensemble” disclosure visible on the architecture and conclusion slides.
- Do not use the phrase “real-time prediction.” The current demo is saved-artifact inference and the SAM CPU benchmark is tens of seconds per image.
- Do not call the event classifier a GLOF predictor. Call it an exploratory documented-event indicator.

## 7. Suggested viva questions and answers

**Why does the project use both SAM and tabular ensembles?**

SAM extracts glacier geometry from imagery. The WGMS ensemble models predict front motion from causal historical, geographic, morphology, and topographic features. They are complementary components, not one fused model yet.

**Why not use Viterbi states?**

Full-sequence Viterbi uses future observations. PBL-III uses forward-only HMM filtering probabilities to preserve causal prediction.

**Why is accuracy high but Macro-F1 lower?**

Retreat dominates the test distribution. Macro-F1 gives advance, retreat, and stationary equal weight and exposes minority-class performance.

**Why is R² small?**

Annualized front rates contain heavy-tailed surge and calving extremes. MAE and MedAE show useful central performance even while squared-error fit remains weak.

**Is the −23.02 m/yr threshold a physical hazard threshold?**

No. It is a train-only retreat-severity proxy based on a quantile. Documented event prediction is a separate sparse exploratory task.

**What is the strongest SAM limitation?**

RGB ambiguity on debris-covered ice, demonstrated by Athabasca’s prompted IoU of 0.394. Multi-spectral and DEM information is the logical next step.

## 8. Final preflight checklist for Claude

- All numbers match the current `results/*.csv` files.
- Slide 7 explicitly separates SAM from tabular modelling.
- The test split and the morphology-complete subset are not conflated.
- Macro-F1, ROC-AUC, MAE, MedAE, and R² retain their units and directionality.
- “Hazard,” “risk,” and “severity proxy” are used with the documented caveats.
- Every figure has a visible source path or a source note.
- The deck does not claim full DL4GAM-scale SAM validation.
- The deck does not claim that the current demo is an operational early-warning system.

