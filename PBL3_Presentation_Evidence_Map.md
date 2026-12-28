# PBL-III Faculty Presentation — Evidence Map

**Presentation:** `PBL3_Faculty_Presentation_Final.pptx` (15 slides, widescreen 16:9)  
**Generated Figures:** `presentation_assets/` (`fig_p3_architecture_pipeline.png`, `fig_p3_confusion_matrices.png`, `fig_p3_live_rhone_prediction.png`, `fig_p3_pbl1_to_pbl3_gains.png`)

Every slide, chart, and numerical metric in the presentation maps directly to verified project files in `c:\Users\LENOVO\OneDrive\Desktop\ML Project`.

| Slide | Section / PBL-III Factor | Figures / Tables Embedded | Verified Source Files |
|---:|---|---|---|
| **1** | Title & Project Overview | `hero_glacier_banner.png`, KPI strip (`45,088` rows, `2,482` glaciers, `41` countries, `N=7,009` test, `4` SAM scenes) | `data/pbl3_sam_workspace/outputs/hero_glacier_banner.png`, `results/pbl3_multimodal_modelling_table.csv`, `results/pbl3_sam_segmentation_evaluation.csv` |
| **2** | Continuity (PBL-I/II → PBL-III) & Objectives | PBL-I/II baselines (`SVR MAE 20.55`, `LR Macro-F1 0.431`, `K-Means K=6`, `HMM K=3`), Factor alignment table | `results/pbl3_regression_ensemble_comparison.csv`, `results/pbl3_classification_motion_comparison.csv`, `notebooks/Glacier_PBL_Unit3_SAM_Hybrid_Ensemble.ipynb` |
| **3** | End-to-End Architecture | `presentation_assets/fig_p3_architecture_pipeline.png` (Track A Tabular Ensembles vs Track B Separate SAM) | `scripts/build_pbl3_dataset.py`, `results/pbl3_*.csv`, `models/pbl3_demo_models.joblib` |
| **4** | **Factor 1:** Dataset Selection & Characteristics | Temporal split & 3-class distribution table (`Train 36,142`, `Val 1,937`, `Test 7,009`), severity threshold `<= -23.02 m/yr` | `results/pbl3_multimodal_modelling_table.csv`, `results/pbl3_risk_and_severity_evaluation.csv` |
| **5** | **Factor 1:** Causal Preprocessing & Feature Sets | `figures/fig24_pbl3_morphological_feature_distributions.png`, `F1 (9)`, `F2 (20)`, `F3 (27)`, `F_ALL (38)` table | `results/pbl3_multimodal_modelling_table.csv`, `models/pbl3_demo_models.joblib` |
| **6** | **Factor 2:** Ensemble Learning Implementation | Regression (`Linear SVR`, `RF`, `XGBoost`, `VotingRegressor`, `Hybrid NNLS`) & Classification (`LR`, `RF`, `XGB`, `Soft Voting`, `Calibrated Hybrid`) | `models/pbl3_demo_models.joblib`, `results/pbl3_regression_ensemble_comparison.csv`, `results/pbl3_classification_motion_comparison.csv` |
| **7** | **Factor 2:** Separate SAM ViT-B Component | `figures/fig23_sam_glacier_segmentation_comparison.png`, 4-glacier Unprompted vs Prompted IoU/Dice/Area/Time table | `results/pbl3_sam_segmentation_evaluation.csv` |
| **8** | **Factor 3:** Regression Performance Comparison | `figures/fig25_pbl3_regression_ensemble_comparison.png`, Test `N=7,009` MAE/MedAE/RMSE/Annual-MAE table | `results/pbl3_regression_ensemble_comparison.csv` |
| **9** | **Factor 3:** Classification & Risk Comparison | `figures/fig26_pbl3_classification_soft_voting_analysis.png`, Accuracy/BalAcc/Macro-F1/OvR AUC table | `results/pbl3_classification_motion_comparison.csv`, `results/pbl3_risk_and_severity_evaluation.csv` |
| **10** | **Factor 3:** Confusion Matrices & Error Structure | `presentation_assets/fig_p3_confusion_matrices.png` (`F1 LR`, `F_ALL RF`, `F_ALL Calibrated Hybrid`, `F_ALL Severity Proxy`) | `models/pbl3_demo_confusion_matrices.json` |
| **11** | **Factor 3:** Feature Importance & Ablation | `figures/fig27_pbl3_feature_ablation_and_importance.png` (`F1 66.0%`, `F2 24.1%`, `F3 9.8%` across 87 OHE features) | `results/pbl3_feature_ablation_and_importance.csv` |
| **12** | **Factor 3:** Unseen-Glacier 5-Fold `GroupKFold` | `figures/fig28_pbl3_unseen_glacier_grouped_cv.png`, Static `F1` vs Static `F3` MAE & Macro-F1 table | `results/pbl3_grouped_cv_unseen_glaciers.csv` |
| **13** | **Factor 4:** Result Interpretation & Gains | `presentation_assets/fig_p3_pbl1_to_pbl3_gains.png` (PBL-I → PBL-III progression & physical/statistical interpretation) | `results/pbl3_regression_ensemble_comparison.csv`, `results/pbl3_classification_motion_comparison.csv`, `results/pbl3_grouped_cv_unseen_glaciers.csv`, `results/pbl3_sam_segmentation_evaluation.csv` |
| **14** | **Factor 4:** Live Held-Out Demo (`RHONE`, ID 473) | `presentation_assets/fig_p3_live_rhone_prediction.png`, `Rhonegletscher_CH_prompted_overlay.png` (`2023–2024`, Actual `-113.93 m/yr`) | `models/pbl3_demo_models.joblib`, `results/pbl3_multimodal_modelling_table.csv`, `data/pbl3_sam_workspace/outputs/Rhonegletscher_CH_prompted_overlay.png` |
| **15** | **Factor 4:** Limitations, Conclusions & Future Scope | Evidence-backed boundaries (`90.7%` test retreat imbalance, `R²=0.034`, 4-scene SAM scope, `39.8%` train morphology) | All verified `results/pbl3_*.csv` files |
