# PBL-1 Implementation Complete Handoff Package for PowerPoint Generation (12 Marks)

**Authoritative Source of Truth & Project Reference Package**  
*SRM Institute of Science and Technology, Kattankulathur — Department of Computer Science & Engineering*

---

## 1. Project Title
**Glacier Front Length Change Prediction & Dynamic Monitoring**  
*Subtitle:* Baseline Machine Learning Implementation & Comparative Performance Analysis (PBL-1, 12 Marks)

---

## 2. PBL-1 12-Mark Evaluation Structure
This handoff package provides the locked material for the 12-mark PBL-1 Implementation Presentation:
1. **Dataset Selection & EDA (4 Marks):** Provenance, schema, missingness, target derivation, outlier strategy, class balance, temporal/geographic patterns.
2. **Regression & Classification Implementation (4 Marks):** Experimental temporal split, leakage guard, feature engineering, preprocessing pipelines, model execution.
3. **Comparative Performance Analysis (4 Marks):** Formatted comparison tables, diagnostic plots, feature interpretation, grouped-CV spatial generalization, baseline limitations, and future SAM vision project direction.

---

## 3. Final Authoritative Numerical Facts (Locked Source of Truth)

All numbers below have been verified directly against executable code in the locked packages. **Do not modify or re-estimate any of these numbers.**

* **Raw Dataset Size:** 50,125 observations across 17 initial raw columns.
* **Geographic Scope:** 2,600 unique `glacier_id`s across 41 countries.
* **Glacier Key:** `glacier_id` is the verified primary key (13 glacier names map to multiple IDs, e.g., `ADAMS`).
* **Temporal Record:** Observation end dates span **1540 to 2025** (337 unique end years).
* **Observation Period Range:** -0.31 to 269.99 years (median **1.00 year**; 71.58% are ≤ 1.05 years).
* **Valid `length_change` Rows:** **46,305 rows** (92.38% of dataset; 3,820 rows / 7.62% missing).
* **Valid Annualized Rate Rows (`rate_df`):** **45,644 rows** (91.06% of dataset; excludes 661 valid `length_change` rows missing `begin_date` [655] or period ≤ 0 [6]).
* **Duplicate Interval Keys:** **564 repeated interval keys; 556 extra rows removed** in the valid rate subset (keeping `series_id == 0`). Exactly **0 full-row duplicates**.
* **Clean Modeling Table Size:** **45,088 clean rows** (45,644 valid rate rows - 556 extra duplicate rows).
* **Outliers:** **6,521 Tukey 1.5×IQR fence outliers** (`[-60.55 m, +34.25 m]`, 14.08% of valid obs). Preserved and flagged via `flag_iqr_outlier` (never deleted).
* **Temporal Train / Val / Test Split (`end_year`):**
  * **Train Set:** `end_year < 2003` (**36,142 rows**, 80.2%)
  * **Validation Set:** `2003 <= end_year <= 2006` (**1,937 rows**, 4.3%)
  * **Test Set:** `end_year >= 2007` (**7,009 rows**, 15.5%)
  * **Combined Train+Val:** **38,079 rows**

---

## 4. Final Regression Results (Test Set 2007–2025, 7,009 Rows)

### Full Regression Performance Table
| Model Name | MAE (m/yr) | RMSE (m/yr) | R² Score | MedAE (m/yr) | MAE (Annual Only) | Train MAE (m/yr) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dummy (median)** | 23.761 | 70.080 | -0.082 | 8.715 | 22.390 | 16.993 |
| **Persistence (prev. rate)** | 26.869 | 83.236 | -0.526 | 9.422 | 24.785 | 18.970 |
| **Linear Reg. (raw target)** | 21.475 | 66.969 | +0.012 | 9.541 | 20.040 | 16.690 |
| **Linear Reg. (signed-log)** | 22.270 | 68.592 | -0.036 | 8.637 | 20.938 | 15.842 |
| **Ridge (signed-log)** | 22.266 | 68.590 | -0.036 | 8.623 | 20.934 | 15.843 |
| **Linear SVR (signed-log) ★** | **20.555** | **66.534** | **+0.025** | **7.773** | **19.122** | **15.127** |

### Identified Selected Model: **Linear SVR (signed-log)**
* **Why Selected:** Achieves the lowest test MAE (**20.555 m/yr**, a 13.5% reduction over dummy), lowest MedAE (**7.773 m/yr**, a 10.8% reduction over dummy), lowest RMSE (**66.534 m/yr**), and the only positive R² (**+0.025**).
* **Error Characteristics:** Median residual is -1.70 m/yr. The top 1% largest residuals account for 21.9% of total absolute error due to extreme physical glacier surges/retreats.

---

## 5. Final Classification Results (Test Set 2007–2025, 7,009 Rows)

### Full Classification Performance Table
| Model Name | Accuracy | Balanced Acc | Macro F1 | AUC-ROC (OvR) | Train Macro F1 | Key Trait |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Dummy (majority)** | 0.907 | 0.333 | 0.317 | 0.500 | 0.287 | Always predicts Retreat |
| **Persistence (prev. sign)** | 0.864 | 0.473 | 0.474 | N/A | 0.541 | Heuristic baseline |
| **Logistic (unweighted)** | 0.901 | 0.363 | 0.367 | 0.654 | 0.432 | High Accuracy, poor minority recall |
| **Logistic (balanced) ★** | **0.825** | **0.456** | **0.431** | **0.658** | **0.479** | **Best Macro-F1 & Balanced Acc** |
| **Linear SVM (unweighted)** | 0.903 | 0.363 | 0.367 | 0.654 | 0.422 | High Accuracy, ignores Stationary |
| **Linear SVM (balanced)** | **0.892** | **0.389** | **0.391** | **0.660** | **0.476** | **Highest AUC-ROC (0.660)** |

### Per-Class Performance Breakdown (Test Set)
* **Logistic (balanced):** Retreat Recall = 88.4% (5,619/6,358), Advance Recall = 28.6% (101/353), Stationary Recall = 19.8% (59/298).
* **Linear SVM (balanced):** Retreat Recall = 97.2% (6,182/6,358), Advance Recall = 19.5% (69/353), Stationary Recall = **0.0%** (0/298).

### Explicit Model Selection Logic:
* **Selected Primary Classifier:** **Logistic (balanced)** is selected as the primary operational classifier because it achieves the best **Macro-F1 (0.431)** and **Balanced Accuracy (0.456)**, maintaining non-zero recovery across all three motion classes.
* **AUC Highlight:** **Linear SVM (balanced)** achieves the highest **AUC-ROC (0.660)**, but is not selected as primary because it completely fails to predict the stationary class (0% recall).

---

## 6. Key Verified EDA Observations

1. **Target Distribution & Skewness:** Raw `length_change` is heavily left-skewed (mean -45.58 m vs median -9.10 m, skewness -17.64, kurtosis 737.1).
2. **Annualized Target Decorrelation:** Raw `length_change` correlates with observation period (Spearman ρ = -0.24). Computing `length_change_rate` (m/yr) decorrelates interval length (Spearman ρ = -0.01).
3. **Class Imbalance:** Overall dataset is 77.94% Retreat (36,092), 16.31% Advance (7,554), 5.74% Stationary (2,659). The test set (2007–2025) shifts further to **90.7% Retreat**.
4. **Accelerating Retreat Trend:** Median annual rate accelerates from 1970s–80s (-2.0 to -2.3 m/yr) to 2010s–2020s (-13.0 to -16.3 m/yr; retreat share 90%–94%).
5. **2011 Mean Artifact Resolved:** A raw 2011 mean spike (-289 m) was caused by 28 multi-decade intervals ending that year; median annualized rate in 2011 is -16.4 m/yr.
6. **Geographic Concentration:** Switzerland (23.2%), Austria (19.8%), and Italy (19.0%) supply 62.0% of records; top 10 countries supply 88.2%. Top 10% most-observed glaciers hold 51.1% of all records.

---

## 7. Required Visualizations (Figure Mapping)

All PNG figure files are included in the `figures/` subfolder:

* **`fig1_missing_values.png`:** Missing value percentages across all 17 dataset columns (Highlights core EDA columns).
* **`fig2_length_change_distribution.png`:** Raw `length_change` distribution (Central 98% histogram vs symlog full range).
* **`fig3_outliers.png`:** Boxplot of Tukey fences and outlier rate climbing from 5% (annual) to 86% (>30 yr intervals).
* **`fig4_period_and_rate.png`:** Observation period buckets, log-symlog scatter plot, and annualized rate distribution.
* **`fig5_motion_classes.png`:** Bar chart of numeric motion classes and crosstab against source direction labels.
* **`fig6_temporal.png`:** Decadal observation counts, yearly median rate trend (1880–2025), and decadal class shares.
* **`fig7_coverage.png`:** Top 15 country Pareto bar chart and histogram of observations per glacier.
* **`fig8_correlation.png`:** Spearman (rank) vs Pearson correlation matrices.
* **`fig9_split_design.png`:** Temporal split histogram (<2003 / 2003–06 / ≥2007) and class distribution shift.
* **`fig10_regression_comparison.png`:** Bar charts comparing MAE, RMSE, and R² across 6 regression models.
* **`fig11_regression_error_analysis.png`:** Residual distribution, scatter plot, and MAE breakdown by interval length and country.
* **`fig12_classification_comparison.png`:** Bar charts comparing Accuracy, Balanced Acc, Macro F1, and AUC-ROC across 6 classifiers.
* **`fig13_classification_error_analysis.png`:** Normalized confusion matrix, per-class F1 bars, and OvR ROC curves.
* **`fig14_feature_interpretation.png`:** Standardized Ridge regression coefficients and Logistic Regression odds ratios.
* **`fig15_train_vs_test.png`:** Train vs Test MAE and Macro F1 generalization gap charts.
* **`fig16_grouped_cv.png`:** 5-fold glacier-grouped cross-validation results on unseen glaciers.

---

## 8. Important Methodological Explanations

1. **Why Annualized Rate (`length_change_rate`) is Used:** Observation intervals vary from 1 to 270 years. Raw `length_change` reflects interval duration rather than glacier activity. Dividing by `observation_period_years` creates an annualized rate (m/yr) that decorrelates interval length (Spearman ρ = -0.01) and allows valid comparison across time.
2. **Why Temporal Splitting (`end_year`) is Used:** Glaciers evolve dynamically under climate change. Random K-fold splits would cause severe data leakage across overlapping time windows and evaluate historical interpolation rather than future forecasting. Splitting by `end_year` (<2003 Train, 2003–06 Val, ≥2007 Test) rigorously evaluates future predictive generalization.
3. **Data Leakage Guard:** Target variables, future metadata, and identifiers (`glacier_id`, `glacier_name`) are strictly excluded via a `FORBIDDEN` guard set. Historical features (`prev_rate_slog`, `mean3_rate_slog`, `gap_years`) are calculated strictly backwards in time per glacier using only records with `end_date` strictly before current `begin_date`.
4. **Why Outliers are Flagged and Retained:** 6,521 Tukey 1.5×IQR outliers represent genuine long-term cumulative changes and extreme surge/retreat dynamics (e.g., Jorge Montt, -17,854 m over 113 yrs), not sensor noise. Deleting them would corrupt real physical processes. They are retained and flagged via `flag_iqr_outlier`.
5. **Why Balanced Metrics are Essential:** Test set is 90.7% Retreat. A naive dummy model predicting 100% retreat achieves 90.7% accuracy but has zero utility. Macro-F1, Balanced Accuracy, and per-class recall evaluate true predictive capability on minority Advance and Stationary events.
6. **Main Limitation of WGMS Tabular Baseline:** WGMS tabular metadata lacks physical climate and terrain drivers (temperature, precipitation, elevation, slope, glacier surface area). As a result, tabular linear models achieve modest overall R² (+0.025) and cannot generalize well to unmonitored glaciers without field history (Grouped CV MAE 17.77 m/yr vs Dummy 18.01 m/yr).

---

## 9. Completed Baseline Work vs Proposed Future Direction

* **COMPLETED BASELINE WORK (PBL-1 Scope):**  
  Full EDA, data cleaning, target derivation, outlier analysis, temporal splitting, feature engineering, and execution of 6 regression and 6 classification baseline models on WGMS tabular data.
* **PROPOSED FUTURE DIRECTION (Project Vision):**  
  Integrating **Segment Anything Model (SAM)** satellite imagery segmentation to extract visual glacier front boundaries and combining SAM visual embeddings with tabular historical records in a hybrid ensemble architecture to enable zero-shot prediction on unmonitored glaciers globally.  
  *(Note: SAM vision integration is the proposed project vision, NOT something already implemented in this baseline).*

---

## 10. Explicit "DO NOT USE" Section (Stale Number Prevention)

**DO NOT USE the following stale/unverified numbers from old project decks:**
* **DO NOT USE 4,481 outliers** (Outdated draft number; the verified locked count is **6,521** Tukey 1.5×IQR outliers).
* **DO NOT USE "556 duplicate keys" as the key count** (The verified locked wording is **"564 repeated interval keys; 556 extra rows removed"**).
* **DO NOT USE old model scores** (Use strictly the locked Unit 2 results: SVR MAE 20.555 m/yr, Balanced Logistic Macro-F1 0.431, Balanced SVM AUC 0.660).
* **DO NOT claim SAM is already implemented** in this PBL-1 baseline.