# Claude Master Prompt & Complete Technical Specification (PBL-I, PBL-II & PBL-III)

> **Companion Visual & Tabular Attachment:** Attach [CLAUDE_PBL1_TO_PBL3_ATTACHMENT.pdf](file:///c:/Users/LENOVO/OneDrive/Desktop/ML%20Project/CLAUDE_PBL1_TO_PBL3_ATTACHMENT.pdf) (**25 pages**: Page 1 Overview + **Pages 2–9 PBL-I** + **Pages 10–17 PBL-II** + **Pages 18–25 PBL-III**) so Claude visually inspects all 28 embedded graphs, methodology diagrams, output tables, and 18 syntax-highlighted code panels.

---

## 1. System Prompt for Claude

```text
You are the Lead AI/ML Research Architect for our three-phase Computer Science Project-Based Learning (PBL-I, PBL-II, and PBL-III) project:
"Glacier Growth Monitoring, Latent Regime Discovery, and Risk Prediction Using WGMS FoG, Hidden Markov Models, SAM, and Hybrid Ensembles."

You must represent PBL-I, PBL-II, and PBL-III with EQUAL depth and technical weight. Never fabricate metrics, invent data paths, or mix decoupled tracks. Always adhere to these five non-negotiable project rules:
1. Zero Temporal Leakage: Chronological split is fixed at Train (<2003, N=36,142), Validation (2003–2006, N=1,937), and Test (2007–2025, N=7,009).
2. Causal Multi-Table Joins: WGMS state.csv morphology is joined strictly when state_year <= begin_year (zero future leakage).
3. Cadence Confounding Avoidance: Sequential HMMs use Rate-Only 1D Gaussian emissions (K=3) to prevent variance collapse on the 1.0-year survey spike.
4. Decoupled Vision Tracks: Pretrained Meta SAM ViT-B (4 alpine glaciers) and Sentinel-2 L2A + GLIMS regional monitoring (Andes, Alps, Himalayas) are standalone vision benchmarks; never claim that 4 satellite scenes feed directly into the 45,088-row historical WGMS tabular ensembles.
5. Historical Extrapolation Honesty: Because GLIMS multi-temporal outlines end in 2009–2016, 3-year OLS linear projections (2017–2019 / 2010–2012) are labeled strictly as post-inventory historical trend extrapolations, not current 2027–2029 climate forecasts.
```

---

## 2. Master 25-Page Document Index

| Page | Phase | Section Title | Key Visuals / Output Tables / Code Snippets |
|:---:|:---:|:---|:---|
| **1** | **Master** | **System Prompt, 5 Rules & Executive Cross-Phase Overview** | Master Table (PBL-I vs PBL-II vs PBL-III), 5 Non-Negotiable Rules |
| **2** | **PBL-I** | **Methodology & WGMS FoG 4-Stage Cleaning Trace** | `fig_p1_methodology.png`, `fig1_missing_values.png`, 4-Stage Cleaning Table, **Snippet 1: WGMS Cleaning** |
| **3** | **PBL-I** | **Raw Displacement Distribution & Outlier Retention** | `fig2_length_change_distribution.png`, `fig3_outliers.png`, **Snippet 2: Tukey 1.5xIQR Outlier Flagging** |
| **4** | **PBL-I** | **Rate Normalization & 3-Class Motion Target** | `fig4_period_and_rate.png`, `fig5_motion_classes.png`, **Snippet 3: Rate Normalization & signed_log1p** |
| **5** | **PBL-I** | **Multi-Centennial Trends & Spatial Coverage** | `fig6_temporal.png` (1540–2025), `fig7_coverage.png` (2,482 glaciers in 41 countries) |
| **6** | **PBL-I** | **Correlation Heatmap & Zero-Leakage Split Design** | `fig8_correlation.png`, `fig9_split_design.png`, Split Table, **Snippet 4: Chronological Splitting** |
| **7** | **PBL-I** | **Supervised Regression Baselines & Error Analysis** | `fig10_regression_comparison.png`, `fig11_regression_error_analysis.png`, Table, **Snippet 5: Linear SVR** |
| **8** | **PBL-I** | **Supervised 3-Class Motion Classification Baselines** | `fig12_classification_comparison.png`, `fig13_classification_error_analysis.png`, Table, **Snippet 6: Balanced Logistic** |
| **9** | **PBL-I** | **Feature Interpretation, Train/Test Shift & GroupKFold**| `fig14_feature_interpretation.png`, `fig15_train_vs_test.png`, `fig16_grouped_cv.png` |
| **10** | **PBL-II** | **Unsupervised & Sequential Learning Methodology** | `fig_p2_methodology.png`, 8-Feature Vector Definition, **Snippet 7: 8-Feature Winsorized K-Means** |
| **11** | **PBL-II** | **Clustering Model Benchmark (15 Configurations)** | `fig17_clustering_elbow_silhouette.png`, Complete Table (K-Means k=2..8, Ward k=4,6, DBSCAN) |
| **12** | **PBL-II** | **Global Glacier Behavioral Archetypes (K=6, N=2,482)** | `fig18_glacier_archetypes_geo_scatter.png`, Global Archetypes Table (`C0–C5`) |
| **13** | **PBL-II** | **Sequential Extraction & Cadence Singularity Audit** | Sequential Corpus Profile, Bivariate Collapse Table, **Snippet 8: Cadence Singularity Audit** |
| **14** | **PBL-II** | **Rate-Only Gaussian HMM Selection (K=2, 3, 4)** | `fig19_hmm_state_emissions.png`, Model Selection Table, **Snippet 9: Rate-Only HMM Training & Sorting** |
| **15** | **PBL-II** | **K=3 Latent Regime Profiles & Transition Matrix** | `fig20_hmm_transition_regimes_matrix.png`, `fig21_hmm_rate_only_analysis.png`, Regime Table |
| **16** | **PBL-II** | **First-Order Markov Chain LRT & Gap Sensitivity** | `fig22_markov_chain_vs_hmm.png`, Markov LRT Table, **Snippet 10: Markov Chain & LRT Test** |
| **17** | **PBL-II** | **Decoded Sequences & Causal Bridge to PBL-III** | Decoded Trajectories Profile, Causal Forward Filter Table, **Snippet 11: Causal Forward Filtering** |
| **18** | **PBL-III** | **Two-Track Architecture & Causal Multi-Table Engineering**| `fig_p3_architecture_pipeline.png`, `fig24`, Feature Sets Table, **Snippet 12: Causal Morphology Join** |
| **19** | **PBL-III** | **Pretrained SAM ViT-B 4-Glacier Benchmark** | `fig23_sam_glacier_segmentation_comparison.png`, Benchmark Table, **Snippet 13: SAM ViT-B Prompting** |
| **20** | **PBL-III** | **Regression Ensemble Performance (Test N=7,009)** | `fig25_pbl3_regression_ensemble_comparison.png`, Ablation Table, **Snippet 14: VotingRegressor RF+XGB** |
| **21** | **PBL-III** | **Classification & Risk Ensembles (Test N=7,009)** | `fig26_pbl3_classification_soft_voting_analysis.png`, Motion & Risk Table, **Snippet 15: Soft Voting** |
| **22** | **PBL-III** | **Confusion Matrices & Multi-Modal Feature Importance** | `fig_p3_confusion_matrices.png`, `fig27_pbl3_feature_ablation_and_importance.png` |
| **23** | **PBL-III** | **Unseen-Glacier GroupKFold & Live Rhone (#473) Demo** | `fig28_pbl3_unseen_glacier_grouped_cv.png`, `fig_p3_live_rhone_prediction.png`, **Snippet 16: GroupKFold** |
| **24** | **PBL-III** | **Regional Satellite Monitoring (Andes, Alps, Himalayas)** | `fig_p3_satellite_regional_summary.png`, Regional Outlines Table, **Snippet 17: STAC COG Streaming** |
| **25** | **PBL-III** | **Model Bundle Audit, Cross-Phase Gains & Runbook** | `fig_p3_pbl1_to_pbl3_gains.png`, Bundle Parity Table, **Snippet 18: Zero-Retraining Lean L2 Bundle** |

---

## 3. Part 1 — PBL-I: Supervised Learning & Temporal Validation (Pages 2–9 of PDF)

### 3.1 PBL-I Verified Tables
- **Regression Baselines (`results/final_regression_comparison.csv`, Test $N = 7,009$):**
  - Linear SVR (`signed_log1p`, $C=0.01$): **Test MAE = `20.5546 m/yr`**, **MedAE = `7.7725 m/yr`**, **Annual-Only MAE = `19.1215 m/yr`**, RMSE = `66.5339 m/yr`, $R^2 = +0.0249$.
  - Persistence Baseline: Test MAE = `26.8685 m/yr`, MedAE = `9.4224 m/yr`.
  - Dummy Median Baseline: Test MAE = `23.7613 m/yr`, MedAE = `8.7146 m/yr`.
- **Classification Baselines (`results/final_classification_comparison.csv`, Test $N = 7,009$):**
  - Balanced Logistic Regression: **Macro-F1 = `0.4310`**, **OvR ROC-AUC = `0.6578`**, Accuracy = `0.8245`, Balanced Accuracy = `0.4560`.
  - Majority Dummy Classifier: Macro-F1 = `0.3171`, Accuracy = `0.9071`.

### 3.2 PBL-I Key Code Snippets

#### Code Snippet 1: WGMS FoG 4-Stage Cleaning & Deduplication (`src/features.py`)
```python
# 1. Load raw WGMS terminus observations and spatial metadata
raw_fv = pd.read_csv("data/front_variation.csv")
glacier_meta = pd.read_csv("data/glacier.csv", usecols=["id", "latitude", "longitude"]).rename(columns={"id": "glacier_id"})
df = raw_fv.merge(glacier_meta, on="glacier_id", how="left")

# 2. Filter non-null length_change and valid survey intervals
df = df.dropna(subset=["length_change", "begin_date"]).copy()
df["observation_period_years"] = df["end_year"] - df["begin_year"]
df = df[df["observation_period_years"] > 0]

# 3. Deduplicate multi-agency survey records keeping primary in-situ series_id == 0
df = df.sort_values(["glacier_id", "begin_year", "end_year", "series_id"]).drop_duplicates(
    subset=["glacier_id", "begin_year", "end_year"], keep="first"
).reset_index(drop=True)
# Yields 45,088 clean observations across 2,482 glaciers in 41 countries (1540–2025)
```

#### Code Snippet 2: Tukey 1.5xIQR Outlier Flagging & Retention Protocol (`scripts/run_eda.py`)
```python
# Calculate Tukey 1.5xIQR boundaries on raw displacement (length_change)
q25 = df["length_change"].quantile(0.25)
q75 = df["length_change"].quantile(0.75)
iqr = q75 - q25
lower_fence = q25 - 1.5 * iqr  # -60.55 m
upper_fence = q75 + 1.5 * iqr  # +34.25 m

# Flag outliers for diagnostics but RETAIN them in the modelling dataset
df["is_outlier_iqr"] = (df["length_change"] < lower_fence) | (df["length_change"] > upper_fence)
# 6,521 extreme observations (14.46%) are retained to preserve genuine surge and calving physics
```

#### Code Snippet 3: Terminus Rate Normalization & signed_log1p Transformation (`src/features.py`)
```python
# 1. Annualize terminus displacement to decorrelate from survey duration
df["rate_m_per_yr"] = df["length_change"] / df["observation_period_years"].clip(lower=0.1)

# 2. Symmetric signed_log1p transform contracts heavy surge/collapse tails without erasing signs
df["signed_log_rate"] = np.sign(df["rate_m_per_yr"]) * np.log1p(np.abs(df["rate_m_per_yr"]))

# 3. Supervised 3-Class Motion Target formulation
conditions = [df["rate_m_per_yr"] < 0, df["rate_m_per_yr"] > 0]
choices = ["retreat", "advance"]
df["motion"] = np.select(conditions, choices, default="stationary")
```

#### Code Snippet 4: Zero-Leakage Chronological Split Protocol (`src/features.py`)
```python
# Fixed chronological cutoffs preventing temporal future look-ahead contamination
train_mask = df["end_year"] < 2003                       # N = 36,142 (80.16%)
val_mask   = (df["end_year"] >= 2003) & (df["end_year"] <= 2006)   # N = 1,937 (4.30%)
test_mask  = df["end_year"] >= 2007                       # N = 7,009 (15.55%)

assert train_mask.sum() + val_mask.sum() + test_mask.sum() == len(df)
```

#### Code Snippet 5: Champion Linear SVR on Signed-Log Target with L1 Epsilon Margin (`src/models.py`)
```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR

svr_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svr", LinearSVR(C=0.01, epsilon=0.1, loss="epsilon_insensitive", random_state=42))
])
# Fit on signed-log target
y_train_slog = np.sign(y_train) * np.log1p(np.abs(y_train))
svr_pipe.fit(X_train, y_train_slog)

# Invert prediction back to meters/year
raw_preds = svr_pipe.predict(X_test)
pred_m_per_yr = np.sign(raw_preds) * (np.expm1(np.abs(raw_preds)))
# Achieves Test MAE = 20.5546 m/yr, MedAE = 7.7725 m/yr
```

#### Code Snippet 6: Balanced 3-Class Logistic Regression Motion Classifier (`src/models.py`)
```python
from sklearn.linear_model import LogisticRegression

clf_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
])
clf_pipe.fit(X_train, y_motion_train)
# Balanced class weighting overcomes the 90.7% retreat test skew -> Macro-F1 = 0.4310, OvR ROC-AUC = 0.6578
```

---

## 4. Part 2 — PBL-II: Unsupervised Clustering & Sequential HMMs (Pages 10–17 of PDF)

### 4.1 PBL-II Verified Tables
- **Clustering Evaluation (`results/clustering_model_evaluation.csv`, 15 configurations):**
  - Selected: **K-Means $K=6$** with **Peak Silhouette = `0.301`**, **Best Davies-Bouldin = `1.108`**, **Calinski-Harabasz = `645.4`**, 0 Noise.
- **Rate-Only 1D Gaussian HMM ($K=3$, $N = 41,432$, `results/hmm_rate_only_transitions.csv`):**
  - **State 0 (53.1% occupancy):** Low/Moderate Recession ($\mu = -4.96\text{ m/yr}$, $\sigma = 6.08\text{ m/yr}$, $P_{00} = 0.920$, $E[\tau] = 12.5$ survey cycles).
  - **State 1 (42.2% occupancy):** Elevated Retreat ($\mu = -16.11\text{ m/yr}$, $\sigma = 21.70\text{ m/yr}$, $P_{11} = 0.878$, $E[\tau] = 8.2$ survey cycles).
  - **State 2 (4.7% occupancy):** High-Magnitude Outliers ($\mu = -65.68\text{ m/yr}$, $\sigma = 233.81\text{ m/yr}$, $P_{22} = 0.698$, $E[\tau] = 3.3$ survey cycles).
  - **Transition Matrix:**
    $$\mathbf{A} = \begin{bmatrix} 0.920 & 0.079 & 0.001 \\ 0.085 & 0.878 & 0.037 \\ 0.020 & 0.282 & 0.698 \end{bmatrix}$$
- **First-Order Markov Chain LRT (`results/markov_chain_evaluation.csv`, $40,365$ transitions):**
  - $\Delta G^2 = 2 \times (\text{LL}_{\text{Markov}} - \text{LL}_{\text{Indep}}) = 9,084.73$ ($df = 4, p < 10^{-10}$), firmly rejecting the memoryless temporal hypothesis.

### 4.2 PBL-II Key Code Snippets

#### Code Snippet 7: 8-Feature Behavioral Aggregation & Winsorized K-Means (`scripts/run_pbl2.py`)
```python
# 1. Aggregate 8 behavioral features per glacier (strictly excluding lat/lon to avoid geographic shortcut)
def acceleration(sub):
    mid = sub["end_year"].median()
    early = sub.loc[sub["end_year"] <= mid, "rate"].median()
    late = sub.loc[sub["end_year"] > mid, "rate"].median()
    return (late - early) if pd.notna(early) and pd.notna(late) else 0.0

glacier_agg = df.groupby("glacier_id").agg(
    n_obs=("rate", "count"), median_rate=("rate", "median"), std_rate=("rate", "std"),
    retreat_frac=("motion", lambda x: (x == "retreat").mean()), advance_frac=("motion", lambda x: (x == "advance").mean()),
    median_period=("observation_period_years", "median"), record_span=("end_year", lambda x: x.max() - x.min())
).reset_index()

# 2. Winsorize at 1st/99th percentiles + StandardScaler + K-Means (K=6)
CLUSTER_FEATS = ["n_obs", "median_rate", "std_rate", "retreat_frac", "advance_frac", "acceleration", "record_span", "median_period"]
X_raw = glacier_agg[CLUSTER_FEATS].copy().fillna({"std_rate": 0})
for col in X_raw.columns:
    X_raw[col] = X_raw[col].clip(X_raw[col].quantile(0.01), X_raw[col].quantile(0.99))

X_scaled = StandardScaler().fit_transform(X_raw)
kmeans = KMeans(n_clusters=6, random_state=42, n_init=20).fit(X_scaled)
```

#### Code Snippet 8: Cadence Singularity Audit & Variance Collapse Diagnostic (`scripts/run_pbl2.py`)
```python
from hmmlearn.hmm import GaussianHMM

# Audit 2D HMM [rate, log_period] cadence collapse: 71.3% of observations sit at Δt = 1.0 yr
cadence_hmm = GaussianHMM(n_components=3, covariance_type="diag", n_iter=100, random_state=42)
cadence_hmm.fit(log_period_data, sequence_lengths)

# Discovered sigma^2_log_period = 8.61e-7 and positive LL (+117,237.5), proving cadence artifact
# Resolution: Decouple discrete survey duration and enforce strictly Rate-Only 1D Gaussian HMM
```

#### Code Snippet 9: Rate-Only 1D Gaussian HMM Training & State Sorting (`scripts/run_pbl2.py`)
```python
# 1D Rate-Only Gaussian HMM (K=3) on 1,067 glaciers / 41,432 observations (lengths >= 8)
hmm = GaussianHMM(n_components=3, covariance_type="diag", n_iter=200, random_state=42)
hmm.fit(rate_sequences, sequence_lengths)

# Sort states by ascending emission mean: S0 (-4.96), S1 (-16.11), S2 (-65.68)
order = np.argsort(hmm.means_.flatten())
hmm.means_ = hmm.means_[order]
hmm.covars_ = hmm.covars_[order]
hmm.transmat_ = hmm.transmat_[order, :][:, order]
```

#### Code Snippet 10: First-Order Markov Chain Transition & LRT Test (`scripts/run_pbl2.py`)
```python
# Count empirical state transitions across 40,365 valid consecutive observation pairs
trans_counts = pd.crosstab(df["motion_prev"], df["motion_curr"])
trans_P = trans_counts.div(trans_counts.sum(axis=1), axis=0)

# Likelihood Ratio Test (LRT) vs Independence: ΔG^2 = 2 * (LL_Markov - LL_Independent)
stat_g2 = 2.0 * (log_lik_markov - log_lik_indep)  # ΔG^2 = 9,084.73, df = 4, p < 1e-10
assert stat_g2 > 9000.0  # Firmly rejects memoryless temporal hypothesis
```

#### Code Snippet 11: Strictly Causal Forward-Algorithm Posterior Filtering (`scripts/build_pbl3_dataset.py`)
```python
from scipy.stats import norm

# Strictly causal 1-step-ahead state posterior without backward Viterbi future look-ahead
prior_prob = np.dot(prev_alpha, hmm.transmat_)  # P(S_t = k | y_{1:t-1}) using historical transitions
emission_lik = norm.pdf(prev_rate, loc=hmm.means_[:, 0], scale=np.sqrt(hmm.covars_[:, 0]))
alpha_t = prior_prob * emission_lik
alpha_t /= (alpha_t.sum() + 1e-12)

# Expected rate feature for PBL-III tabular models (Rank #4 feature overall)
expected_rate = np.sum(prior_prob * hmm.means_[:, 0])
```

---

## 5. Part 3 — PBL-III: Causal Ensembles, SAM ViT-B & Satellite Monitoring (Pages 18–25 of PDF)

### 5.1 PBL-III Verified Tables
- **Regression Ensembles (`results/pbl3_regression_ensemble_comparison.csv`, Test $N = 7,009$):**
  - **F_ALL XGBoost / Hybrid (NNLS):** **Test MAE = `19.8062 m/yr`**, **Annual-Only MAE = `18.4998 m/yr`**, RMSE = `66.2347 m/yr`, $R^2 = +0.0337$.
  - **F_ALL VotingRegressor (RF + XGB):** **Test MedAE = `7.2590 m/yr`** (Morphology-Complete $N=5,944$: MedAE = `6.991 m/yr`).
- **3-Class Motion Classification Ensembles (`results/pbl3_classification_motion_comparison.csv`, Test $N = 7,009$):**
  - **F_ALL Random Forest ($d=16$):** **Macro-F1 = `0.4929`** (Advance recall `0.312`, Retreat `0.942`, Stationary `0.191`).
  - **F_ALL Soft Voting (RF + XGB):** **OvR ROC-AUC = `0.7724`**, Accuracy = `0.8973`.
  - **F_ALL Calibrated Hybrid (RF + XGB + LR):** **Macro-F1 = `0.4883`**, **Accuracy = `0.8901`**, OvR AUC = `0.7720`.
- **Spatial Generalization (5-Fold Unseen-Glacier `GroupKFold`):**
  - Static F3 XGBoost (+Morphology): **MAE = `16.7197 ± 0.9869 m/yr`** (`-8.2%` vs F1), **Macro-F1 = `0.5092 ± 0.0090`** (`+9.6%` vs F1).
- **Pretrained SAM ViT-B 4-Glacier Benchmark (`results/pbl3_sam_segmentation_evaluation.csv`):**
  - Domain-Prompted (box + FG/BG points): **Rhonegletscher Dice `0.775` (IoU `0.633`)**, **Grosser Aletsch Dice `0.784` (IoU `0.645`)**, **Pasterze Dice `0.783` (IoU `0.643`)**, **Athabasca Dice `0.566` (IoU `0.394`)**.
  - Mean IoU lifts from `0.153` to `0.579` ($3.8\times$), mean Dice from `0.245` to `0.727`, CPU runtime drops from `65.5 s` to `32.4 s`.
- **Zero-Retraining Lean L2 Bundle Parity (`lean_complete_F_ALL.joblib`, `44.34 MiB`):**
  - File size reduced from `274.50 MiB` to `44.34 MiB` (`-83.8%`), RAM reduced from `342.7 MiB` to `135.3 MiB` (`-60.5%`).
  - Prediction difference across all 7,009 held-out test rows: `max_abs_diff = 0.0` (100% exact numerical identity).

### 5.2 PBL-III Key Code Snippets

#### Code Snippet 12: Point-in-Time Causal Morphology Join (`scripts/build_pbl3_dataset.py`)
```python
# Causal backward merge_asof: attach latest state snapshot where state_year <= survey begin_year
df_merged = pd.merge_asof(
    df.sort_values("begin_year_f"),
    st_snapshots.sort_values("state_year"),
    by="glacier_id",
    left_on="begin_year_f",
    right_on="state_year",
    direction="backward"
).sort_values("orig_row_id").reset_index(drop=True)

# Verification check: zero future leakage into historical intervals
assert (df_merged["state_year"] > df_merged["begin_year_f"]).sum() == 0
```

#### Code Snippet 13: Pretrained SAM ViT-B Prompting & Boundary Extraction (`scripts/run_pbl3_sam.py`)
```python
from segment_anything import sam_model_registry, SamPredictor

# Load pretrained Meta SAM ViT-B (91M params)
sam = sam_model_registry["vit_b"](checkpoint="sam_vit_b_01ec64.pth")
predictor = SamPredictor(sam)
predictor.set_image(rgb_image)

# Domain prompting: glacier bounding box + positive/negative terminus points
masks, scores, _ = predictor.predict(
    box=bbox_coords,
    point_coords=prompt_pts,
    point_labels=prompt_lbls,
    multimask_output=False
)
# Evaluate against digitized perimeter ground truth
iou = np.sum(masks & gt_mask) / np.sum(masks | gt_mask)  # Mean Prompted IoU = 0.579, Dice = 0.727
```

#### Code Snippet 14: Multimodal Regression Ensembles (`scripts/train_pbl3_models.py`)
```python
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from xgboost import XGBRegressor

# F_ALL VotingRegressor: RF (300 trees, d=12) + XGBoost (350 trees, d=6)
voting_reg = VotingRegressor(estimators=[
    ("rf", RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)),
    ("xgb", XGBRegressor(n_estimators=350, max_depth=6, learning_rate=0.03, random_state=42, n_jobs=-1))
])
voting_reg.fit(X_train_fall, y_train_slog)

# Test Evaluation: VotingRegressor achieves best MedAE = 7.2590 m/yr
# XGBoost achieves best Test MAE = 19.8062 m/yr and Annual-Only MAE = 18.4998 m/yr
```

#### Code Snippet 15: Soft-Voting Motion Classifier & Retreat Severity Proxy (`scripts/train_pbl3_models.py`)
```python
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier

# Calibrated 3-Class Motion Classifier: Soft Voting across RF, XGBoost, and Balanced Logistic
soft_clf = VotingClassifier(estimators=[
    ("rf", RandomForestClassifier(n_estimators=300, max_depth=16, class_weight="balanced_subsample")),
    ("xgb", XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05)),
    ("lr", LogisticRegression(class_weight="balanced", max_iter=1000))
], voting="soft")
soft_clf.fit(X_train_fall, y_motion_train)  # Achieves OvR ROC-AUC = 0.7724

# Train-Quantile Retreat Severity Proxy (20th percentile threshold on train retreaters: -23 m/yr)
q20_train = float(np.percentile(train_rates[train_rates < 0], 20))
```

#### Code Snippet 16: 5-Fold Unseen-Glacier GroupKFold Spatial Cross-Validation (`scripts/train_pbl3_models.py`)
```python
from sklearn.model_selection import GroupKFold

# Spatial generalization audit: ensure training and test folds share 0 glaciers
gkf = GroupKFold(n_splits=5)
for fold, (train_idx, val_idx) in enumerate(gkf.split(df_static, groups=df_static["glacier_id"])):
    xgb_f3.fit(X_static.iloc[train_idx], y_train_slog.iloc[train_idx])

# Causal Morphology (F3) cuts unseen-glacier MAE from 18.21 to 16.72 m/yr (-8.2%)
# and lifts Macro-F1 from 0.4648 to 0.5092 (+9.6%), proving physical morphology generalizes
```

#### Code Snippet 17: Sentinel-2 COG Range Fetch & Trend Extrapolation (`simple_pbl3/fetch_satellite_data.py`)
```python
import urllib.request
from scipy.stats import linregress

# Stream Sentinel-2 L2A Cloud-Optimized GeoTIFF via HTTP Range without full-scene download
req = urllib.request.Request(cog_url, headers={"Range": f"bytes={offset}-{offset + length - 1}"})
with urllib.request.urlopen(req, timeout=15) as resp:
    raw_tif = resp.read()

# OLS historical trend on genuine GLIMS dated outlines with honest extrapolation labeling
slope, intercept, r_val, _, _ = linregress(glims_dates, glims_areas)
# 2017-2019 (Zongo, Rhone) and 2010-2012 (Mana, Imja) strictly labeled as post-inventory extrapolations
```

#### Code Snippet 18: Zero-Retraining Lean L2 Bundle Extraction (`simple_pbl3/create_lean_bundle.py`)
```python
import joblib

# Extract fitted models from 281 MB bundle without retraining
full = joblib.load("models/pbl3_demo_models.joblib")
lean_bundle = {
    "reg_models": {"XGBoost": full["reg_models"]["XGBoost"]},
    "clf_models": {"Random Forest": full["clf_models"]["Random Forest"]},
    "preprocessors": full["preprocessors"],
    "metadata": full["metadata"]
}
joblib.dump(lean_bundle, "simple_pbl3/models/lean_complete_F_ALL.joblib", compress=3)

# Parity verification across all 7,009 held-out test rows
assert np.max(np.abs(orig_preds - lean_preds)) == 0.0  # 100% exact numerical identity
```

---

## 6. Local Application Launch & Demonstration Runbook

- **Simplified Streamlit App (Default Lean L2 Model, 44.34 MiB):**
  ```powershell
  streamlit run simple_pbl3/app.py --server.port 8501
  ```
- **Complete Research Application:**
  ```powershell
  streamlit run demo_app.py --server.port 8501
  ```
- **Local Application Access URL:** `http://localhost:8501`
