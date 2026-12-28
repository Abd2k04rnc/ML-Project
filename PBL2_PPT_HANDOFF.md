# PBL-II Presentation Preparation Brief & Authoritative Handoff Package
**Glacier Front Length Dynamics: Unsupervised Clustering & Sequential Hidden Markov Modeling**  
*SRM Institute of Science and Technology, Kattankulathur — Department of Computer Science & Engineering*  
*Project Reference Document | Date of Audit: October 2026*  
*Target File:* `PBL2_PPT_HANDOFF.md`

---

## Executive Header & Presentation Strategy

This document provides the **complete, evidence-backed preparation brief** for the **PBL-II (Review II)** presentation. It synthesizes all verified code, scripts, CSV artifacts, and figures in the workspace into an authoritative, slide-ready blueprint.

### Course Context & Evaluation Profile
* **Program:** B.Tech Computer Science & Engineering | Machine Learning Laboratory / PBL Course
* **Review Stage:** PBL-II / Review II (Unsupervised Learning & Sequential / Probabilistic Regime Modeling)
* **Preceding Milestone (PBL-I):** Supervised baseline regression (Linear SVR test MAE $20.555$ m/yr) and classification (Logistic balanced Macro-F1 $0.431$) on $45,088$ records. All PBL-I baselines remain 100% frozen and preserved.
* **Current Milestone (PBL-II):** Unsupervised glacier archetyping ($2,482$ glaciers across 8 behavioral/survey features, with coordinates retained for geographic mapping) and sequential latent regime modeling ($1,067$ glaciers, $41,432$ observations, Gaussian HMMs, cadence diagnostics, and empirical Markov chains).
* **Next Stage (PBL-III / Capstone):** Segment Anything Model (SAM) zero-shot satellite imagery segmentation + hybrid ensemble vision pipeline.

---

## Section A: Problem, Objectives, Dataset & Preprocessing

### 1. Problem Statement & Scientific Motivation
* **The Glaciological Challenge:** Glaciers are sensitive indicators of long-term environmental change and critical freshwater resources. Worldwide terminus positions fluctuate dynamically over multi-decadal observation records, modulated by local topography and geometry. However, front-length measurements exhibit heavy-tailed empirical distributions, rare high-magnitude rate variations, and irregular multi-year survey cadences.
* **The Machine Learning Challenge:** Standard time-series models assume uniform sampling intervals ($\Delta t = \text{const}$) and Gaussian-distributed errors. When applied to multi-decadal glaciological archives, standard methods risk confusing survey artifacts (annual vs. decadal mapping) with true underlying terminus displacement dynamics.
* **PBL-II Core Objectives:**
  1. **Behavioral Archetyping:** Group $2,482$ global glaciers into persistent behavioral clusters using multivariate historical dynamics.
  2. **Sequential Regime Detection:** Uncover latent regimes of glacier front-length change using continuous Gaussian Hidden Markov Models.
  3. **Methodological Rigor:** Isolate and eliminate observation cadence confounding (density collapse onto discrete survey intervals).
  4. **Empirical Benchmarking:** Quantify sequential state dependence against an observable first-order Markov Chain baseline.

### 2. Dataset Sources & Verified Preprocessing Trace
* **Primary Provenance:** World Glacier Monitoring Service (WGMS) Fluctuations of Glaciers (FoG) Database (v2026-02-10, DOI: `10.5904/wgms-fog-2026-02-10`).
* **Source Tables Used:** Primary front-length observations are drawn from `data/front_variation.csv` ($50,125$ raw rows). Geographic coordinates (`latitude`, `longitude`) were joined from `data/glacier.csv` for spatial projection and clustering mapping. *Note on database scope:* Other tables in the WGMS database package, such as `data/change.csv` (geodetic elevation/volume surveys) and `data/mass_balance.csv`, were not merged into the front-variation modeling table, and no elevation, volume, or mass-balance features were used in model fitting.
* **Raw Table Dimensions:** $50,125$ raw observations across $17$ initial attributes in `front_variation.csv`.
* **Glacier Primary Key:** `glacier_id` (integer). Verified primary key ($13$ duplicate glacier names map to distinct IDs, e.g., `ADAMS`).
* **Filtering & Data Cleaning Trace:**
  * Raw front variation rows: $50,125$
  * Valid front variation (`length_change` non-null): $46,305$ rows ($92.38\%$; $3,820$ rows missing).
  * Valid annualized rate (`rate_df`): $45,644$ rows ($91.06\%$; dropped $655$ rows missing `begin_date` and $6$ with period $\le 0$).
  * Duplicate interval deduplication: $564$ repeated interval keys; $556$ extra rows removed (keeping long-term in-situ series `series_id == 0`). Exactly $0$ full-row duplicates.
  * Clean modeling table (`results/modelling_table.csv`): **$45,088$ rows** across **$29$ engineered columns**, spanning **$2,482$ unique glaciers** in **$41$ countries** from **1540 to 2025** ($337$ unique observation end years).
  * Outlier policy: $6,521$ Tukey $1.5\times\text{IQR}$ outliers on raw displacement ($[-60.55\text{ m}, +34.25\text{ m}]$, representing $14.08\%$ of $46,305$ valid `length_change` observations in FoG; equivalent to $14.46\%$ of the $45,088$ clean modeling rows) flagged via `flag_iqr_outlier` during EDA, never deleted.
* **Target Derivation:**
  $$\text{rate} = \frac{\text{length\_change (m)}}{\text{observation\_period\_years}} \quad [\text{m/yr}]$$
  Decorrelates observation interval from length displacement (Spearman $\rho$ shifts from $-0.24$ on raw displacement to $-0.01$ on rate).
* **HMM Sequence Subset Selection:**
  * Minimum sequence threshold: $\ge 8$ valid consecutive observations per glacier.
  * Selected dataset: **$1,067$ glaciers**, **$41,432$ observations** ($91.89\%$ of clean modeling rows).
  * Sequence length distribution: $\min = 8$, $\text{median} = 29$, $\max = 138$ observations.
  * Rate distribution ($X_{\text{rate}}$): $\text{mean} = -12.89$ m/yr, $\sigma = 57.00$ m/yr, $\text{median} = -8.28$ m/yr, range $[-2,993.85, +3,158.34]$ m/yr.
  * Observation cadence: $71.3\%$ near-annual ($\le 1.05$ yr), $84.7\%$ within 2 years ($\le 2.05$ yr), $9.8\%$ multi-year ($> 5.0$ yr).

---

## Section B: Glacier Clustering (Unsupervised Archetypes)

### 1. Feature Engineering & Preparation
* **Scope:** $2,482$ unique glaciers extracted from `results/modelling_table.csv` joined with `data/glacier.csv`.
* **Clustering Feature Vector ($8$ Dimensions in `scripts/run_pbl2.py`):**
  * *Eight Behavioral & Survey Features:*
    1. `n_obs`: Total number of recorded front-variation surveys.
    2. `median_rate`: Robust central tendency of annualized terminus movement (m/yr).
    3. `std_rate`: Dispersion / variability of front displacement rates (m/yr).
    4. `retreat_frac`: Fraction of observations where $\text{rate} < 0$.
    5. `advance_frac`: Fraction of observations where $\text{rate} > 0$.
    6. `acceleration`: Rate difference between late and early halves of the observation record ($\text{median}_{\text{late}} - \text{median}_{\text{early}}$).
    7. `record_span`: Total years between last and first recorded survey ($y_{\text{max}} - y_{\text{min}}$).
    8. `median_period`: Median duration of observation intervals (years).
  * *Coordinate Handling for Mapping:* `latitude` and `longitude` are retained in `results/glacier_cluster_assignments.csv` exclusively for geographic projection and spatial plotting (`fig18`), and are strictly excluded from clustering inputs.
* **Preprocessing & Scaling:** 1st/99th percentile winsorization (to prevent singleton clusters from extreme outliers), followed by standard z-score normalization via `sklearn.preprocessing.StandardScaler(mean=0, std=1)`.

### 2. Algorithms Tested & Metric Evaluation
Source artifact: `results/clustering_model_evaluation.csv` (17 rows). Old 9-feature benchmark preserved in `results/clustering_model_evaluation_9feat_backup.csv`.

| Algorithm | Configuration ($k$ or $\epsilon$) | Silhouette Score ($s \uparrow$) | Davies–Bouldin ($DB \downarrow$) | Calinski–Harabasz ($CH \uparrow$) | Cluster Sizes | Noise Count |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **K-Means** | $k=2$ | 0.226 | 1.846 | 535.0 | [1103, 1379] | 0 |
| **K-Means** | $k=3$ | 0.288 | 1.451 | 570.0 | [590, 1424, 468] | 0 |
| **K-Means** | $k=4$ | 0.301 | 1.241 | 619.4 | [542, 1374, 127, 439] | 0 |
| **K-Means** | $k=5$ | 0.289 | 1.189 | 642.9 | [384, 318, 130, 1202, 448] | 0 |
| **K-Means ★** | **$k=6$** | **0.301** (Peak) | **1.108** (Best) | 645.4 | [318, 449, 83, 54, 1196, 382] | 0 |
| **K-Means** | $k=7$ | 0.290 | 1.160 | **652.5** (Peak) | [499, 426, 80, 56, 902, 410, 109] | 0 |
| **K-Means** | $k=8$ | 0.299 | 1.097 | 642.6 | [101, 385, 489, 380, 71, 912, 106, 38] | 0 |
| **Ward Hierarchical** | $k=2$ | 0.247 | 1.498 | 396.9 | [2127, 355] | 0 |
| **Ward Hierarchical** | $k=4$ | 0.286 (Peak) | 1.403 | 466.0 | [1734, 355, 121, 272] | 0 |
| **Ward Hierarchical** | $k=6$ | 0.256 | 1.199 | 508.6 | [355, 1253, 481, 272, 79, 42] | 0 |
| **Ward Hierarchical** | $k=7$ | 0.259 | 1.152 | 512.3 | [481, 1253, 274, 272, 79, 42, 81] | 0 |
| **Ward Hierarchical** | $k=8$ | 0.268 | 1.098 | 521.1 | [1253, 79, 274, 272, 377, 42, 81, 104] | 0 |
| **DBSCAN** | $\epsilon = 0.66$ | 0.247 | 0.585 | 172.7 | 7 clusters | 599 ($24.1\%$) |
| **DBSCAN** | $\epsilon = 0.84$ | -0.043 | 0.864 | 133.5 | 6 clusters | 375 ($15.1\%$) |
| **DBSCAN** | $\epsilon = 1.27$ | 0.423 | 0.595 | 210.3 | 4 clusters (2192 in 1 cl.) | 181 ($7.3\%$) |

### 3. Metric Evaluation & Algorithm Trade-offs (No Universally Optimal Model)
Clustering evaluations demonstrate clear trade-offs across geometric models and validation metrics rather than a single universally optimal algorithm:
1. **Metric Evaluation (K-Means $k=6$ Selection):**
   * *Silhouette & Davies–Bouldin:* Silhouette achieves a joint peak at $k=4$ and $k=6$ ($s = 0.3010$), but $k=6$ achieves the lowest Davies–Bouldin index ($DB = 1.108$ vs. $1.241$ at $k=4$), indicating cleaner cluster compactness and separation. Calinski–Harabasz index is robust ($CH = 645.4$).
   * *Operational Choice:* K-Means at $k=6$ is adopted as an operational archetype model because it isolates distinct behavioral groups: distinguishing rare decelerating historical records (Cluster 3) and high-magnitude negatively accelerating retreat (Cluster 2) from steady moderate retreaters (Cluster 4) and long-span high-cadence records (Cluster 5).
2. **Agglomerative (Ward Linkage) Trade-offs:**
   * Ward hierarchical clustering preserves interpretable multi-level tree linkages and achieves improved silhouette scores under 8 features ($0.247$ to $0.286$, peaking at $k=4$), but yields lower Calinski–Harabasz scores ($396.9$ to $521.1$) than KMeans because variance-minimization merges sparse peripheral glaciological records into broader groups.
3. **Density-Based (DBSCAN) Trade-offs:**
   * DBSCAN avoids assuming spherical clusters and explicitly flags noise, but struggles with the non-uniform density of global glaciological monitoring: at conservative radius ($\epsilon = 0.66$), $599$ glaciers ($24.1\%$) are labeled noise; expanding radius ($\epsilon = 1.27$) yields 4 clusters overall, with $88.3\%$ ($2,192$ glaciers) concentrated in a single dominant cluster and 181 glaciers labeled noise.

### 4. Verified Cluster Profiles ($K=6$, $N=2,482$)
Source artifact: `results/glacier_cluster_assignments.csv`. Old 9-feature profiles preserved in `results/glacier_cluster_assignments_9feat_backup.csv`.

* **Cluster 0: Fluctuating / Advance-Phase Fronts ($n=318$, 12.8% of glaciers)**
  * *Profile:* Median rate $0.00$ m/yr (mean $+6.43$ m/yr), advance fraction $50.0\%$, retreat fraction $0.0\%$ (mean $19.0\%$), record span $28.0$ yr, median period $5.00$ yr. Top countries: US (87), Antarctica (48), Italy (32).
  * *Description:* Glaciers characterized by non-negative median rates and high proportion of advancing survey intervals over multi-decadal observation spans.
* **Cluster 1: Sparse Multi-Decadal Records ($n=449$, 18.1% of glaciers)**
  * *Profile:* Mean observations $1.27$ (median $1.00$), median rate $-11.85$ m/yr, retreat fraction $100\%$, record span $42.0$ yr, median period $40.0$ yr. Top countries: Antarctica (205), Chile (92), India (29).
  * *Description:* Glaciers characterized by very low observation counts and multi-decadal revisit gaps, recording negative displacement across their sparse survey intervals.
* **Cluster 2: High-Magnitude Retreat with Negative Acceleration ($n=83$, 3.3% of glaciers)**
  * *Profile:* Median rate $-37.52$ m/yr (mean $-52.61$ m/yr), rate standard deviation $84.92$ m/yr, acceleration $-77.55$ m/yr (mean $-151.43$ m/yr), record span $54.0$ yr. Top countries: Chile (24), Russia (15), US (12).
  * *Description:* Glaciers exhibiting large negative median displacement rates, substantial rate dispersion, and strong negative acceleration between early and late halves of their records.
* **Cluster 3: High Historical Retreat with Strong Deceleration ($n=54$, 2.2% of glaciers)**
  * *Profile:* Median rate $-59.38$ m/yr (mean $-51.89$ m/yr), rate standard deviation $227.03$ m/yr, acceleration $+26.17$ m/yr (mean $+149.04$ m/yr), record span $76.5$ yr. Top countries: US (18), Russia (15), Iceland (7).
  * *Description:* Glaciers with large negative overall median rates and high rate variability that exhibit positive acceleration (receding less rapidly in the late half than in the early half) across extended 70+ year records.
* **Cluster 4: Moderate-Rate Persistent Retreat ($n=1,196$, 48.2% of glaciers)**
  * *Profile:* Median rate $-7.01$ m/yr (mean $-11.37$ m/yr), retreat fraction $94.7\%$, record span $36.0$ yr, acceleration $-0.25$ m/yr, median period $1.25$ yr. Top countries: Italy (292), Tajikistan (160), Greenland (66).
  * *Description:* Glaciers characterized by steady, moderate negative terminus displacement rates over multi-decadal records, with retreat recorded across nearly all survey intervals. Represents the largest single archetype.
* **Cluster 5: Long-Span High-Cadence Records ($n=382$, 15.4% of glaciers)**
  * *Profile:* Mean observations $72.53$ (median $68.0$), record span $129.0$ yr (mean $149.3$ yr), median period $1.00$ yr, median rate $-7.94$ m/yr, acceleration $-1.68$ m/yr. Top countries: Switzerland (107), Austria (80), Italy (55).
  * *Description:* Well-monitored European Alpine and high-latitude glaciers with extensive annual survey counts spanning over a century of continuous monitoring.

---

## Section C: Hidden Markov Model (Sequential Latent Dynamics)

### 1. Glaciological & Methodological Justification
* **Why an HMM?** Glaciers do not adjust terminus position instantaneously to annual weather anomalies; their dynamics are governed by internal ice-flow response times, bedrock topography, and cumulative mass adjustments. Terminus observations reflect **underlying latent front-change regimes** (e.g., low/moderate recession vs. elevated retreat or extreme outlier shifts).
* **Sequential Nature:** Glaciers possess temporal state persistence; observing rapid retreat at step $t$ dramatically increases the likelihood of rapid retreat at step $t+1$. An HMM explicitly models this transition probability matrix while accounting for Gaussian observation noise.
* **Critical Sampling Distinction:** HMM transition probabilities $P_{ij}$ represent **transitions between consecutive recorded survey intervals**, NOT fixed 1-year calendar intervals. Although $71.3\%$ of intervals are near-annual ($\le 1.05$ yr), multi-year gaps exist.

### 2. Cadence Fitting Diagnosis in Bivariate Models
Source artifacts: `results/hmm_regime_evaluation.csv`, `results/hmm_cadence_diagnostic.csv`, `results/hmm_transition_matrices.csv`.

* **The Original Bivariate Formulation:** Included two features: `rate` (m/yr) and `log_period` ($\ln(1 + \Delta t)$).
  * $K=2$: $\text{LL} = -113,569.8$, $\text{AIC} = 227,161.7$, $\text{BIC} = 227,256.6$ ($P=11$)
  * $K=3$: $\text{LL} = -90,213.5$, $\text{AIC} = 180,467.0$, $\text{BIC} = 180,639.6$ ($P=20$)
  * $K=4$: $\text{LL} = -69,316.3$, $\text{AIC} = 138,694.7$, $\text{BIC} = 138,962.3$ ($P=31$)
* **Cadence-Related Fitting Vulnerability:** While BIC decreased monotonically by over $88,000$ points across $K=2..4$, inspection of the fitted emission variances revealed localized Gaussian density concentration on common survey intervals:
  * In State 0: $\mu_{\text{log\_period}} = 0.69312$ ($\approx \ln(2)$, corresponding to annual 1.00 yr surveys), with $\sigma^2_{\text{log\_period}} \approx 8.61 \times 10^{-7}$.
  * In State 3 ($K=4$): $\mu_{\text{log\_period}} = 0.69497$, $\sigma^2_{\text{log\_period}} = 6.40 \times 10^{-4}$.
  * In State 1: $\mu_{\text{log\_period}} = 1.4755$ ($\approx 3.37$ yr surveys), $\sigma^2_{\text{log\_period}} = 0.6554$.
* **Cadence-Only Diagnostic:** Fitting a 1D Gaussian HMM exclusively on `log_period` yielded log-likelihoods of $+94,922.5$ ($K=2$) and $+117,237.5$ ($K=3$), with variances collapsing to $8.6 \times 10^{-7}$.
* **Takeaway:** The near-zero variance on `log_period` indicates that the bivariate Gaussian HMM was heavily influenced by the discrete spike of annual surveys, leading to localized density concentration. This illustrates an empirical fitting vulnerability when combining continuous rates with discrete survey intervals in standard Gaussian HMMs, rather than demonstrating that survey interval features can never be coupled with rates under other model formulations. To focus specifically on terminus motion without cadence distortion, a rate-only formulation was adopted.

### 3. The Corrected Rate-Only Gaussian HMM ($K \in \{2, 3, 4\}$)
Source artifacts: `results/hmm_rate_only_evaluation.csv`, `results/hmm_rate_only_transitions.csv`, `results/hmm_rate_sensitivity_comparison.csv`.

* **Feature Vector:** Annualized front-length change rate ($D=1$, m/yr).
* **Free Parameter Formulation:** $P = (K - 1) + K(K - 1) + 2K$ (initial state probabilities + transition matrix + means + diagonal variances).
  * $K=2 \implies P = 1 + 2 + 4 = 7$
  * $K=3 \implies P = 2 + 6 + 6 = 14$
  * $K=4 \implies P = 3 + 12 + 8 = 23$

#### Master Rate-Only Model Evaluation Table
| Model | Free Params ($P$) | Log-Likelihood | AIC | BIC | Converged | Restart Stability ($\Delta\text{LL}$) | Monotonic EM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$K=2$** | 7 | -180,449.6 | 360,913.1 | 360,973.5 | True | $5.25 \times 10^{-6}$ (scaled)* | True |
| **$K=3$ ★** | **14** | **-173,016.6** | **346,061.3** | **346,182.1** | **True** | **0.0002** (scaled)* | **True** |
| **$K=4$** | 23 | -169,871.9 | 339,789.9 | 339,988.4 | True | 0.0457 (scaled)* | True |

*\*Note on Restart Stability Configurations:* The reported stability ranges ($5.25 \times 10^{-6}$, $0.0002$, $0.0457$) come from the standardized sensitivity experiment (`results/hmm_rate_sensitivity_comparison.csv`, run across seeds [42, 43, 44] with `min_covar=1e-3`). In an earlier unscaled experiment script (`scripts/run_pbl2_experiments.py`), an unscaled restart difference of $151.21$ was reported for $K=4$; however, individual per-seed log-likelihood values were not persisted in the result tables, so this unscaled range represents a script-reported observation rather than an independently verified headline finding.

* **Model Selection Trade-off (Statistical Fit vs. Operational Interpretability):** Under formal information criteria, $K=4$ is the statistical model-selection winner, achieving lower AIC ($339,789.9$ vs. $346,061.3$) and lower BIC ($339,988.4$ vs. $346,182.1$, $\Delta\text{BIC} = -6,193.7$). The log-likelihood gain ($\Delta\text{LL} = +3,144.7$) substantially exceeds the incremental complexity penalty for nine additional free parameters:
  $$\Delta P \ln(N) = (23 - 14) \times \ln(41,432) = 9 \times 10.6318 \approx 95.7$$
  giving $\Delta\text{BIC} = -2(3,144.7) + 95.7 = -6,193.7$. This confirms that $K=4$'s better AIC/BIC reflects an improved statistical fit under formal penalized likelihood, as the additional Gaussian component provides extra mathematical flexibility to capture empirical kurtosis and tail dispersion after accounting for the incremental complexity penalty.
  However, $K=3$ is retained as an **interpretability-based operational choice** rather than the statistical winner. In $K=4$, the intermediate recession rate is divided into two overlapping variance modes ($\mu = -18.94$ m/yr, $\sigma = 33.52$ vs. $\mu = -13.53$ m/yr, $\sigma = 8.40$), offering greater statistical flexibility but without introducing a distinctly separate operational category for downstream use. $K=3$ provides three simpler, readily interpretable operational groups.

#### Final Selected Model Architecture ($K=3$ Rate-Only Operational Model)
* **State 0: Low / Moderate Negative Front-Length Change (53.1% marginal occupancy)**
  * Emission Mean: $\mu = -4.96$ m/yr
  * Variance: $\sigma^2 = 36.92$ (primary unscaled fit, `results/hmm_rate_only_transitions.csv`) / $36.93$ (standardized sensitivity fit, `results/hmm_rate_sensitivity_comparison.csv`) | Std Dev: $\sigma \approx 6.08$ m/yr
  * Empirical Distribution: Mean $-4.89$ m/yr, Median $-4.33$ m/yr, Range $[-26.22, +17.96]$ m/yr
  * Composition: $77.1\%$ negative rates, $14.5\%$ positive rates, $8.4\%$ stationary; only $1.3\%$ rates $< -20$ m/yr.
  * Persistence: $P_{00} = 0.920 \implies$ Mean residence time $E[\tau] = \frac{1}{1 - 0.920} \approx 12.5$ observation cycles.
  * Description: Captures low-to-moderate negative front-length displacement rates.
* **State 1: Elevated Negative Front-Length Change (42.2% marginal occupancy)**
  * Emission Mean: $\mu = -16.11$ m/yr
  * Variance: $\sigma^2 = 470.71$ (primary unscaled fit, `results/hmm_rate_only_transitions.csv`) / $470.81$ (standardized sensitivity fit, `results/hmm_rate_sensitivity_comparison.csv`) | Std Dev: $\sigma \approx 21.70$ m/yr
  * Empirical Distribution: Mean $-16.43$ m/yr, Median $-16.91$ m/yr, Range $[-101.07, +64.22]$ m/yr
  * Composition: $79.4\%$ negative rates, $18.3\%$ positive rates, $2.2\%$ stationary; $42.1\%$ rates $< -20$ m/yr.
  * Persistence: $P_{11} = 0.878 \implies$ Mean residence time $E[\tau] = \frac{1}{1 - 0.878} \approx 8.2$ observation cycles.
  * Description: Captures more negative front-length displacement rates. State 0 and State 1 emission distributions overlap across their shared negative range.
* **State 2: High-Magnitude Front-Length Outliers (4.7% marginal occupancy)**
  * Emission Mean: $\mu = -65.68$ m/yr
  * Variance: $\sigma^2 = 54,667.67$ (primary unscaled fit, `results/hmm_rate_only_transitions.csv`) / $54,676.24$ (standardized sensitivity fit, `results/hmm_rate_sensitivity_comparison.csv`) | Std Dev: $\sigma \approx 233.81$ m/yr
  * Empirical Distribution: Mean $-71.74$ m/yr, Median $-84.70$ m/yr, Range $[-2,993.85, +3,158.34]$ m/yr
  * Composition: $73.1\%$ negative rates, $26.2\%$ positive rates, $0.8\%$ stationary; $70.6\%$ rates $< -20$ m/yr.
  * Persistence: $P_{22} = 0.698 \implies$ Mean residence time $E[\tau] = \frac{1}{1 - 0.698} \approx 3.3$ observation cycles.
  * Distributional Note: State 2 statistically captures rare, high-magnitude front-length observations with very high variance ($\sigma \approx 233.81$ m/yr). While dominated by large negative shifts ($73.1\%$ negative, median $-84.70$ m/yr), its broad distribution also covers positive outlier observations (up to $+3,158$ m/yr, $26.2\%$ of state records). Front-length change rates alone cannot establish underlying physical mechanisms (such as calving, detachment, or surge dynamics); State 2 is treated strictly as an empirical high-magnitude outlier regime.

*Note on Variance Reporting:* The minor variance differences ($470.71$ vs. $470.81$, and $54,667.67$ vs. $54,676.24$) reflect the optimization configuration: $470.71$ and $54,667.67$ are from direct unscaled model fitting, while $470.81$ and $54,676.24$ are obtained by back-transforming standardized models fit with `min_covar=1e-3`. Both configurations yield nearly identical means and transition probabilities.

#### Verified Transition Probability Matrix ($K=3$)
The transition matrix describes estimated probabilities between **consecutive recorded observations** (not necessarily consecutive calendar years):
$$\mathbf{A} = \begin{bmatrix}
0.920 & 0.079 & 0.001 \\
0.085 & 0.878 & 0.037 \\
0.020 & 0.282 & 0.698
\end{bmatrix}$$

* **Observed Sequence Properties:**
  * Direct transitions between State 0 (low/moderate change) and State 2 (high-magnitude outliers) have very low estimated probabilities in consecutive surveys ($P_{0 \to 2} = 0.001$, $P_{2 \to 0} = 0.020$).
  * Transitions between State 0 and State 1 ($P_{0 \to 1} = 0.079$), and between State 1 and State 2 ($P_{1 \to 2} = 0.037$), occur more frequently in the sequence data.
  * Observations following State 2 transition to State 1 with estimated probability $P_{2 \to 1} = 0.282$.
  * *Methodological Caution:* These probabilities reflect empirical transition frequencies between available consecutive survey intervals; they describe statistical properties of the observation series rather than establishing physical causation or a mandatory sequential progression.

---

## Section D: Methodological & Comparative Analysis

### 1. First-Order Markov Chain vs. Hidden Markov Model
Source artifact: `results/markov_chain_evaluation.csv`.

* **Purpose Difference:**
  * **First-Order Markov Chain:** Evaluates sequential state dependence on **directly observed, discretized rate classes**. Tests whether the immediate past observation predicts the next observation.
  * **Hidden Markov Model:** Evaluates **latent continuous front-change regimes** behind noisy observations. Decouples observation noise from underlying terminus motion dynamics.
* **Discretized Markov Chain States ($40,365$ transitions):**
  * State 0: Substantial Retreat ($\text{rate} < -5.0$ m/yr, $59.6\%$ occupancy)
  * State 1: Moderate Retreat / Stable ($-5.0 \le \text{rate} \le 0.0$ m/yr, $23.8\%$ occupancy)
  * State 2: Advance ($\text{rate} > 0.0$ m/yr, $16.6\%$ occupancy)
* **Empirical Transition Matrix ($T$ with Laplace smoothing):**
  $$T = \begin{bmatrix}
  0.757 & 0.163 & 0.080 \\
  0.419 & 0.439 & 0.142 \\
  0.294 & 0.206 & 0.500
  \end{bmatrix}$$
* **Hypothesis Testing (Statistical Test for Sequential State Dependence):**
  * First-order Markov Chain Log-Likelihood: $\text{LL}_{\text{MC}} = -34,750.7$
  * Zero-order Independent Multinomial Baseline: $\text{LL}_{\text{indep}} = -39,293.1$
  * Likelihood Ratio Test: $\Delta G^2 = 2(\text{LL}_{\text{MC}} - \text{LL}_{\text{indep}}) = \mathbf{9,084.7}$ ($\text{df} = 4$, $p < 10^{-10}$).
  * Conclusion: Discretized front-length changes exhibit **statistically significant first-order state dependence** ($\Delta G^2 = 9,084.7, p < 10^{-10}$). Glaciers observed in Substantial Retreat have an estimated $75.7\%$ empirical probability of remaining in that category in the subsequent recorded observation ($E[\tau] = 4.11$ survey intervals).

### 2. Sequence-Gap Sensitivity Analysis
Source artifact: `results/hmm_gap_sensitivity.csv`.

To evaluate how irregular sampling intervals affect HMM parameters, an empirical sensitivity test was conducted on a **strictly near-annual subset** ($\Delta t \le 1.5$ yr; $845$ glaciers, $33,347$ observations, $80.5\%$ of sequence data) against the full dataset:

| Regime | Full Dataset ($N=41,432$) | Near-Annual Subset ($N=33,347$) | Mean Shift ($\Delta \mu$) | Self-Transition Persistence |
| :--- | :---: | :---: | :---: | :---: |
| **State 0 (Low/Mod Recession)** | $\mu = -4.96$ m/yr, $\sigma^2 = 36.92$ | $\mu = -4.60$ m/yr, $\sigma^2 = 34.04$ | $+0.36$ m/yr | $0.920 \to 0.920$ (Identical) |
| **State 1 (Elevated Retreat)** | $\mu = -16.11$ m/yr, $\sigma^2 = 470.71$ | $\mu = -15.21$ m/yr, $\sigma^2 = 382.49$ | $+0.90$ m/yr | $0.878 \to 0.887$ (+0.009) |
| **State 2 (High-Mag Outliers)**  | $\mu = -65.68$ m/yr, $\sigma^2 = 54,667.67$ | $\mu = -58.30$ m/yr, $\sigma^2 = 30,491.75$ | $+7.38$ m/yr | $0.698 \to 0.728$ (+0.030) |

* **Findings & Qualification:**
  * *States 0 and 1 (Core Regimes):* Eliminating multi-year observation gaps causes relatively small shifts in state centers ($< 1.0$ m/yr: $+0.36$ and $+0.90$ m/yr) and nearly identical self-transition persistence ($P_{00}$ identical at $0.920$, $P_{11}$ shifts from $0.878$ to $0.887$).
  * *State 2 (Cadence Sensitivity in the Extreme Tail):* State 2 exhibits noticeable sensitivity to multi-year survey gap removal: its emission mean shifts by $+7.38$ m/yr (from $-65.68$ to $-58.30$ m/yr), its variance drops substantially by $44.2\%$ (from $54,668$ to $30,492$), and its self-persistence increases from $0.698$ to $0.728$. This sensitivity test indicates that while the low/moderate and elevated retreat regimes show relatively small parameter changes, extreme-state parameters are sensitive to observation cadence, reflecting the fact that multi-year aggregation averages out or alters the detection of episodic extreme terminus displacements.

---

## Section E: Results, Interpretation, Limitations & Future Scope

### 1. Core Defensible Findings
1. **Cadence Fitting Vulnerability:** Coupling discrete survey intervals with continuous rates in standard Gaussian HMMs can trigger artificial variance collapse on common measurement intervals; rate-only modeling isolates front-length changes without localized density concentration.
2. **Three Operational Front-Change Regimes:** Global glacier front-length fluctuations are captured across three persistent operational regimes: low/moderate negative rates ($53\%$), elevated negative rates ($42\%$), and high-magnitude outliers ($5\%$).
3. **Statistical Fit vs. Operational Interpretability:** While $K=4$ achieves better (lower) AIC ($339,789.9$) and BIC ($339,988.4$) by capturing heavy-tailed non-Gaussian kurtosis across $41,432$ observations, $K=3$ is retained as an interpretability-based operational choice. $K=3$ avoids dividing intermediate retreat into two overlapping variance modes, preserves simpler actionable groups, and provides an interpretable transition structure.

### 2. Methodological Limitations
1. **Front-Length vs. Mass Balance:** Terminus position change is a 1D spatial adjustment modulated by bedrock geometry, valley confinement, and response time lags. It must **never be equated directly with mass balance** (total volumetric ice loss in m w.e.).
2. **Discrete Survey Artifacts:** Even in rate-only HMMs, observations represent discrete snapshot intervals rather than continuous-time trajectories.
3. **Zero-Inflation:** Stationary front positions ($\text{rate} = 0.0$, $8.4\%$ in State 0) create minor zero-inflation relative to pure Gaussian assumptions.

### 3. Completed Work vs. Future Scope
* **Completed in PBL-I (Preserved):** Supervised regression & classification on tabular WGMS front-variation records (Linear SVR test MAE $20.555$ m/yr; Logistic balanced Macro-F1 $0.431$).
* **Completed in PBL-II (This Milestone):** Unsupervised glacier clustering ($2,482$ glaciers, $k=6$), Gaussian HMM latent regime detection ($1,067$ glaciers, $41,432$ observations, $K=3$), cadence confounding diagnostic, sequence-gap sensitivity validation, and first-order Markov Chain benchmarking.
* **Future Scope (PBL-III / Capstone):** Zero-shot Segment Anything Model (SAM) satellite image segmentation (Sentinel-2/Landsat) to extract automated terminus masks, coupled with a hybrid ensemble (Random Forest + XGBoost soft-voting) to predict operational glacier risk levels without manual boundary delineation.

---

## Complete Slide-by-Slide Presentation Blueprint (10-Slide Deck)

### Slide 1: Title & Evaluation Profile
* **Title:** Glacier Front Length Dynamics & Sequential Regime Analysis
* **Subtitle:** Unsupervised Behavioral Archetyping, Latent Hidden Markov Regimes, and Transition Dynamics (PBL-II Review)
* **Visual:** Clean banner with project metadata; SRM Department of CSE, team members, guide name.
* **Key Content:**
  * Focus: Rigorous unsupervised learning and sequential probabilistic modeling on global glacier front variations.
  * Research Pipeline: WGMS global in-situ database $\to$ Multivariate behavioral clustering $\to$ Latent regime HMM $\to$ Markov dynamics.
* **Takeaway for Audience:** PBL-II bridges static historical baseline regression (PBL-I) with sequential, latent physical regime modeling.

### Slide 2: Problem Statement, Scientific Motivation & Dataset Trace
* **Title:** Scientific Motivation & WGMS Data Pipeline
* **Rubric Focus:** Problem Formulation, Application Domain & Data Preprocessing
* **Visual:** Data pipeline flowchart: Raw FoG ($50,125$) $\to$ Valid rates ($45,644$) $\to$ Clean modeling table ($45,088$ rows, $2,482$ glaciers) $\to$ Sequence subset ($1,067$ glaciers, $41,432$ obs).
* **Key Bullets:**
  * **Application Domain:** Cryospheric monitoring; terminus adjustments provide historical observational records of glacier front fluctuations across diverse mountain ranges.
  * **The Data Challenge:** Non-uniform survey cadence (median $1.00$ yr; range $0.01$ to $270$ yr), heavy-tailed rates ($-2,994$ to $+3,158$ m/yr), $14.08\%$ Tukey outliers on raw displacements ($6,521 / 46,305$ valid obs).
  * **Target Formulation:** Annualized rate $\text{rate} = \Delta L / \Delta t$ (m/yr) decorrelates observation period ($\rho = -0.01$).
* **Takeaway:** Data preprocessing systematically resolved interval confounding and temporal duplicates across $41$ countries.

### Slide 3: Unsupervised Glacier Archetyping (Clustering Methodology)
* **Title:** Behavioral Clustering: Algorithm Comparison & Metrics
* **Rubric Focus:** Unsupervised Algorithm Selection, Metric Evaluation & Justification
* **Visual:** `figures/fig17_clustering_elbow_silhouette.png` (KMeans elbow, Silhouette, and Davies-Bouldin curves).
* **Key Bullets:**
  * **Input Vector:** 8 standardized dynamic features across $2,482$ glaciers (`n_obs`, `median_rate`, `std_rate`, `retreat_frac`, `advance_frac`, `acceleration`, `record_span`, `median_period`). Coordinates (`latitude`, `longitude`) are reserved strictly for spatial projection and mapping in `fig18`, not clustering input features.
  * **Quantitative Evaluation ($k=2..8$):**
    * *KMeans:* Silhouette achieves joint peak at $k=4$ and $k=6$ ($s = 0.301$); $k=6$ achieves lowest Davies–Bouldin index ($DB = 1.108$); Calinski–Harabasz is robust ($CH = 645.4$).
    * *Ward Hierarchical:* Preserves agglomerative tree linkages, yielding silhouette $s = 0.247$ to $0.286$ (peaking at $k=4$).
    * *DBSCAN:* Avoids spherical assumptions, but struggles with non-uniform sampling density ($599$ noise glaciers at $\epsilon=0.66$; at $\epsilon=1.27$ yields 4 clusters with $2,192$ glaciers concentrated in a single dominant cluster and 181 noise points).
* **Takeaway:** Clustering metrics reveal clear geometric trade-offs; KMeans at $k=6$ is selected as an operational compromise to isolate distinct dynamic behaviors, with $k=5$ offering a valid parsimonious alternative.

### Slide 4: Global Glacier Archetypes (KMeans $k=6$ Profiles)
* **Title:** Global Terminus Archetypes & Geographic Distribution
* **Rubric Focus:** Feature Interpretation, Visual Diagnostics & Spatial Representation
* **Visual:** `figures/fig18_glacier_archetypes_geo_scatter.png` (Cluster profile heatmap + global coordinates scatter).
* **Key Bullets:**
  * **Cluster 0 ($n=318$, 12.8%):** *Fluctuating / Advance-Phase Fronts* (median $0.00$ m/yr, advance fraction $50.0\%$, record span $28.0$ yr).
  * **Cluster 1 ($n=449$, 18.1%):** *Sparse Multi-Decadal Records* (mean $1.27$ obs, median $-11.85$ m/yr, median period $40.0$ yr).
  * **Cluster 2 ($n=83$, 3.3%):** *High-Magnitude Retreat with Negative Acceleration* (median $-37.52$ m/yr, rate std $84.92$ m/yr, acceleration $-77.55$ m/yr).
  * **Cluster 3 ($n=54$, 2.2%):** *High Historical Retreat with Strong Deceleration* (median $-59.38$ m/yr, acceleration $+26.17$ m/yr, mean acceleration $+149.04$ m/yr, span $76.5$ yr).
  * **Cluster 4 ($n=1,196$, 48.2%):** *Moderate-Rate Persistent Retreat* (median $-7.01$ m/yr, retreat fraction $94.7\%$, record span $36.0$ yr).
  * **Cluster 5 ($n=382$, 15.4%):** *Long-Span High-Cadence Records* (mean $72.53$ obs, record span $129.0$ yr, median period $1.00$ yr).
* **Takeaway:** Unsupervised clustering groups glaciers by empirical observation history, rate magnitude, and acceleration trajectory without asserting unverified physical forcing mechanisms.

### Slide 5: Methodological Diagnostic: Cadence Confounding in HMMs
* **Title:** Methodological Diagnostic: Cadence Confounding in Continuous HMMs
* **Rubric Focus:** Model Diagnostic, Mathematical Formulations & Parameter Integrity
* **Visual:** `figures/fig19_hmm_state_emissions.png` + Table of bivariate vs. cadence-only variances.
* **Key Bullets:**
  * **The Bivariate Anomaly:** In `rate` + `log_period`, BIC dropped monotonically by $88,000$ points ($227,257 \to 138,962$).
  * **The Mathematical Mechanism:** Gaussian density collapsed onto the discrete annual survey interval ($\Delta t = 1.0 \implies \ln(2) \approx 0.69315$, $\sigma^2 \approx 8.61 \times 10^{-7}$), artificially inflating likelihoods.
  * **Cadence Diagnostic Experiment:** Fitting exclusively on `log_period` produced identical variance collapse ($\sigma^2 \approx 8.60 \times 10^{-7}$, $\text{LL} = +117,237.5$).
  * **Methodological Vulnerability:** Near-zero variance on `log_period` indicates that density concentration on discrete annual survey intervals heavily influenced bivariate fitting, presenting a serious cadence-related fitting issue in standard Gaussian HMMs. Rate-only modeling isolates front-length changes without localized cadence concentration.
* **Takeaway:** Diagnosed localized density concentration on survey intervals as an empirical fitting vulnerability in standard Gaussian HMMs, addressing it via rate-only modeling.

### Slide 6: Rate-Only Gaussian HMM (Sequential Regime Discovery)
* **Title:** Rate-Only Gaussian HMM: Operational Regimes & Transitions
* **Rubric Focus:** Probabilistic Modeling, Latent State Characterization & Convergence
* **Visual:** `figures/fig21_hmm_rate_only_analysis.png` (Emission density distributions & transition probability heatmaps).
* **Key Bullets:**
  * **Model Scope:** $1,067$ glaciers, $41,432$ observations, $D=1$, free parameters $P = (K-1) + K(K-1) + 2K = 14$.
  * **State 0 (53.1%): Low / Moderate Negative Front-Length Change:** $\mu = -4.96$ m/yr, $\sigma \approx 6.08$ m/yr ($\sigma^2 = 36.92$). High persistence between consecutive surveys ($P_{00} = 0.920$, mean residence $12.5$ steps).
  * **State 1 (42.2%): Elevated Negative Front-Length Change:** $\mu = -16.11$ m/yr, $\sigma \approx 21.70$ m/yr ($\sigma^2 = 470.71$). High persistence ($P_{11} = 0.878$, mean residence $8.2$ steps). Statistical distributions of State 0 and State 1 overlap across their shared negative range.
  * **State 2 (4.7%): High-Magnitude Front-Length Outliers:** $\mu = -65.68$ m/yr, $\sigma \approx 233.81$ m/yr ($\sigma^2 = 54,667.67$). High-variance tail regime ($73.1\%$ negative rates, median $-84.70$ m/yr; covers large positive outlier observations up to $+3,158$ m/yr). Front-length change rates alone cannot establish underlying physical causes (e.g., calving, detachment, or surge dynamics).
* **Takeaway:** Rate-only Gaussian HMM identifies three operational statistical regimes of front-length variation; transition probabilities describe observed sequences between consecutive recorded surveys rather than establishing physical causation.

### Slide 7: Defensible Model Selection: Honest $K=3$ vs. $K=4$ Analysis
* **Title:** Model Selection: Operational Choice of $K=3$ vs. $K=4$ Statistical Fit
* **Rubric Focus:** Comparative Model Selection, Parsimony & Trade-off Justification
* **Visual:** Comparison table of $K=3$ vs. $K=4$ parameters, emission centers, and transition topologies.
* **Key Bullets:**
  * **AIC/BIC Reality:** $K=4$ is the statistical model-selection winner, achieving lower AIC ($339,789.9$ vs. $346,061.3$) and lower BIC ($339,988.4$ vs. $346,182.1$, $\Delta\text{BIC} = -6,193.7$).
  * **Incremental Complexity Trade-off:** With $N = 41,432$, the incremental BIC penalty for nine additional free parameters ($\Delta P \ln N = 9 \times \ln(41,432) \approx 95.7$) is substantially smaller than the likelihood gain ($-2\Delta\text{LL} = -6,289.4$). Under formal penalized likelihood, $K=4$'s better information criteria reflect improved statistical fit, as the extra Gaussian component provides mathematical flexibility to capture sample kurtosis and dispersion after accounting for incremental complexity.
  * **Variance Splitting in $K=4$:** In $K=4$, State 1 ($\mu = -18.94$, $\sigma=33.52$) and State 2 ($\mu = -13.53$, $\sigma=8.40$) overlap substantially in location; $K=4$ splits intermediate negative rates into two variance modes rather than introducing a distinctly separate operational category for downstream monitoring.
  * **Operational Selection ($K=3$):** $K=3$ is retained as an interpretability-based operational choice providing three simpler operational categories, low direct transition probability between State 0 and State 2 ($P_{02}=0.001$, $P_{20}=0.020$) across consecutive recorded observations, and high restart stability in standardized space ($\Delta\text{LL} \le 0.0002$). (In native unscaled space, a seed-restart range of $151.21$ was reported by the experiment script, though per-seed log-likelihoods were not persisted in the result CSV).
* **Takeaway:** Demonstrates scientific transparency: selecting an interpretable, operational 3-state model for practical monitoring while explicitly acknowledging $K=4$'s statistical model-selection advantage.

### Slide 8: Sequential Validation: Markov Chain & Gap Sensitivity
* **Title:** Sequential Validation: Empirical Markov Chain & Gap Sensitivity
* **Rubric Focus:** Empirical Baseline Comparison, Sensitivity Analysis & Hypothesis Testing
* **Visual:** `figures/fig22_markov_chain_vs_hmm.png` (Empirical Markov transition matrix & residence time comparison).
* **Key Bullets:**
  * **First-Order Markov Chain ($40,365$ transitions):**
    * States: Substantial Retreat ($< -5$ m/yr, $59.6\%$), Moderate/Stable ($-5$ to $0$ m/yr, $23.8\%$), Advance ($> 0$ m/yr, $16.6\%$).
    * Transition Matrix: $P_{00} = 0.757$ ($E[\tau] = 4.11$ steps), $P_{11} = 0.439$, $P_{22} = 0.500$.
    * Likelihood Ratio Test: $\text{LL}_{\text{MC}} = -34,750.7$ vs. Independent $\text{LL}_{\text{indep}} = -39,293.1 \implies \Delta G^2 = \mathbf{9,084.7}$ ($\text{df}=4, p < 10^{-10}$). Demonstrates statistically significant state dependence over an independent baseline.
  * **Sequence-Gap Sensitivity Test ($845$ near-annual glaciers, $33,347$ obs):**
    * *States 0 & 1 Stability:* Filtering to $\Delta t \le 1.5$ yr shifts state centers by $< 1.0$ m/yr ($+0.36$ and $+0.90$ m/yr), with near-identical persistence ($P_{00} = 0.920 \to 0.920$, $P_{11} = 0.878 \to 0.887$).
    * *State 2 Sensitivity Qualified:* State 2 exhibits noticeable cadence sensitivity: emission mean shifts by $+7.38$ m/yr ($-65.68 \to -58.30$ m/yr), variance drops from $54,668$ to $30,492$ (a $44.2\%$ drop), and persistence shifts from $0.698$ to $0.728$ ($+0.030$), indicating that multi-year intervals alter the estimation of extreme variations.
* **Takeaway:** Confirms sequential state dependence in consecutive recorded observations, demonstrates that core regimes exhibit small parameter shifts under near-annual filtering, and transparently qualifies cadence sensitivity in the high-magnitude outlier tail.

### Slide 9: Technical Synthesis: Clustering vs. HMM vs. Markov Chain
* **Title:** Methodological Synthesis: Complementary Insights
* **Rubric Focus:** Cross-Method Comparison, Incompatible Metrics & Role Clarification
* **Visual:** Structured comparative synthesis matrix table.
* **Key Bullets:**
  * **Clustering ($N=2,482$ glaciers):** Operates across entire multi-decadal histories. Identifies *spatial/behavioral archetypes* (who is retreating fast?).
  * **Hidden Markov Model ($N=41,432$ observations):** Operates on sequential time-steps. Identifies *unobserved front-change regimes and transition pathways* (what dynamic phase is the glacier in now?).
  * **Markov Chain ($N=40,365$ transitions):** Operates on observed thresholded states. Quantifies *observable persistence and baseline transition probabilities* (does history predict the next step?).
  * **Metrics Boundary:** Silhouette/Davies-Bouldin measure static geometric separation; AIC/BIC/LL measure sequential probabilistic fit; LRT measures temporal dependence. They must not be conflated.
* **Takeaway:** Each unsupervised method serves a distinct, complementary analytical purpose in cryospheric monitoring.

### Slide 10: Limitations, Verification Status & Future SAM Vision Roadmap
* **Title:** Limitations, Engineering Integrity & PBL-III Vision
* **Rubric Focus:** Error Analysis, Glaciological Limitations & Future Scope
* **Visual:** Future project pipeline diagram: Satellite Imagery $\to$ Zero-Shot SAM $\to$ Extent Masks $\to$ Hybrid Ensemble Classifier $\to$ Risk Prediction.
* **Key Bullets:**
  * **Scientific Limitations:** Front-length change reflects terminus adjustments, not instantaneous mass balance (volume loss). Observations represent survey intervals, not continuous time.
  * **Engineering Verification:** Patched covars indexing bug; verified all degrees of freedom ($P$); verified restart reproducibility in standardized space ($\Delta\text{LL} \le 0.0457$).
  * **Preserved PBL-I Baseline:** Linear SVR test MAE $20.555$ m/yr remains untouched.
  * **PBL-III Vision:** Replace manual WGMS front mapping with automated Segment Anything Model (SAM) satellite segmentation (Sentinel-2/Landsat), feeding extracted morphological features into hybrid ensemble classifiers.
* **Takeaway:** Rigorous, self-consistent technical foundation ready for independent verification and downstream computer vision integration.

---

## Authoritative Master Numerical Reference Table

Every number below is cross-verified against executable code and stored CSV artifacts in `results/`:

| Dimension / Metric | Verified Value | Source Artifact | Column / Configuration |
| :--- | :--- | :--- | :--- |
| **Total Raw Records** | $50,125$ rows | `data/front_variation.csv` | Total row count |
| **Valid Rate Rows** | $45,644$ rows | `data/front_variation.csv` | Non-null `length_change`, valid `begin_date`, $\Delta t > 0$ |
| **Clean Modeling Table** | $45,088$ rows | `results/modelling_table.csv` | Deduplicated (`series_id == 0`), $29$ columns |
| **Unique Glaciers** | $2,482$ glaciers | `results/modelling_table.csv` | `glacier_id.nunique()` |
| **Countries Represented** | $41$ countries | `results/modelling_table.csv` | `country.nunique()` |
| **Temporal Record Span** | $1540$ to $2025$ ($485$ calendar-year span; $337$ unique observation end years) | `results/modelling_table.csv` | `end_year.min()` to `end_year.max()`; `end_year.nunique() == 337` |
| **Median Survey Interval** | $1.00$ year | `results/modelling_table.csv` | `observation_period_years.median()` |
| **Near-Annual Share ($\le 1.05$ yr)** | $71.296\%$ ($71.3\%$) | `results/modelling_table.csv` | `(observation_period_years <= 1.05).mean()` |
| **Sub-2 Year Share ($\le 2.05$ yr)**| $84.661\%$ ($84.7\%$) | `results/modelling_table.csv` | `(observation_period_years <= 2.05).mean()` |
| **Tukey IQR Outliers** | $6,521$ rows ($14.08\%$) | `data/front_variation.csv` | Evaluated on $46,305$ valid `length_change` rows; $[-60.55, +34.25]$ m |
| **Clustering Dataset Size** | $2,482$ glaciers | `results/glacier_cluster_assignments.csv` | Total row count |
| **KMeans Highest Silhouette ($k=6$)** | $0.3010$ ($0.301$) | `results/clustering_model_evaluation.csv` | `silhouette` where `k == 6` |
| **KMeans Lowest DB Index ($k=6$)** | $1.1076$ ($1.108$) | `results/clustering_model_evaluation.csv` | `davies_bouldin` where `k == 6` |
| **KMeans CH Index ($k=6$)** | $645.39$ ($645.4$) | `results/clustering_model_evaluation.csv` | `calinski_harabasz` where `k == 6` (scan peak across $k=2..8$ is $k=7$: $652.46$) |
| **Ward Best Silhouette ($k=4$)** | $0.2864$ ($0.286$) | `results/clustering_model_evaluation.csv` | `silhouette` where `algorithm == 'Ward'` |
| **DBSCAN Noise Count ($\epsilon=0.66$)**| $599$ glaciers ($24.1\%$) | `results/clustering_model_evaluation.csv` | `noise_count` where `eps == 0.66` ($\epsilon=1.27: 181$) |
| **HMM Eligible Glaciers ($\ge 8$ obs)**| $1,067$ glaciers | `results/hmm_rate_only_evaluation.csv` | `n_glaciers` |
| **HMM Total Observations** | $41,432$ observations | `results/hmm_rate_only_evaluation.csv` | `n_observations` |
| **Rate Mean & Std ($X_{\text{raw}}$)** | Mean $-12.89$, Std $57.00$ m/yr | `scripts/test_rate_hmm_sensitivity.py` | `X_raw.mean()`, `X_raw.std()` |
| **Bivariate Baseline $K=2$ LL / BIC**| $\text{LL} = -113,569.8$, $\text{BIC} = 227,256.6$ | `results/hmm_regime_evaluation.csv` | $K=2$, $P=11$ |
| **Bivariate Baseline $K=3$ LL / BIC**| $\text{LL} = -90,213.5$, $\text{BIC} = 180,639.6$ | `results/hmm_regime_evaluation.csv` | $K=3$, $P=20$ |
| **Bivariate Baseline $K=4$ LL / BIC**| $\text{LL} = -69,316.3$, $\text{BIC} = 138,962.3$ | `results/hmm_regime_evaluation.csv` | $K=4$, $P=31$ |
| **Cadence-Only Singularity Variance**| $\sigma^2 = 8.60 \times 10^{-7}$ | `results/hmm_cadence_diagnostic.csv` | $K=3$, State 2 variance |
| **Rate-Only $K=2$ LL / AIC / BIC** | $\text{LL} = -180,449.6$, $\text{AIC} = 360,913.1$, $\text{BIC} = 360,973.5$ | `results/hmm_rate_only_evaluation.csv` | $K=2$, $P=7$ |
| **Rate-Only $K=3$ LL / AIC / BIC** | $\text{LL} = -173,016.6$, $\text{AIC} = 346,061.3$, $\text{BIC} = 346,182.1$ | `results/hmm_rate_only_evaluation.csv` | $K=3$, $P=14$ (Operational choice) |
| **Rate-Only $K=4$ LL / AIC / BIC** | $\text{LL} = -169,871.9$, $\text{AIC} = 339,789.9$, $\text{BIC} = 339,988.4$ | `results/hmm_rate_only_evaluation.csv` | $K=4$, $P=23$ (Lower AIC/BIC) |
| **$K=4$ Raw Restart Range** | $\Delta\text{LL} = 151.21$ ($[-169871.9, -170023.1]$)* | `scripts/run_pbl2_experiments.py` | Script-reported observation (unscaled rates, seeds [42, 43, 44]; per-seed values not persisted in CSV) |
| **$K=4$ Scaled Restart Range** | $\Delta\text{LL} = 0.0457$ ($[-2359.81, -2359.85]$)| `results/hmm_rate_sensitivity_comparison.csv`| Scaled rates, `min_covar=1e-3` |
| **Rate-Only $K=3$ State 0 Params** | $\mu = -4.96$ m/yr, $\sigma^2 = 36.92$ (unscaled) / $36.93$ (standardized), $\sigma \approx 6.08$ | `results/hmm_rate_only_transitions.csv` / `results/hmm_rate_sensitivity_comparison.csv` | Low/Mod Recession (`from_state == 0`) |
| **Rate-Only $K=3$ State 1 Params** | $\mu = -16.11$ m/yr, $\sigma^2 = 470.71$ (unscaled) / $470.81$ (standardized), $\sigma \approx 21.70$ | `results/hmm_rate_only_transitions.csv` / `results/hmm_rate_sensitivity_comparison.csv` | Elevated Retreat (`from_state == 1`) |
| **Rate-Only $K=3$ State 2 Params** | $\mu = -65.68$ m/yr, $\sigma^2 = 54,667.67$ (unscaled) / $54,676.24$ (standardized), $\sigma \approx 233.81$ | `results/hmm_rate_only_transitions.csv` / `results/hmm_rate_sensitivity_comparison.csv` | High-Mag Outliers (`from_state == 2`) |
| **Rate-Only $K=3$ Occupancies** | S0: $53.1\%$, S1: $42.2\%$, S2: $4.7\%$ | `results/hmm_rate_only_evaluation.csv` | `state_occupancies` column |
| **Rate-Only $K=3$ Transitions** | $P_{00}=0.920, P_{11}=0.878, P_{22}=0.698$ | `results/hmm_rate_only_transitions.csv` | Diagonal entries |
| **Gap Sensitivity Sample Size** | $845$ glaciers, $33,347$ observations | `results/hmm_gap_sensitivity.csv` | `subset == 'near_annual_period_le_1.5'`|
| **Gap Sensitivity Core Shifts (S0/S1)**| $\Delta\mu < 1.0$ m/yr ($+0.36, +0.90$ m/yr) | `results/hmm_gap_sensitivity.csv` | S0/S1 stable ($P_{00}=0.920 \to 0.920$) |
| **Gap Sensitivity State 2 Shifts**| $\Delta\mu = +7.38$ m/yr, $\sigma^2: 54,668 \to 30,492$ | `results/hmm_gap_sensitivity.csv` | State 2 sensitivity ($P_{22}: 0.698 \to 0.728$) |
| **Markov Chain Transitions** | $40,365$ transitions | `results/markov_chain_evaluation.csv` | `total_transitions` |
| **Markov Chain Log-Likelihood** | $\text{LL}_{\text{MC}} = -34,750.7$ | `results/markov_chain_evaluation.csv` | `ll_markov_chain` |
| **Independent Baseline LL** | $\text{LL}_{\text{indep}} = -39,293.1$ | `results/markov_chain_evaluation.csv` | `ll_independent_baseline` |
| **Markov Chain LRT Statistic** | $\Delta G^2 = 9,084.7$ ($\text{df}=4, p < 10^{-10}$) | `results/markov_chain_evaluation.csv` | `likelihood_ratio_statistic` |
| **Substantial Retreat Persistence** | $P_{00} = 0.757 \implies E[\tau] = 4.11$ steps | `results/markov_chain_evaluation.csv` | `residence_times_steps[0]` |

---

## Recommended Figures & Visual Asset Catalog

All figures exist in high-resolution PNG format in `figures/`:

| Figure ID & File Path | Slide Title / Context | Visual Elements & Architecture | Core Takeaway Demonstrated |
| :--- | :--- | :--- | :--- |
| **`figures/fig17_clustering_elbow_silhouette.png`** | Slide 3: Clustering Methodology | 3-panel diagnostic plot: (A) KMeans Inertia Elbow curve, (B) Silhouette score vs. $k$ (KMeans vs. Ward), (C) Davies–Bouldin index vs. $k$. | KMeans peaks at $k=6$ for silhouette ($s=0.301$) and DB ($1.108$); illustrates geometric metric trade-offs against Ward. |
| **`figures/fig18_glacier_archetypes_geo_scatter.png`** | Slide 4: Glacier Archetypes | 2-panel figure: (A) Profile heatmap (median feature z-scores across clusters), (B) Global geographic scatter colored by cluster. | Illustrates global behavioral archetypes; displays geographic distribution across the six feature-based clusters (e.g., prominent European Alpine presence in Cluster 5, high-magnitude negatively accelerating records in Cluster 2). |
| **`figures/fig19_hmm_state_emissions.png`** | Slide 5: Cadence Confounding | Multi-panel emission histograms for $K=2, 3, 4$ bivariate models with fitted Gaussian curves and vertical mean lines. | Visually reveals Gaussian density collapse onto the annual survey spike ($\ln(2)$), exposing cadence confounding. |
| **`figures/fig20_hmm_transition_regimes_matrix.png`** | Supporting Slide: Bivariate Baseline | Annotated heatmaps of transition probability matrices for bivariate $K=2, 3, 4$ models with BIC labels. | Demonstrates transition structure under cadence confounding prior to rate-only correction. |
| **`figures/fig21_hmm_rate_only_analysis.png`** | Slide 6 & 7: Rate-Only HMM & Model Selection | 6-panel composite: Top row displays emission PDFs vs. empirical rate histograms; bottom row displays transition matrices for $K=2, 3, 4$. | Demonstrates three operational regimes in $K=3$; shows that $K=4$ splits intermediate rates into two overlapping variance modes ($-18.9$ vs $-13.5$ m/yr). |
| **`figures/fig22_markov_chain_vs_hmm.png`** | Slide 8: Sequential Validation | 2-panel figure: (A) Empirical first-order transition matrix heatmap ($N=40,365$), (B) Marginal occupancy vs. residence times bar chart. | Provides empirical statistical evidence of sequential dependence ($\Delta G^2 = 9,084.7$); highlights 4.11-interval retreat persistence. |

---

## Faculty Defense Q&A Cheatsheet (Tough Evidence-Backed Answers)

### Q1: "Why did you choose K=3 when K=4 has lower AIC and lower BIC?"
* **Evidence-Based Answer:**  
  "Under formal penalized likelihood, $K=4$ is the statistical model-selection winner, achieving lower AIC ($339,789.9$ vs $346,061.3$) and lower BIC ($339,988.4$ vs $346,182.1$, a reduction of $6,193.7$). We explicitly acknowledge this statistical property. In a sample of $N = 41,432$, the incremental BIC penalty for nine additional free parameters ($\Delta P \ln N = 9 \times \ln(41,432) \approx 95.7$) is substantially smaller than the likelihood gain ($-2\Delta\text{LL} = -6,289.4$). This reflects an improved statistical fit after accounting for the incremental complexity penalty, primarily because the additional Gaussian component provides extra mathematical flexibility to accommodate the non-Gaussian kurtosis and dispersion of empirical front rates. However, $K=3$ is retained as an **interpretability-based operational choice** for practical monitoring. When inspecting $K=4$, State 1 ($\mu = -18.94$, $\sigma = 33.52$) and State 2 ($\mu = -13.53$, $\sigma = 8.40$) overlap substantially in location, splitting intermediate negative rates into two variance modes rather than introducing a distinctly separate operational category for downstream use. Furthermore, in native unscaled space, a restart range of $151.21$ was reported by the experiment script (though per-seed log-likelihoods were not persisted in the result CSV), whereas standardized sensitivity experiments with min_covar=1e-3 showed high stability ($\Delta\text{LL} \le 0.0457$). $K=3$ is chosen as a simpler, interpretable operational model, providing three clear operational categories, an observed sequence structure with low direct switching between States 0 and 2 in consecutive observations ($P_{02}=0.001$, $P_{20}=0.020$), and high restart stability in standardized space ($\Delta\text{LL} \le 0.0002$)."

### Q2: "Why can't you include the observation period in your HMM to handle irregular sampling?"
* **Evidence-Based Answer:**  
  "We evaluated coupling observation periods in our bivariate baseline (`rate` + `log_period`), and it uncovered a serious **observation cadence fitting vulnerability**. Because $71.3\%$ of field measurements represent annual surveys ($\Delta t = 1.0 \implies \ln(1 + \Delta t) \approx 0.69315$), continuous Gaussian mixtures collapse onto this discrete spike. In our $K=3$ cadence diagnostic, the emission variance on `log_period` collapsed to $\sigma^2 \approx 8.60 \times 10^{-7}$, artificially inflating the log-likelihood to $+117,237.5$ and driving BIC down by $88,000$ points. The continuous density concentrated heavily on the measurement interval protocol rather than front dynamics. While this does not rule out cadence coupling under other non-Gaussian or discrete-time architectures, in standard Gaussian HMMs rate-only modeling isolates front-length changes without localized density collapse. In our sequence-gap sensitivity test on $845$ strictly near-annual glaciers ($\Delta t \le 1.5$ yr), core regimes (States 0 and 1) exhibited small shifts ($< 1.0$ m/yr; $P_{00}$ identical at $0.920$), while State 2 showed noticeable cadence sensitivity ($\Delta\mu = +7.38$ m/yr, variance dropping by $44.2\%$, persistence $0.698 \to 0.728$), confirming that extreme-tail parameters are sensitive to observation intervals."

### Q3: "Does State 2 in your HMM represent glacier surging or calving collapse?"
* **Evidence-Based Answer:**  
  "Neither can be asserted as an established physical or causal mechanism from 1D front-length rates alone. In glaciology, a 'surge' strictly refers to rapid dynamic ice advance, whereas State 2 is predominantly negative ($73.1\%$ retreat, median $-84.70$ m/yr). Rather than applying unsupported physical labels like 'surge', 'calving collapse', or 'frontal detachment', we describe State 2 neutrally as a **High-Magnitude / Heavy-Tailed Front-Length Outlier Regime** ($\mu = -65.68$ m/yr, $\sigma \approx 233.81$ m/yr; $\sigma^2 = 54,667.67$). Because of its large emission spread, it statistically covers the extreme tails of the empirical rate distribution—including both high-magnitude negative displacements and rare episodic large positive rates (up to $+3,158$ m/yr, $26.2\%$ of State 2 observations). The front-length change rate alone cannot establish the underlying physical cause, so State 2 is treated strictly as an empirical statistical outlier regime."

### Q4: "How does your clustering compare to your HMM? Why do both?"
* **Evidence-Based Answer:**  
  "Clustering and HMM address two completely different dimensions of cryospheric monitoring and must not be compared using the same metrics:
  * **Clustering ($N=2,482$ glaciers):** Operates on static, multi-decadal aggregated features. It answers the question: *'What type of glacier observation record is this?'* (e.g., long-span high-cadence records vs. high-magnitude negatively accelerating retreat).
  * **HMM ($N=41,432$ observations):** Operates sequentially across time steps. It answers the question: *'What operational front-change regime is this glacier experiencing in the current observation interval, and what is the transition probability to another regime in the next recorded survey?'*
  * Silhouette and Davies-Bouldin measure geometric feature space partitioning; AIC and BIC measure sequential probabilistic predictive fit. Both are required for a comprehensive monitoring framework."

### Q5: "How does this connect to your future Segment Anything Model (SAM) project?"
* **Evidence-Based Answer:**  
  "In PBL-I and PBL-II, all modeling was performed on tabular historical terminus records from the WGMS FoG database, which rely on manual, labor-intensive in-situ staking and aerial mapping. In PBL-III, we introduce zero-shot foundation models—specifically Meta's Segment Anything Model (SAM)—to eliminate manual mapping. SAM will segment glacier terminus outlines directly from multi-sensor satellite imagery (Sentinel-2, Landsat). The temporal change in these SAM-derived masks will generate automated terminus velocity and area features, which will feed directly into our hybrid ensemble classifiers to predict operational risk categories in real time."

---

## Official Rubric-to-Evidence Verification Checklist

The evidence checklist is mapped directly to the **five official PBL-II rubric evaluation criteria**:

| Official PBL-II Rubric Criterion | Evaluated Component & Deliverables | Authoritative Evidence & Verified Artifacts | Status |
| :--- | :--- | :--- | :---: |
| **Criterion 1: Problem Formulation, Objectives & Preprocessing Pipeline** | • Domain motivation & glaciological significance.<br>• Multi-table data fusion & primary key integrity.<br>• Cleaning trace, deduplication, and annualized rate derivation ($\text{rate} = \Delta L / \Delta t$).<br>• Outlier policy and sequence subset selection ($\ge 8$ obs). | • [PBL2_Technical_Report.md §1](file:///c:/Users/LENOVO/OneDrive/Desktop/ML%20Project/PBL2_Technical_Report.md#L8-L33)<br>• `results/modelling_table.csv` ($45,088$ rows, $2,482$ glaciers, $41$ countries, $29$ columns)<br>• Sequence subset: $1,067$ glaciers, $41,432$ obs ($91.89\%$) | **Evidence assembled; PPT coverage pending** |
| **Criterion 2: Unsupervised Learning & Clustering Implementation & Evaluation** | • 8-dimensional input matrix (strictly dynamic behavioral/survey features; coordinates reserved for mapping) & z-score standardization.<br>• Multi-algorithm benchmarking (K-Means $k=2..8$, Ward Hierarchical, DBSCAN).<br>• Objective metric trade-offs (Silhouette, Davies–Bouldin, Calinski–Harabasz).<br>• Glacier archetype profiling & global geographic mapping. | • `results/clustering_model_evaluation.csv` ($17$ configurations)<br>• `results/glacier_cluster_assignments.csv` ($2,482$ glaciers)<br>• `figures/fig17_clustering_elbow_silhouette.png`<br>• `figures/fig18_glacier_archetypes_geo_scatter.png` | **Evidence assembled; PPT coverage pending** |
| **Criterion 3: Sequential Latent State Modeling (Hidden Markov Models & Diagnostics)** | • Probabilistic formulation: Gaussian HMM on front-length change rates ($D=1$).<br>• Cadence confounding discovery & diagnostic singularity experiment ($\sigma^2 \sim 10^{-7}$).<br>• Implementation fixes: covars extraction and parameter count formulation ($P$).<br>• Model selection trade-offs: $K=4$ AIC/BIC vs. $K=3$ operational choice & restart stability reconciliation. | • `results/hmm_cadence_diagnostic.csv`<br>• `results/hmm_rate_only_evaluation.csv` ($K \in \{2, 3, 4\}$)<br>• `results/hmm_rate_only_transitions.csv`<br>• `results/hmm_rate_sensitivity_comparison.csv`<br>• `figures/fig19_hmm_state_emissions.png`<br>• `figures/fig21_hmm_rate_only_analysis.png` | **Evidence assembled; PPT coverage pending** |
| **Criterion 4: Comparative Performance Analysis & Sequential Baseline Benchmarking** | • Empirical 1st-order Markov Chain on observable states ($40,365$ transitions).<br>• Formal Likelihood Ratio Test vs. independent baseline ($\Delta G^2 = 9,084.7, p < 10^{-10}$).<br>• Sequence-gap sensitivity analysis across near-annual subset ($\Delta t \le 1.5$ yr).<br>• Accurate qualification of extreme State 2 cadence shifts ($\Delta\mu = +7.38$ m/yr). | • `results/markov_chain_evaluation.csv`<br>• `results/hmm_gap_sensitivity.csv` ($845$ glaciers, $33,347$ obs)<br>• `figures/fig22_markov_chain_vs_hmm.png`<br>• Residence times & persistence analysis | **Evidence assembled; PPT coverage pending** |
| **Criterion 5: Glaciological Interpretation, Limitations & Future Scope** | • Neutral front-change rate descriptions (replacing unsupported causal labels).<br>• Boundary distinction: terminus length change vs. volumetric mass balance.<br>• Methodological synthesis across static clustering, HMM, and Markov Chain.<br>• Preservation of frozen PBL-I baselines (Linear SVR MAE $20.555$ m/yr).<br>• PBL-III / Capstone roadmap: Zero-shot SAM satellite segmentation + hybrid ensemble risk prediction. | • [PBL2_Technical_Report.md §4, §9](file:///c:/Users/LENOVO/OneDrive/Desktop/ML%20Project/PBL2_Technical_Report.md#L84-L125)<br>• Slide 9 & Slide 10 blueprints<br>• `Glacier_Growth_Monitoring_PBL_Deck (1).pdf`<br>• Full reproducibility commands in `scripts/` | **Evidence assembled; PPT coverage pending** |

---
*End of Authoritative PBL-II Presentation Preparation Brief (`PBL2_PPT_HANDOFF.md`). All values, source filenames, and slide blueprints are frozen and ready for slide creation.*
