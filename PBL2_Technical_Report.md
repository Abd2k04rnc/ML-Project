# PBL-II: Unsupervised Learning & Sequential Regime Analysis for Glacier Front-Length Dynamics
**Comprehensive Technical Audit, Methodological Corrections, and Experimental Validation**  
*Department of Computer Science & Engineering | Machine Learning Project Reference*  
*Workspace:* `C:\Users\LENOVO\OneDrive\Desktop\ML Project\`  

---

## 1. Executive Summary & Objective

This document reports the rigorous audit, methodological corrections, and validation experiments completed for **PBL-II** (Glacier Clustering, Latent Regime Hidden Markov Models, and Markov Dynamics). 

### Key Findings & Deliverables:
1. **Critical Bug Fixes Verified**:
   * Resolved the covariance indexing defect where diagonal covariances in `hmmlearn` were accessed via structural off-diagonal zeros, erroneously yielding `emission_var_log_period = 0.0`.
   * Corrected degrees of freedom for AIC/BIC model selection by incorporating initial state probabilities ($K - 1$).
   * Diagnosed the $K=3$ convergence warning: an infinitesimal negative log-likelihood step ($\Delta = -0.00394$) caused by floating-point regularization when features spanned 5 orders of magnitude in variance.
2. **Methodological Diagnostic (Bivariate vs. Rate-Only HMM)**:
   * Demonstrated that the bivariate baseline (`rate` + `log_period`) suffers from **observation cadence confounding**: near-zero variance on annual surveys ($\Delta t = 1.0\text{ yr} \implies \ln(2) \approx 0.69315$, $\sigma^2 \sim 10^{-6}$) caused artificial Gaussian density singularities, inflating log-likelihoods and generating unphysical BIC drops.
   * Executed a dedicated **Cadence-Only Diagnostic**, proving that cadence alone produces this variance collapse ($\sigma^2 = 8.6 \times 10^{-7}$).
   * Executed a **Rate-Only Gaussian HMM ($K \in \{2, 3, 4\}$)** across 3 independent initializations, isolating true glaciological front-length change dynamics.
3. **Temporal Sampling & Sensitivity Validation**:
   * Evaluated sequence gaps across 41,432 observations (1,067 glaciers): 71.3% are near-annual ($\le 1.05$ yr) and 84.7% are $\le 2.05$ yr.
   * Conducted a **Sequence-Gap Sensitivity Test** on 845 strictly near-annual glaciers ($\Delta t \le 1.5$ yr; 33,347 observations). State emission means shifted by $< 1.0$ m/yr for States 0 and 1; State 0 self-transition persistence remained 0.920 in both datasets, while States 1 and 2 changed to 0.887 and 0.728. This supports robustness of the main physical regimes while qualifying the extreme-state sensitivity.
4. **First-Order Markov Chain Baseline**:
   * Established an empirical 1st-order Markov Chain on observable front-length fluctuation regimes (Substantial Retreat, Moderate Retreat/Stable, Advance).
   * Proved significant temporal memory over an independent baseline ($\Delta G^2 = 9,084.7$, df=4, $p < 10^{-10}$), with Substantial Retreat exhibiting high persistence ($P_{00} = 0.757$, mean residence time $\approx 4.11$ observation periods).
5. **Defensible Model Selection**:
   * **$K=3$ Rate-Only Gaussian HMM** is selected as the most defensible, parsimonious operational model. While $K=4$ achieves mathematically lower AIC/BIC by fitting non-Gaussian heavy tails in 41,432 observations, $K=3$ avoids variance-splitting state overlap and has near-identical restart results in the saved sensitivity analysis (scaled LL range $0.0002$), while cleanly distinguishing:
     * **Regime 0 (53.1%)**: Low/Moderate Recession ($\mu = -4.96$ m/yr, $\sigma = 6.08$ m/yr, $P_{00} = 0.920$)
     * **Regime 1 (42.2%)**: Elevated/Accelerated Retreat ($\mu = -16.11$ m/yr, $\sigma = 21.70$ m/yr, $P_{11} = 0.878$)
     * **Regime 2 (4.7%)**: Extreme Frontal Collapse & Calving Outliers ($\mu = -65.68$ m/yr, $\sigma = 233.81$ m/yr, $P_{22} = 0.698$)

---

## 2. Audit of Confirmed Bugs & Code Corrections

### 2.1 Covariance Extraction Defect
* **Diagnosis**: In `hmmlearn.hmm.GaussianHMM(covariance_type='diag')`, `model.covars_` is stored as an array of shape `(K, D, D)` or `(K, D)`. In the original script, calling `.ravel()` and indexing `v[1]` accessed the structural off-diagonal zero element ($cov_{0,1} = 0$) rather than the variance of the second feature.
* **Correction**: Extracted diagonal elements explicitly via `np.diag(cov_s) if cov_s.ndim == 2 else cov_s` and `float(cov_s[0, 0] if cov_s.ndim == 2 else cov_s[0])` for 1D models.
* **Verification**: In `results/hmm_transition_matrices.csv`, variances now reflect true positive values (e.g. $8.61 \times 10^{-7}$ for cadence in State 0).

### 2.2 Model Selection Degrees of Freedom ($P$)
* **Diagnosis**: Parameter counts omitted initial state probabilities ($K - 1$).
* **Correction**: Free parameter count formulated as:
  $$P = (K - 1) + K(K - 1) + 2KD$$
  * For Bivariate ($D=2$): $K=2 \implies 11$, $K=3 \implies 20$, $K=4 \implies 31$.
  * For Rate-Only ($D=1$): $K=2 \implies 7$, $K=3 \implies 14$, $K=4 \implies 23$.

### 2.3 Convergence Warning Analysis ($K=3$)
* **Diagnosis**: In `validate_hmm.py`, $K=3$ printed:
  `Model is not converging. Current: -90213.49707468152 is not greater than -90213.49313423615. Delta is -0.0039404453709721565`
  Yet `converged = True` was reported.
* **Explanation**: The change in log-likelihood ($|\Delta| \approx 0.0039$) satisfied the convergence threshold (`tol = 1e-3`), but the negative sign triggered `hmmlearn`'s non-monotonicity warning. This occurred because unstandardized `rate` ($\sigma^2 \approx 3,250$) and `log_period` ($\sigma^2 \approx 0.25$) forced the M-step to operate near floating-point precision limits.
* **Verification**: In the Rate-Only HMM, variances are balanced on a single physical scale; the saved sensitivity run reports the selected fits as converged and monotonic, with the K=3 restart range only $0.0002$ in scaled log-likelihood.

---

## 3. Experimental Results: Bivariate Baseline vs. Rate-Only HMM

### 3.1 Model Evaluation Comparison Table

| Model Specification | Features | $K$ | Free Params ($P$) | Log-Likelihood | AIC | BIC | Converged | Stability (LL Range) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bivariate Baseline** | `rate` + `log_period` | 2 | 11 | -113,569.8 | 227,161.7 | 227,256.6 | True | 0.00 |
| **Bivariate Baseline** | `rate` + `log_period` | 3 | 20 | -90,213.5 | 180,467.0 | 180,639.6 | True | 0.00 |
| **Bivariate Baseline** | `rate` + `log_period` | 4 | 31 | -69,316.3 | 138,694.7 | 138,962.3 | True | 0.00 |
| **Rate-Only (Physical)** | `rate` | 2 | 7 | -180,449.6 | 360,913.1 | 360,973.5 | True | 0.0000 |
| **Rate-Only (Physical) ★**| `rate` | **3** | **14** | **-173,016.6** | **346,061.3** | **346,182.1** | **True** | **0.0002** |
| **Rate-Only (Physical)** | `rate` | 4 | 23 | -169,871.9 | 339,789.9 | 339,988.4 | True | 151.21 (raw) / 0.0457 (scaled) |

*Note 1 (Bivariate Collapse): In the bivariate baseline, BIC decreases monotonically ($227,257 \to 180,640 \to 138,962$) because of Gaussian density collapse onto the discrete annual measurement cadence ($\ln(2)$), not genuine physical regime complexity.*  
*Note 2 (K=4 Stability Reconciled): In native unscaled feature space (`scripts/run_pbl2_experiments.py`), K=4 exhibits a restart range of **151.21** across seeds [42, 43, 44] because seed 43 is trapped in a suboptimal local minimum ($\text{LL} = -170,023.14$ vs $-169,871.93$). When standard z-score normalization and a covariance safeguard (`min_covar=1e-3`) are applied (`scripts/test_rate_hmm_sensitivity.py`), the optimization surface regularizes and all three restarts converge to within **0.0457** scaled log-likelihood ($\text{LL}_{\text{scaled}} \in [-2359.85, -2359.81]$).*

---

## 4. Methodological Findings: Cadence Artifacts vs. Physical Regimes

### 4.1 Cadence-Only Diagnostic Findings
Fitting a 1D Gaussian HMM exclusively on `log_period` confirmed:
* **$K=2$ Cadence Model**: State 0 isolates exact 1-year surveys ($\mu = 0.6931 \approx \ln(2)$, $\sigma^2 = 1.10 \times 10^{-6}$). State 1 captures multi-year surveys ($\mu = 1.1063 \approx 2.02$ yr, $\sigma^2 = 0.483$). Log-likelihood is $+94,922.5$.
* **$K=3$ Cadence Model**: State 2 collapses further to $\sigma^2 = 8.6 \times 10^{-7}$. Log-likelihood reaches $+117,237.5$.
* **Glaciological Consequence**: In front-length records, glaciologists perform either annual terminus mapping or decadal geodetic surveys. When `log_period` is included unstandardized in a Gaussian HMM, the latent states separate **survey protocols**, not glaciological behavior.

### 4.2 Rate-Only State Interpretation ($K=3$, Selected Model)
The rate-only model recovers coherent, physically meaningful regimes in front-length change rate (m/yr):

1. **State 0: Moderate Front-Length Recession (53.1% occupancy)**
   * $\mu = -4.96$ m/yr, $\sigma = 6.08$ m/yr ($\sigma^2 = 36.92$).
   * Empirical distribution: Mean = -4.89 m/yr, Median = -4.33 m/yr, Range = [-26.22, +17.96] m/yr (77.1% retreat, 14.5% advance, 8.4% stationary).
   * High persistence ($P_{00} = 0.920$, mean residence time $\approx 12.5$ steps).
   * Represents standard background terminus recession under contemporary climate forcing.
2. **State 1: Elevated / Accelerated Terminus Retreat (42.2% occupancy)**
   * $\mu = -16.11$ m/yr, $\sigma = 21.70$ m/yr ($\sigma^2 = 470.71$).
   * Empirical distribution: Mean = -16.43 m/yr, Median = -16.91 m/yr, Range = [-101.07, +64.22] m/yr (79.4% retreat, 18.3% advance, 2.2% stationary; 42.1% rates < -20 m/yr).
   * High persistence ($P_{11} = 0.878$, mean residence time $\approx 8.2$ steps).
   * Represents prolonged periods of accelerated frontal ablation or enhanced terminus recession.
3. **State 2: Extreme Dynamic Collapse & Calving Outliers (4.7% occupancy)**
   * $\mu = -65.68$ m/yr, $\sigma = 233.81$ m/yr ($\sigma^2 = 54,667.67$).
   * Empirical distribution: Mean = -71.74 m/yr, Median = -84.70 m/yr, Range = [-2,993.85, +3,158.34] m/yr (73.1% retreat, 26.2% advance, 0.8% stationary; 70.6% rates < -20 m/yr).
   * Moderate persistence ($P_{22} = 0.698$, mean residence time $\approx 3.3$ steps).
   * Captures heavy-tailed, non-Gaussian front-length dynamics. In glaciology, "surge" refers strictly to rapid terminus advance (+), whereas State 2 is overwhelmingly dominated by catastrophic negative terminus displacement (73.1% retreat, median -84.7 m/yr) representing rapid iceberg calving, frontal detachment, or collapse. Rare episodic surge advances (+3,158 m/yr max, 26.2% positive) are absorbed into its heavy tail.

```
Transition Probability Matrix (K=3 Rate-Only):
              To State 0     To State 1     To State 2
From State 0:    0.920          0.079          0.001
From State 1:    0.085          0.878          0.037
From State 2:    0.020          0.282          0.698
```
*Note the transition topology: Direct transitions between State 0 and State 2 are virtually absent ($0.001$ and $0.020$). Glaciers escalate from Moderate Recession to Extreme Collapse primarily through State 1 ($P_{0 \to 1} = 0.079$, $P_{1 \to 2} = 0.037$).*

### 4.3 Defensible Model Selection: Why $K=3$ is Selected over $K=4$
From an uncritical statistical perspective, $K=4$ achieves lower AIC ($339,789.9$ vs $346,061.3$) and lower BIC ($339,988.4$ vs $346,182.1$, $\Delta\text{BIC} = -6,193.7$). However, glaciological and methodological analysis conclusively establishes **$K=3$ as the defensible, superior model**:

1. **Large-Sample Statistical Artifact**: In large datasets ($N = 41,432$), standard BIC penalties ($P \ln N = 23 \times 10.63 \approx 244.5$) are orders of magnitude smaller than the log-likelihood gain ($\Delta\text{LL} = +3,144.7$) obtained simply by adding a Gaussian component to fit non-Gaussian kurtosis and fat tails in rate data. BIC will continue to decrease for $K=5, 6, \dots$ without indicating genuine glaciological regimes.
2. **State Redundancy & Variance-Mode Splitting in $K=4$**:
   * State 0: $\mu = -2.78$ m/yr, $\sigma = 4.99$ m/yr (38.8% occupancy)
   * State 1: $\mu = -18.94$ m/yr, $\sigma = 33.52$ m/yr (25.8% occupancy)
   * State 2: $\mu = -13.53$ m/yr, $\sigma = 8.40$ m/yr (33.1% occupancy)
   * State 3: $\mu = -87.13$ m/yr, $\sigma = 316.67$ m/yr (2.4% occupancy)
   * Notice that State 1 ($\mu = -18.94$, median $-19.40$) and State 2 ($\mu = -13.53$, median $-13.01$) severely overlap in location. Rather than identifying a separate physical regime, $K=4$ splits the intermediate retreat class into two overlapping variance modes (a narrow core $\sigma = 8.40$ and a wider envelope $\sigma = 33.52$).
3. **Restart Sensitivity in Native Space**: In native unscaled observation space, $K=4$ suffers from optimization instability ($\Delta\text{LL} = 151.21$ across seeds, with seed 43 trapped at $-170,023.14$), whereas $K=3$ converges identically ($\Delta\text{LL} \le 0.0002$).
4. **Parsimonious Transition Topology**: $K=3$ preserves a strictly ordered glaciological escalation topology ($0 \to 1 \to 2$, with direct $0 \leftrightarrow 2$ transitions near zero). $K=4$ fractures this clean sequential progression without glaciological justification.

---

## 5. Sequence-Gap Sensitivity Analysis

To test whether irregular sampling intervals bias the HMM transition probabilities, we isolated a **strictly near-annual subset** ($\Delta t \le 1.5$ yr; 845 glaciers, 33,347 observations, 80.5% of data).

| State | Full Dataset ($N=41,432$) | Near-Annual Subset ($N=33,347$) | Mean Shift ($\Delta \mu$) | Self-Transition Persistence |
| :--- | :---: | :---: | :---: | :---: |
| **State 0 (Moderate)** | $\mu = -4.96$ m/yr, $\sigma^2 = 36.92$ | $\mu = -4.60$ m/yr, $\sigma^2 = 34.04$ | $+0.36$ m/yr | $0.920 \to 0.920$ (Identical) |
| **State 1 (Elevated)** | $\mu = -16.11$ m/yr, $\sigma^2 = 470.71$ | $\mu = -15.21$ m/yr, $\sigma^2 = 382.49$ | $+0.90$ m/yr | $0.878 \to 0.887$ (+0.009) |
| **State 2 (Extreme)**  | $\mu = -65.68$ m/yr, $\sigma^2 = 54,667.67$ | $\mu = -58.30$ m/yr, $\sigma^2 = 30,491.75$ | $+7.38$ m/yr | $0.698 \to 0.728$ (+0.030) |

**Conclusion**: Eliminating multi-year observation gaps shifts the state means by $< 1.0$ m/yr for States 0 and 1. State 0 self-persistence is unchanged at $0.920$; States 1 and 2 increase from $0.878$ to $0.887$ and from $0.698$ to $0.728$, respectively. The rate-only transition dynamics remain qualitatively stable, but the extreme state is more sensitive to cadence filtering.

---

## 6. First-Order Markov Chain Baseline

To meet the comparative sequential requirement, an empirical first-order Markov Chain was computed on observable front-length motion regimes:
* **State 0: Substantial Retreat** ($\text{rate} < -5.0$ m/yr)
* **State 1: Moderate Fluctuation / Stable** ($-5.0 \le \text{rate} \le 0.0$ m/yr)
* **State 2: Advance / Readvance** ($\text{rate} > 0.0$ m/yr)

Across $40,365$ consecutive observed transitions:
* **Empirical Transition Matrix**:
  $$T = \begin{bmatrix} 0.757 & 0.163 & 0.080 \\ 0.419 & 0.439 & 0.142 \\ 0.294 & 0.206 & 0.500 \end{bmatrix}$$
* **Log-Likelihood Comparison**:
  * 1st-Order Markov Chain: $\text{LL}_{\text{MC}} = -34,750.7$
  * 0th-Order Independent Multinomial: $\text{LL}_{\text{indep}} = -39,293.1$
  * Likelihood Ratio Test: $\Delta G^2 = 2(\text{LL}_{\text{MC}} - \text{LL}_{\text{indep}}) = 9,084.7$ (df = 4, $p < 10^{-10}$).
* **Regime Persistence**:
  * Substantial Retreat displays strong inertia ($E[\text{residence}] = \frac{1}{1 - 0.757} \approx 4.11$ observation cycles).
  * Glaciers in advance have only moderate persistence ($E[\text{residence}] \approx 2.00$ cycles) and a 29.4% probability of reverting directly to substantial retreat.

---

## 7. Audit of Clustering Results (Glacier Archetypes)

The clustering results in `results/clustering_model_evaluation.csv` and `results/glacier_cluster_assignments.csv` were verified:
* **Sample Size**: 2,482 glaciers clustered across 8 behavioral features derived from `modelling_table.csv` and metadata.
* **Algorithm Comparison**:
  * **K-Means ($k=2..8$)**: Silhouette score peaks at $k=6$ ($s = 0.307$, $DB = 1.148$, $CH = 601.2$). $k=5$ offers comparable separation ($s = 0.294$, $CH = 611.8$).
  * **Ward Hierarchical**: Yields lower silhouette across all $k$ ($s = 0.162$ to $0.234$).
  * **DBSCAN**: Generates severe noise counts (168 to 576 unassigned glaciers out of 2,482) due to non-uniform feature density.
* **K-Means ($k=6$) Archetypes Identified**:
  1. **Cluster 0: Standard Climate-Forced Retreaters** ($n=1,211$, 48.8%): Median rate $-10.7$ m/yr, moderate span $46.7$ yr, low acceleration $-1.2$ m/yr. Typical mountain glaciers receding under 20th–21st century warming.
  2. **Cluster 1: Advance-Phase / Fluctuating Glaciers** ($n=315$, 12.7%): Positive median rate $+6.2$ m/yr, high advance fraction ($45.6\%$). Captures surging or regionally advancing glaciers.
  3. **Cluster 2: Sparse / Short-Record Fast Retreaters** ($n=441$, 17.8%): Low observation count (mean $1.4$), high negative median rate $-25.4$ m/yr.
  4. **Cluster 3: Strongly Decelerating Retreaters** ($n=56$, 2.3%): Extreme historical retreat (median rate $-50.1$ m/yr) moderating significantly in recent epochs ($\Delta\text{rate} = +148.4$ m/yr), span $72.7$ yr.
  5. **Cluster 4: Centennial Benchmark Glaciers** ($n=379$, 15.3%): Highly sampled (mean $73.2$ observations), centennial records (span $147.6$ yr), steady background recession (median $-9.3$ m/yr).
  6. **Cluster 5: Accelerating Frontal Collapse / Rapid Marine & Outlet Glaciers** ($n=80$, 3.2%): Severe negative retreat (median $-53.5$ m/yr), strong negative acceleration ($-155.6$ m/yr), high variance ($\sigma = 163.6$ m/yr).

---

## 8. Artifact Inventory & Reproduction

### 8.1 Output Deliverables
* **CSVs**:
  * `results/clustering_model_evaluation.csv` (Part 1 Clustering scan, $K=2..8$, Ward, DBSCAN)
  * `results/glacier_cluster_assignments.csv` (2,482 glacier assignments)
  * `results/hmm_regime_evaluation.csv` (Bivariate HMM baseline, $K=2, 3, 4$)
  * `results/hmm_transition_matrices.csv` (Bivariate HMM transitions & emissions)
  * `results/hmm_rate_only_evaluation.csv` (Rate-only HMM evaluation, $K=2, 3, 4$)
  * `results/hmm_rate_only_transitions.csv` (Rate-only emissions & transition matrices)
  * `results/hmm_rate_sensitivity_comparison.csv` (Rate-only scaled evaluation, stability range, monotonicity)
  * `results/hmm_decoded_sample_sequences.csv` (Viterbi decoded sequences & step gaps on benchmark glaciers)
  * `results/hmm_cadence_diagnostic.csv` (Cadence-only singularity diagnostic)
  * `results/hmm_gap_sensitivity.csv` (Near-annual vs full sequence comparison)
  * `results/markov_chain_evaluation.csv` (First-order Markov Chain statistics & LRT)
* **Figures**:
  * `figures/fig17_clustering_elbow_silhouette.png` (KMeans & Ward elbow/silhouette)
  * `figures/fig18_glacier_archetypes_geo_scatter.png` (Archetype profiles & coordinates)
  * `figures/fig19_hmm_state_emissions.png` (Bivariate HMM emission histograms)
  * `figures/fig20_hmm_transition_regimes_matrix.png` (Bivariate transition heatmaps)
  * `figures/fig21_hmm_rate_only_analysis.png` (Rate-only emissions, densities, transitions)
  * `figures/fig22_markov_chain_vs_hmm.png` (1st-order Markov Chain matrix & persistence)

### 8.2 Reproduction Commands
All results are directly reproducible via:
```pwsh
# 1. To run rate-only HMM, cadence diagnostics, gap sensitivity, and Markov Chain:
python -u scripts/run_pbl2_experiments.py

# 2. To run targeted rate-only sensitivity test (standardized space, stability range, sequence decoding):
python -u scripts/test_rate_hmm_sensitivity.py

# 3. To rerun bivariate baseline and clustering pipeline (standalone):
python -u scripts/run_pbl2.py
```

---

## 9. Limitations & Next Steps

1. **Front-Length vs. Mass Balance**: Front-length change reflects terminus position adjustments governed by bed topography and response time lags. Hidden states must not be conflated with instantaneous mass balance or volume loss.
2. **Discrete Survey Artifacts**: Incorporating observation cadence into continuous emission densities causes artificial variance collapse. Future continuous-time Markov models (e.g. Poisson jump processes) could model non-uniform sampling without distorting Gaussian emissions.
3. **Statistical vs. Physical Parsimony**: While formal penalized likelihood (AIC/BIC) favors $K=4$ due to large-sample sensitivity to non-Gaussian kurtosis, glaciological regime distinctness, absence of variance-splitting overlap, and numerical convergence stability substantiate $K=3$ as the definitive operational model.
4. **PBL-I Preservation**: All PBL-I baselines, EDA tables, regression models (Linear SVR test MAE 20.555 m/yr), and split splits remain 100% intact and untouched.
