# PBL-II Viva Preparation

## 1. Problem formulation and dataset

**Q: What exactly is the target variable?**  
The modeled quantity is annualized glacier-front length change, in m/yr. It is a terminus metric and should not be described as mass balance, volume change, or total glacier growth.

**Q: How is the rate computed?**  
`rate = change in front length / observation period`. The pipeline drops rows without `begin_date` and rows with non-positive observation periods. The clean modeling table contains 45,088 rows across 2,482 glaciers.

**Q: Why does irregular sampling matter?**  
The database contains annual, multi-year, and longer survey intervals. A model that treats every row as one calendar year can confuse observation cadence with glacier behavior. The HMM therefore uses recorded intervals explicitly as the sequence order and validates sensitivity with a near-annual subset.

**Q: What data were not used?**  
Mass-balance and geodetic volume/elevation tables were not merged into the fitted front-length models. Geographic coordinates are used for mapping and interpretation only.

## 2. Clustering implementation

**Q: Which features enter clustering?**  
Exactly eight: `n_obs`, `median_rate`, `std_rate`, `retreat_frac`, `advance_frac`, `acceleration`, `record_span`, and `median_period`. The matrix is 2,482 glaciers × 8 features.

**Q: Why exclude latitude?**  
The objective is behavioral archetyping rather than geographic grouping. Latitude and longitude remain available for geographic projection after clustering.

**Q: Why winsorize and standardize?**  
Winsorization at the 1st and 99th percentiles reduces the leverage of extreme feature values. `StandardScaler` then places features on a comparable z-score scale before distance-based clustering.

**Q: Why KMeans k=6?**  
For current KMeans results, k=6 ties the peak silhouette at 0.3010, has the lowest Davies–Bouldin index at 1.1076, and has a robust Calinski–Harabasz score of 645.4. k=7 has the scan-wide CH maximum of about 652.46, so k=6 is an operational trade-off based on the full metric pattern and profile interpretability, not a claim that it wins every metric.

**Q: What does a cluster mean physically?**  
It means a group of records with similar engineered behavior and survey-history features. It does not prove a causal physical mechanism. Labels such as “high-magnitude negative rates” are descriptive, not diagnoses of surging or calving.

## 3. HMM diagnostics and selection

**Q: Why use an HMM?**  
An HMM represents an unobserved regime that emits noisy front-change rates and persists or changes over the next recorded survey. This matches the sequential structure better than treating all observations as independent.

**Q: Why was rate + log-period reconsidered?**  
The bivariate Gaussian formulation concentrated density on the annual-survey spike. A cadence-only diagnostic produced a period variance near `8.60 × 10^-7`, indicating a fitting vulnerability in which the Gaussian component captured measurement cadence as well as front dynamics. Rate-only modeling isolates terminus motion, while cadence sensitivity is evaluated separately.

**Q: Why retain K=3 when K=4 has lower AIC and BIC?**  
K=4 is the statistical fit winner: AIC 339,789.9 and BIC 339,988.4 versus K=3 AIC 346,061.3 and BIC 346,182.1. In K=4, the intermediate negative-rate region is split into overlapping variance modes rather than a clearly separate operational category. K=3 is therefore retained as an interpretability-based operational model, with the statistical advantage of K=4 disclosed explicitly.

**Q: What are the three K=3 states?**  
State 0 has mean −4.96 m/yr, standard deviation about 6.08, occupancy 53.1%, and self-transition 0.920. State 1 has mean −16.11 m/yr, standard deviation about 21.70, occupancy 42.2%, and self-transition 0.878. State 2 has mean −65.68 m/yr, standard deviation about 233.81, occupancy 4.7%, and self-transition 0.698. These are statistical regimes, not direct glaciological causes.

**Q: What does a transition probability refer to?**  
It refers to the next recorded survey interval for the same glacier, not necessarily the next calendar year. This distinction matters because 9.8% of intervals exceed five years.

## 4. Markov Chain and sensitivity analysis

**Q: How does the Markov Chain differ from the HMM?**  
The Markov Chain uses directly observed, discretized rate classes. The HMM models latent continuous regimes behind noisy rates. The Markov Chain is an observable sequential baseline, not a replacement for the HMM.

**Q: What evidence supports sequential dependence?**  
Across 40,365 observed transitions, the Markov Chain log-likelihood is −34,750.7 versus −39,293.1 for an independent-transition baseline. The likelihood-ratio statistic is 9,084.7 with df=4 and p < 10^-10.

**Q: What changed under near-annual filtering?**  
For 845 glaciers and 33,347 observations, core state means shift by less than 1 m/yr and State 0 persistence remains 0.920. State 2 shifts from −65.68 to −58.30 m/yr, its variance drops from 54,668 to 30,492, and persistence rises from 0.698 to 0.728. The extreme tail is therefore cadence-sensitive.

## 5. PBL-I, limitations, and PBL-III

**Q: What remains from PBL-I?**  
The Linear SVR test MAE is 20.555 m/yr. Logistic Regression balanced Macro-F1 is 0.431. These are frozen baselines and are not directly comparable to unsupervised clustering or HMM metrics.

**Q: What is planned for PBL-III?**  
Sentinel-2/Landsat imagery will feed planned SAM segmentation of glacier termini. Derived mask features are intended for a Random Forest + XGBoost soft-voting ensemble for exploratory risk prediction. The current artifacts do not verify that this pipeline is implemented, so it must be presented as future work.

**Q: What are the main limitations?**  
The archive mixes monitoring protocols, record lengths, and observation density. Terminus movement is not mass balance. Survey observations are discrete snapshots. Extreme HMM states are cadence-sensitive. Clustering and latent states do not establish causal physical explanations without independent glaciological validation.

## 6. Evidence gaps to acknowledge

- The current evidence supports statistical monitoring regimes, not claims of surging, calving collapse, or specific climate drivers.
- The native unscaled K=4 restart range of 151.21 was script-reported, but per-seed likelihoods were not persisted in the result CSV. Treat it as a documented caveat, not a fully reproducible headline statistic.
- A future SAM model needs verified segmentation quality, label definitions, temporal split design, and external validation before risk-prediction claims are defensible.
