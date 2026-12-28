# PBL-III Faculty Demonstration Runbook
## Glacier Growth Monitoring and Risk Prediction Using Segment Anything Model (SAM) and Hybrid Ensemble Learning

This runbook provides exact, self-contained instructions to launch and present the **PBL-III Academic Research Portal (`demo_app.py`)** and **Faculty Demonstration Notebook (`notebooks/PBL3_Faculty_Demo.ipynb`)** completely offline, independent of Antigravity, with zero startup model retraining.

---

## 1. Environment Activation & Pre-Flight Verification

Open PowerShell (`pwsh`) or Windows Terminal inside the workspace directory:

```powershell
cd "c:\Users\LENOVO\OneDrive\Desktop\ML Project"
```

Verify that Python and all required demonstration packages are installed (no installation needed if already running in this environment):

```powershell
python -c "import streamlit, plotly, pandas, numpy, sklearn, xgboost, joblib, matplotlib, PIL; print('Demo environment OK')"
```

If setting up on a fresh Python environment:

```powershell
pip install -r requirements-demo.txt
```

Verify key serialized/offline assets exist:
- `demo_app.py` (Streamlit academic research portal)
- `models/pbl3_demo_models.joblib` (pre-serialized RF, XGBoost, SVR, Logistic, Voting, and Hybrid ensembles — **no startup retraining**)
- `models/pbl3_demo_confusion_matrices.json` (exact held-out Test confusion matrices for `N=7,009`)
- `models/pbl3_demo_showcase_index.json` (curated held-out test glaciers)
- `data/pbl3_sam_workspace/outputs/` (per-scene SAM satellite images, masks, overlays, and hero panorama)
- `results/pbl3_*.csv` (7 verified experimental result files)
- `figures/fig23_*.png` to `figures/fig28_*.png` (6 publication diagnostic plates)

---

## 2. Launching the Academic Research Website (`demo_app.py`)

Run the self-contained Streamlit portal locally (offline mode, usage telemetry disabled via `.streamlit/config.toml`):

```powershell
streamlit run demo_app.py
```

- **Local Browser URL:** `http://localhost:8501`
- The application opens with the collapsed-sidebar editorial research monograph view (`All Sections (Monograph View)`), plus a clean top horizontal bar to jump directly to sections **A–G** during faculty Q&A.
- Startup loads cached CSVs and pre-serialized models in **~1–2 seconds** without running `scripts/run_pbl3_ensembles.py` or SAM ViT-B inference.

---

## 3. Recommended Live Faculty Demonstration Order (Website & Notebook)

### Path A: Interactive Research Portal (`streamlit run demo_app.py`)

| Order | Portal Section | Data Source | What to Highlight for Faculty |
| :---: | :--- | :--- | :--- |
| **1** | **A. Overview** | Real SAM hero mosaic + architecture | Project continuation (`PBL-I -> PBL-II -> PBL-III`), 45,088 WGMS records across 2,482 glaciers / 41 countries, headline metrics (`19.81 m/yr` MAE, `0.772` AUC, `0.579` Prompted SAM IoU). |
| **2** | **B. Data & Methodology** | `results/pbl3_multimodal_modelling_table.csv` + `fig24` | Strictly causal linkage (`state_year <= begin_year`, verified **0 leakage rows**), `84.8%` Test morphology coverage (`5,944 / 7,009`), interactive sample table filter, physical separation of mass balance vs front variation, and exclusion of undated `change_band.csv`. |
| **3** | **C. SAM Segmentation** | `data/pbl3_sam_workspace/outputs/` + `pbl3_sam_segmentation_evaluation.csv` | Select `Rhonegletscher (CH)` and `Athabasca Glacier (CA)`: show Original Satellite Image, Unprompted SAM Mask, Prompted SAM Mask, and Overlay side-by-side. Contrast unprompted grid (`IoU = 0.153`, `65.5s`) vs domain-prompted SAM (`IoU = 0.579`, `Dice = 0.727`, `32.4s`), and extracted Area/Perimeter/Compactness/Elongation. |
| **4** | **D & E. Modelling & Findings** | `results/pbl3_*.csv` + `models/pbl3_demo_confusion_matrices.json` | 1. **Regression (`N=7,009`):** Signed-log transform + `XGBoost`/`Hybrid` (`19.806 m/yr` MAE; **18.600 m/yr** on morphology-complete subset) & `VotingRegressor` (`7.259 m/yr` MedAE).<br>2. **Classification (`N=7,009`):** `RF` Macro-F1 **0.493** (vs PBL-I `0.431`), `Calibrated Hybrid` **0.488**, `Soft Voting` AUC **0.772** (`+11.4` pts).<br>3. **Side-by-Side Confusion Matrices** & **Feature Importance** (`F1: 56.6%`, `F2 HMM/Cluster: 28.5%`, `F3 Morphology: 14.9%`).<br>4. **5-Fold Unseen-Glacier GroupKFold:** Static `F3` morphology cuts MAE to **16.720 m/yr** and lifts Macro-F1 from **0.318 to 0.509**. |
| **5** | **F. Prediction Laboratory** | **LIVE INFERENCE** (`models/pbl3_demo_models.joblib`) | Select `Rhonegletscher (CH)` or any Test glacier (`2007–2025`): display exact `F1`/`F2`/`F3` inputs, run **live forward predictions** through serialized `SVR`, `RF`, `XGBoost`, `VotingRegressor`, `Hybrid`, and `Calibrated Soft-Voting` models, show class probabilities (`advance / retreat / stationary`), and compare against actual WGMS outcomes. |
| **6** | **G. Limitations & Conclusion** | Methodological scope summary | Clarify 4-scene SAM scope vs tabular WGMS models, debris-cover optical limit (`Athabasca IoU = 0.394`), and separation of motion classification, Train-Quantile Retreat-Severity Proxy (`-23.02 m/yr`), and rare WGMS documented hazards (`1.36%` in Test). |

---

### Path B: Jupyter Notebook Option (`notebooks/PBL3_Faculty_Demo.ipynb`)

1. Start JupyterLab or VS Code Notebook viewer inside the project directory:
   ```powershell
   jupyter notebook notebooks/PBL3_Faculty_Demo.ipynb
   ```
   *(Or open `notebooks/PBL3_Faculty_Demo.ipynb` directly in VS Code / JupyterLab.)*
2. **Cached vs. Live Cells (`1` through `10`):**
   - **Cells 1–9 (Sections 1–9):** Instant offline inspection of verified CSV tables, confusion matrices (`models/pbl3_demo_confusion_matrices.json`), saved SAM outputs, and Figures `fig23`–`fig28` (zero model retraining).
   - **Cell 10 (Section 10 — Live Held-Out Prediction):** Loads `models/pbl3_demo_models.joblib`, inspects held-out *Rhonegletscher (CH)* inputs, executes live regression + classification probability predictions, and compares against recorded WGMS values.

---

## 4. Recovery Steps During Live Demonstration

1. **If `models/pbl3_demo_models.joblib` is reported missing or corrupted:**
   - Regenerate offline artifacts cleanly (takes ~4 minutes, zero impact on PBL-I/II/III CSVs):
     ```powershell
     python -u scripts/prepare_pbl3_demo_assets.py
     ```
   - Alternatively, switch to Section **E (Experimental Findings)** in `demo_app.py` or Cells **5–9** in `PBL3_Faculty_Demo.ipynb` (which rely solely on immutable CSVs and PNGs and do not require `.joblib`).
2. **If Port `8501` is already occupied by another Streamlit session:**
   ```powershell
   streamlit run demo_app.py --server.port 8502
   ```
   Then open `http://localhost:8502`.
3. **If Browser Fails to Open Automatically:**
   - Manually navigate to `http://localhost:8501` in Edge or Chrome, or run Streamlit with headless mode off (`streamlit run demo_app.py --server.headless false`).
4. **Strict Preservation Check (Optional Audit for Faculty):**
   - Run `git diff --stat aa3791e -- notebooks/Glacier_PBL_Complete.ipynb notebooks/Glacier_PBL_Final.ipynb notebooks/Glacier_PBL_Unit4_Clustering_HMM.ipynb results/modelling_table.csv scripts/run_pbl2.py` to demonstrate **zero changes** to all PBL-I and PBL-II artifacts.
