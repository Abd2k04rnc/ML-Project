"""
Glacier Growth Monitoring and Risk Prediction Using Segment Anything Model (SAM)
and Hybrid Ensemble Learning — PBL-III Academic Glaciology Research Portal
================================================================================
Self-contained local Streamlit research portal for faculty presentation.
Launch command: streamlit run demo_app.py
"""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

# ── Page Configuration (Collapsed Sidebar, Clean Research Page) ───────────────
st.set_page_config(
    page_title="Glacier Growth Monitoring & Risk Prediction — PBL-III Research Portal",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
MODELS_DIR = ROOT / "models"
SAM_OUT_DIR = ROOT / "data" / "pbl3_sam_workspace" / "outputs"
SAM_IMG_DIR = ROOT / "data" / "pbl3_sam_workspace" / "images"

# Academic Palette Constants (No neon, no gradients, no SaaS chrome)
PAPER_BG = "#F8F7F4"
PANEL_BG = "#F1EFEA"
CARD_BG = "#FFFFFF"
NAVY_INK = "#112233"
MUTED_SLATE = "#4A5D70"
GLACIER_DEEP = "#1B4965"
GLACIER_MID = "#2A6F97"
GLACIER_SOFT = "#5FA8D3"
SAGE_TEAL = "#2A7B6F"
AMBER_OCHRE = "#B87A2B"
RUST_TERRACOTTA = "#9E3B33"
BORDER_RULE = "#D4DCE4"


def inject_academic_css():
    """Injects clean editorial typography and paper-white research journal layout."""
    st.markdown(
        f"""
        <style>
        /* Hide default Streamlit chrome for clean monograph presentation */
        #MainMenu {{ visibility: hidden; }}
        footer {{ visibility: hidden; }}
        header[data-testid="stHeader"] {{
            background-color: {PAPER_BG};
            border-bottom: 1px solid {BORDER_RULE};
            height: 2.2rem;
        }}
        section[data-testid="stSidebar"] {{ display: none; }}

        .stApp {{
            background-color: {PAPER_BG};
            color: {NAVY_INK};
            font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
        }}
        .block-container {{
            max-width: 1180px;
            margin: 0 auto;
            padding-top: 2.6rem;
            padding-bottom: 4.5rem;
            padding-left: 2.2rem;
            padding-right: 2.2rem;
        }}

        /* Serif Display Typography for Academic Headings */
        h1, h2, h3, .serif-heading {{
            font-family: Georgia, Cambria, "Times New Roman", Times, serif !important;
            color: {NAVY_INK} !important;
            letter-spacing: -0.015em;
        }}
        h1 {{
            font-size: 2.25rem !important;
            line-height: 1.2 !important;
            font-weight: 700 !important;
            margin-top: 0.3rem !important;
            margin-bottom: 0.65rem !important;
        }}
        h2 {{
            font-size: 1.55rem !important;
            font-weight: 700 !important;
            padding-bottom: 0.45rem !important;
            border-bottom: 1px solid {BORDER_RULE} !important;
            margin-top: 2.2rem !important;
            margin-bottom: 1.0rem !important;
        }}
        h3 {{
            font-size: 1.18rem !important;
            font-weight: 600 !important;
            margin-top: 1.25rem !important;
            margin-bottom: 0.55rem !important;
        }}
        p, li, .stMarkdown {{
            color: #1E2E3E;
            font-size: 0.97rem;
            line-height: 1.65;
        }}

        /* Editorial Masthead & Kicker */
        .journal-kicker {{
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.11em;
            text-transform: uppercase;
            color: {GLACIER_MID};
            margin-bottom: 0.25rem;
        }}
        .subtitle-deck {{
            font-family: Georgia, Cambria, "Times New Roman", serif;
            font-size: 1.08rem;
            color: {MUTED_SLATE};
            line-height: 1.55;
            margin-bottom: 1.2rem;
        }}
        .meta-byline {{
            font-size: 0.84rem;
            color: {MUTED_SLATE};
            border-top: 1px solid {BORDER_RULE};
            border-bottom: 1px solid {BORDER_RULE};
            padding: 0.55rem 0;
            margin-bottom: 1.25rem;
            display: flex;
            flex-wrap: wrap;
            gap: 1.5rem;
        }}

        /* Editorial Plates & Callouts (Restrained borders, no glow/neon) */
        .editorial-callout {{
            background-color: {PANEL_BG};
            border-left: 3px solid {GLACIER_DEEP};
            border-top: 1px solid {BORDER_RULE};
            border-right: 1px solid {BORDER_RULE};
            border-bottom: 1px solid {BORDER_RULE};
            padding: 1.0rem 1.2rem;
            margin: 1.0rem 0;
            border-radius: 2px;
        }}
        .caution-callout {{
            background-color: #FBF7F2;
            border-left: 3px solid {AMBER_OCHRE};
            border-top: 1px solid #E5D7C3;
            border-right: 1px solid #E5D7C3;
            border-bottom: 1px solid #E5D7C3;
            padding: 0.95rem 1.2rem;
            margin: 1.0rem 0;
            border-radius: 2px;
        }}
        .figure-plate {{
            background-color: {CARD_BG};
            border: 1px solid {BORDER_RULE};
            padding: 0.85rem 0.95rem 0.75rem 0.95rem;
            border-radius: 2px;
            margin-bottom: 0.9rem;
        }}
        .figure-caption {{
            font-size: 0.84rem;
            color: {MUTED_SLATE};
            line-height: 1.48;
            margin-top: 0.45rem;
        }}

        /* Plain Stat Grid with Thin Vertical Hairlines */
        .stat-strip {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            background-color: {CARD_BG};
            border: 1px solid {BORDER_RULE};
            margin: 1.2rem 0 1.6rem 0;
        }}
        .stat-cell {{
            padding: 0.95rem 1.1rem;
            border-right: 1px solid {BORDER_RULE};
        }}
        .stat-cell:last-child {{ border-right: none; }}
        .stat-label {{
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {MUTED_SLATE};
            font-weight: 600;
            margin-bottom: 0.2rem;
        }}
        .stat-value {{
            font-family: Georgia, Cambria, serif;
            font-size: 1.55rem;
            font-weight: 700;
            color: {GLACIER_DEEP};
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
        }}
        .stat-note {{
            font-size: 0.79rem;
            color: {MUTED_SLATE};
            margin-top: 0.2rem;
        }}

        /* Horizontal Navigation Bar Styling */
        div[data-testid="stRadio"] > div[role="radiogroup"] {{
            background-color: {CARD_BG};
            border: 1px solid {BORDER_RULE};
            padding: 0.4rem 0.75rem;
            border-radius: 2px;
            gap: 0.5rem;
        }}

        /* Tabular Numerals for Tables */
        table, .stDataFrame {{
            font-variant-numeric: tabular-nums;
        }}

        /* Responsive Fallback */
        @media (max-width: 900px) {{
            .stat-strip {{ grid-template-columns: repeat(2, 1fr); }}
            .stat-cell {{ border-bottom: 1px solid {BORDER_RULE}; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def inv_slog(x):
    arr = np.asarray(x, dtype=float)
    return np.sign(arr) * np.expm1(np.abs(arr))


def apply_editorial_plotly_layout(fig, title="", height=410, x_title="", y_title="", legend_bottom=False):
    """Applies cohesive academic paper palette and crisp typography to Plotly figures."""
    legend_cfg = dict(
        orientation="h",
        yanchor="top" if legend_bottom else "bottom",
        y=-0.22 if legend_bottom else 1.02,
        xanchor="left",
        x=0.0,
        bgcolor="rgba(255,255,255,0)",
        font=dict(size=11, color=NAVY_INK),
    )
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>" if title else "",
            font=dict(family="Georgia, Cambria, serif", size=14, color=NAVY_INK),
            x=0.0,
            xanchor="left",
            pad=dict(b=10),
        ),
        height=height,
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(family="Segoe UI, Arial, sans-serif", size=11.5, color=NAVY_INK),
        margin=dict(l=55, r=24, t=60 if title else 30, b=68 if legend_bottom else 48),
        legend=legend_cfg,
        hovermode="closest",
    )
    fig.update_xaxes(
        title=x_title,
        showline=True,
        linecolor=BORDER_RULE,
        linewidth=1,
        gridcolor="#E9EEF3",
        zeroline=False,
        tickfont=dict(size=10.5, color=MUTED_SLATE),
    )
    fig.update_yaxes(
        title=y_title,
        showline=True,
        linecolor=BORDER_RULE,
        linewidth=1,
        gridcolor="#E9EEF3",
        zeroline=False,
        tickfont=dict(size=10.5, color=MUTED_SLATE),
    )
    return fig


# ── Cached Offline Data & Model Loaders ───────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_all_results():
    df_main = pd.read_csv(RES_DIR / "pbl3_multimodal_modelling_table.csv", low_memory=False)
    for col in ["country", "gtng_region", "f2_causal_kmeans_cluster"]:
        if col in df_main.columns:
            df_main[col] = df_main[col].astype(str)
    df_reg = pd.read_csv(RES_DIR / "pbl3_regression_ensemble_comparison.csv")
    df_clf = pd.read_csv(RES_DIR / "pbl3_classification_motion_comparison.csv")
    df_risk = pd.read_csv(RES_DIR / "pbl3_risk_and_severity_evaluation.csv")
    df_imp = pd.read_csv(RES_DIR / "pbl3_feature_ablation_and_importance.csv")
    df_gcv = pd.read_csv(RES_DIR / "pbl3_grouped_cv_unseen_glaciers.csv")
    df_sam = pd.read_csv(RES_DIR / "pbl3_sam_segmentation_evaluation.csv")
    return {
        "main": df_main,
        "reg": df_reg,
        "clf": df_clf,
        "risk": df_risk,
        "imp": df_imp,
        "gcv": df_gcv,
        "sam": df_sam,
    }


@st.cache_data(show_spinner=False)
def load_json_artifact(filename):
    path = MODELS_DIR / filename
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def load_serialized_models():
    model_path = MODELS_DIR / "pbl3_demo_models.joblib"
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def safe_load_image(path):
    p = Path(path)
    if p.exists():
        return Image.open(p)
    return None


def show_plate_image(img_path, caption):
    """Renders an image inside a crisp white figure plate with academic caption."""
    img = safe_load_image(img_path)
    if img is None:
        st.warning(f"Missing visual artifact: `{img_path}`")
        return
    st.markdown('<div class="figure-plate">', unsafe_allow_html=True)
    st.image(img, width="stretch")
    st.markdown(f'<div class="figure-caption">{caption}</div></div>', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION A: RESEARCH OVERVIEW
# ═════════════════════════════════════════════════════════════════════════════
def render_section_overview(data):
    hero_path = SAM_OUT_DIR / "hero_glacier_banner.png"
    if hero_path.exists():
        st.markdown('<div class="figure-plate" style="padding:0.55rem 0.55rem 0.65rem 0.55rem;">', unsafe_allow_html=True)
        st.image(Image.open(hero_path), width="stretch")
        st.markdown(
            '<div class="figure-caption"><b>Figure 0. Authentic Benchmark Satellite Imagery Mosaic.</b> '
            "Four real glacier tongues evaluated in the PBL-III Segment Anything Model (SAM ViT-B) morphological pipeline: "
            "<i>Grosser Aletschgletscher</i> (Switzerland, WGMS #360), <i>Rhonegletscher</i> (Switzerland, WGMS #473), "
            "<i>Pasterze</i> (Austria, WGMS #566), and <i>Athabasca Glacier</i> (Canada, WGMS #7).</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="editorial-callout">
            <b>Research Abstract.</b> Accurate forecasting of mountain glacier terminus change requires uniting
            historical dynamic memory with causal physical glacier geometry. Continuing from <b>PBL-I</b>
            (supervised baselines on the World Glacier Monitoring Service Fluctuations of Glaciers database) and
            <b>PBL-II</b> (K=6 unsupervised archetypes and K=3 Gaussian Hidden Markov Model regimes), <b>PBL-III</b>
            introduces: (1) a strictly zero-leakage multi-modal dataset (<b>45,088 observations × 73 columns</b> across
            <b>2,482 glaciers and 41 countries</b>) combining temporal front-variation history, forward-only causal HMM
            filtering posteriors, and causal physical glacier morphology; (2) an empirical evaluation of pretrained
            <b>Meta SAM (ViT-B)</b> across four real satellite scenes comparing unprompted automatic mask generation
            against domain-prompted segmentation; and (3) signed-log tree regression ensembles (<b>Random Forest</b>,
            <b>XGBoost</b>, <b>VotingRegressor</b>, and convex <b>Hybrid SVR+RF+XGBoost</b>) alongside <b>Calibrated Hybrid
            Soft-Voting</b> classifiers for glacier motion and retreat-severity assessment.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="stat-strip">
            <div class="stat-cell">
                <div class="stat-label">WGMS Multi-Modal Corpus</div>
                <div class="stat-value">45,088 &times; 73</div>
                <div class="stat-note">2,482 glaciers across 41 countries (1900–2025)</div>
            </div>
            <div class="stat-cell">
                <div class="stat-label">Temporal Test Regression</div>
                <div class="stat-value">19.81 m/yr</div>
                <div class="stat-note">XGBoost / Hybrid MAE (MedAE 7.26 via Voting RF+XGB)</div>
            </div>
            <div class="stat-cell">
                <div class="stat-label">Motion Soft-Voting AUC</div>
                <div class="stat-value">0.772 OvR</div>
                <div class="stat-note">Test Macro-F1 lifted from 0.431 (PBL-I) to 0.493 (RF)</div>
            </div>
            <div class="stat-cell">
                <div class="stat-label">Prompted SAM ViT-B</div>
                <div class="stat-value">0.579 IoU</div>
                <div class="stat-note">0.727 mean Dice F1 across 4 benchmark glaciers</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown("### Research Problem & Objectives")
        st.markdown(
            """
            1. **Overcoming Spatio-Temporal Generalization Limits:** In PBL-I, linear baselines relied heavily on
               lagged front-variation history (`Linear SVR MAE = 20.555 m/yr`) and struggled on newly observed glaciers
               without prior terminus records (`GroupKFold MAE = 17.769 m/yr`, `Macro-F1 = 0.318`).
            2. **Preventing Temporal Leakage in Multi-Table Cryospheric Data:** Joining morphological inventories
               (`state.csv`), hazard catalogs (`event.csv`), and sequential HMM states risks leaking future retreat
               measurements backward into historical predictions.
            3. **Bridging Optical Segmentation & Ensemble Prediction:** Quantify whether off-the-shelf foundation
               vision models (**Meta SAM ViT-B**) can extract clean glacier planform geometry (*Area, Perimeter,
               Compactness, Elongation*) without fine-tuning, and test tree/hybrid ensembles under strict temporal splits.
            """
        )
    with col2:
        st.markdown("### Key PBL-III Contributions")
        st.markdown(
            """
            - **Zero-Leakage Multi-Modal Linkage:** Backward causal `merge_asof` (`state_year <= begin_year`)
              covers **84.8%** of Test (`N = 5,944 / 7,009`) with zero future leakage (`0` violating rows).
            - **Signed-Log Tree Regression Ensembles:** Compresses heavy-tailed surge/calving targets
              (`z = sign(y) * ln(1 + |y|)`) so `XGBoost` and `Hybrid (SVR+RF+XGB)` beat `Linear SVR` across all feature sets.
            - **Prior-Calibrated Soft-Voting Classification:** Adjusts class posteriors on Validation (`2003–2006`)
              for the `75.5% -> 90.7%` 21st-century retreat class shift.
            - **Unseen-Glacier Breakthrough (`5-Fold GroupKFold`):** Static morphological & topographic features cut
              unseen-glacier regression MAE to **16.720 m/yr** (`XGBoost`) and lift 3-class Macro-F1 from **0.318 to 0.509**.
            """
        )

    st.markdown("### Scientific Workflow Architecture (PBL-I $\\rightarrow$ PBL-II $\\rightarrow$ PBL-III)")
    workflow_html = f"""
    <div style="background:{CARD_BG}; border:1px solid {BORDER_RULE}; padding:1.1rem 1.2rem; border-radius:2px; margin-top:0.4rem;">
      <div style="display:grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap:0.85rem; align-items:stretch;">
        <div style="background:{PANEL_BG}; border:1px solid {BORDER_RULE}; border-top:3px solid {MUTED_SLATE}; padding:0.75rem 0.85rem;">
          <div style="font-size:0.72rem; font-weight:700; color:{MUTED_SLATE}; letter-spacing:0.08em;">STAGE 1 · PBL-I FOUNDATION</div>
          <div style="font-family:Georgia,serif; font-weight:700; font-size:0.98rem; color:{NAVY_INK}; margin:0.2rem 0 0.35rem 0;">WGMS FoG Baselines</div>
          <div style="font-size:0.82rem; color:#2C3E50; line-height:1.45;">
            45,088 records (2,482 glaciers, 41 countries). Strict temporal split (&lt;2003 / 2003–06 / 2007–25).<br>
            <b>F1 Features:</b> Temporal rate lags, period, coordinates, country.
          </div>
        </div>
        <div style="background:{PANEL_BG}; border:1px solid {BORDER_RULE}; border-top:3px solid {GLACIER_MID}; padding:0.75rem 0.85rem;">
          <div style="font-size:0.72rem; font-weight:700; color:{GLACIER_MID}; letter-spacing:0.08em;">STAGE 2 · PBL-II &amp; CAUSAL F2/F3</div>
          <div style="font-family:Georgia,serif; font-weight:700; font-size:0.98rem; color:{NAVY_INK}; margin:0.2rem 0 0.35rem 0;">Multi-Modal Engineering</div>
          <div style="font-size:0.82rem; color:#2C3E50; line-height:1.45;">
            <b>F2:</b> Train-fitted K=6 K-Means &amp; forward-only K=3 HMM filtering.<br>
            <b>F3:</b> Causal <code>state.csv</code> geometry (<code>state_year &le; begin_year</code>), elevation relief &amp; multi-temporal area growth.
          </div>
        </div>
        <div style="background:{PANEL_BG}; border:1px solid {BORDER_RULE}; border-top:3px solid {SAGE_TEAL}; padding:0.75rem 0.85rem;">
          <div style="font-size:0.72rem; font-weight:700; color:{SAGE_TEAL}; letter-spacing:0.08em;">STAGE 3 · SAM ViT-B VISION BENCHMARK</div>
          <div style="font-family:Georgia,serif; font-weight:700; font-size:0.98rem; color:{NAVY_INK}; margin:0.2rem 0 0.35rem 0;">Satellite Glacier Segmentation</div>
          <div style="font-size:0.82rem; color:#2C3E50; line-height:1.45;">
            Pretrained Meta SAM on 4 Alpine/Rockies scenes. Unprompted Grid vs Prompted Box+Points.<br>
            Extracts Area, Perimeter, Compactness &amp; Elongation.
          </div>
        </div>
        <div style="background:{PANEL_BG}; border:1px solid {BORDER_RULE}; border-top:3px solid {GLACIER_DEEP}; padding:0.75rem 0.85rem;">
          <div style="font-size:0.72rem; font-weight:700; color:{GLACIER_DEEP}; letter-spacing:0.08em;">STAGE 4 · HYBRID ENSEMBLES</div>
          <div style="font-family:Georgia,serif; font-weight:700; font-size:0.98rem; color:{NAVY_INK}; margin:0.2rem 0 0.35rem 0;">Prediction &amp; Generalization</div>
          <div style="font-size:0.82rem; color:#2C3E50; line-height:1.45;">
            RF, XGBoost, Voting &amp; Hybrid Ensembles across F1–F_ALL.<br>
            Evaluated on Temporal Test (N=7,009) &amp; 5-Fold Unseen-Glacier GroupKFold.
          </div>
        </div>
      </div>
    </div>
    """
    st.markdown(workflow_html, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION B: DATA & METHODOLOGY
# ═════════════════════════════════════════════════════════════════════════════
def render_section_data_methodology(data):
    st.markdown("## B. Data Sources, Linkage Methodology & Zero-Leakage Protocol")
    df_main = data["main"]

    col_a, col_b = st.columns([1.2, 1.0], gap="large")
    with col_a:
        st.markdown("### WGMS Relational Data Architecture (`pbl3_multimodal_modelling_table.csv`)")
        schema_rows = [
            {"Table": "results/modelling_table.csv", "Role in PBL-III": "Locked PBL-I backbone: 45,088 front-variation intervals, splits & lags", "Linkage Rule": "Primary observation index (1900–2025)"},
            {"Table": "data/glacier.csv", "Role in PBL-III": "Spatial coordinates (lat/lon) & GTNG glacier region", "Linkage Rule": "Exact join on glacier_id (static geography)"},
            {"Table": "data/state.csv", "Role in PBL-III": "Causal area (m²), length (m), elevations, compactness proxy & multi-temporal growth", "Linkage Rule": "Backward merge_asof: state_year <= begin_year"},
            {"Table": "data/mass_balance.csv", "Role in PBL-III": "Glaciological mass balance (mm w.e.), ELA, AAR", "Linkage Rule": "Causal (mb_year <= begin_year); kept physically separate from target"},
            {"Table": "data/event.csv", "Role in PBL-III": "Documented calving, surge, GLOF & avalanche records", "Linkage Rule": "Prior flags (< begin_year); concurrent event_during_interval audit"},
            {"Table": "data/change_band.csv", "Role in PBL-III": "Excluded (only keys on change_id; survey timestamps absent)", "Linkage Rule": "Audited & excluded to prevent temporal leakage"},
        ]
        st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True)

    with col_b:
        st.markdown("### Temporal Split & Causal Feature Coverage")
        leakage_violations = int(((df_main["has_causal_morphology"] == 1) & (df_main["state_year"] > df_main["begin_year"])).sum())
        cov_df = (
            df_main.groupby("split")
            .agg(
                Observations=("rate", "count"),
                Glaciers=("glacier_id", "nunique"),
                Causal_Morphology_Pct=("has_causal_morphology", lambda s: round(100 * s.mean(), 1)),
                MultiTemp_Growth_Pct=("has_causal_area_change", lambda s: round(100 * s.mean(), 1)),
                Elevation_Pct=("morph_mean_elevation", lambda s: round(100 * s.notna().mean(), 1)),
                Hazard_Events=("event_during_interval", "sum"),
            )
            .loc[["train", "val", "test"]]
            .reset_index()
        )
        cov_df["Period"] = ["< 2003 (Training)", "2003–2006 (Validation)", "2007–2025 (Held-Out Test)"]
        st.dataframe(cov_df[["split", "Period", "Observations", "Glaciers", "Causal_Morphology_Pct", "MultiTemp_Growth_Pct", "Hazard_Events"]], width="stretch", hide_index=True)
        st.markdown(
            f'<div class="editorial-callout" style="margin-top:0.5rem;"><b>Programmatic Leakage Check:</b> Verified '
            f'<code>(state_year &gt; begin_year)</code> across all 45,088 rows = <b>{leakage_violations} rows</b>. '
            f'In Test (2007–2025), <b>84.8%</b> (5,944 / 7,009) possess strictly causal physical glacier geometry.</div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Actual WGMS Multi-Modal Sample Record Explorer")
    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        split_filter = st.selectbox("Split Filter", ["test", "val", "train"], index=0, key="data_split_sel")
    with f_col2:
        country_opts = ["All Countries"] + sorted(df_main["country"].dropna().unique().tolist())
        country_filter = st.selectbox("Country Filter", country_opts, index=country_opts.index("CH") if "CH" in country_opts else 0, key="data_country_sel")
    with f_col3:
        morph_only = st.checkbox("Require Causal WGMS Morphology (state.csv)", value=True, key="data_morph_chk")

    sample_sub = df_main[df_main["split"] == split_filter]
    if country_filter != "All Countries":
        sample_sub = sample_sub[sample_sub["country"] == country_filter]
    if morph_only:
        sample_sub = sample_sub[sample_sub["has_causal_morphology"] == 1]

    disp_cols = [
        "glacier_id", "glacier_name", "country", "begin_year", "end_year", "observation_period_years",
        "rate", "motion", "prev_rate_slog", "state_year", "state_area", "state_length",
        "morph_elevation_relief", "morph_slope_deg_proxy", "state_area_growth_pct",
        "f2_causal_kmeans_cluster", "f2_hmm_expected_rate", "retreat_severity_proxy"
    ]
    st.dataframe(sample_sub[disp_cols].head(12), width="stretch", hide_index=True)
    st.caption(f"Showing first {min(12, len(sample_sub))} of {len(sample_sub):,} matching observations from `results/pbl3_multimodal_modelling_table.csv`.")

    show_plate_image(
        FIG_DIR / "fig24_pbl3_morphological_feature_distributions.png",
        "<b>Figure 24. Causal Morphology Coverage, Area-Length Scaling & Historical Shrinkage.</b> "
        "(A) Strictly causal state/topography coverage reaches 84.8% in Test (N=7,009) with 0 leakage. "
        "(B) Log-area vs log-length scaling across glacier motion regimes. (C) Elevation relief vs meter-calibrated slope proxy (mean 16.98 deg). "
        "(D) Accelerating cumulative areal loss across Train, Validation, and Test historical surveys."
    )


# ═════════════════════════════════════════════════════════════════════════════
# SECTION C: GLACIER SEGMENTATION (SAM ViT-B)
# ═════════════════════════════════════════════════════════════════════════════
def render_section_segmentation(data):
    st.markdown("## C. Glacier Segmentation Using Pretrained SAM (ViT-B)")

    st.markdown(
        """
        <div class="editorial-callout">
            <b>Scope Note — Real 4-Scene Satellite Benchmark:</b> Because the 1,593-glacier DL4GAM Alps archive is not stored locally,
            pretrained <b>Meta SAM (ViT-B, 375 MB)</b> was evaluated on <b>4 real 512&times;512 satellite scenes</b> of landmark WGMS glaciers
            to benchmark <i>Shankar et al. (2023)</i> unprompted automatic grid masks against <i>Aria et al. (2024)</i> domain-prompted
            segmentation (bounding box + foreground/background point prompts) and verify geometric descriptor extraction. This visual benchmark is evaluated independently from the 45,088-row tabular WGMS ensembles.
        </div>
        """,
        unsafe_allow_html=True,
    )

    df_sam = data["sam"]
    scene_map = {
        "Rhonegletscher (CH)": ("Rhonegletscher_CH", 473),
        "Grosser Aletsch (CH)": ("Aletschgletscher_CH", 360),
        "Athabasca Glacier (CA)": ("Athabasca_CA", 7),
        "Pasterze Glacier (AT)": ("Pasterze_AT", 566),
    }

    sel_glacier = st.selectbox(
        "Select Benchmark Glacier Scene for Detailed Inspection:",
        list(scene_map.keys()),
        index=0,
        key="sam_scene_sel",
    )
    sid, wgms_id = scene_map[sel_glacier]
    rec = df_sam[df_sam["glacier_id"] == wgms_id].iloc[0]

    # 4-Column Visual Comparison Plate using actual saved imagery & masks
    c1, c2, c3, c4 = st.columns(4, gap="small")
    with c1:
        show_plate_image(
            SAM_OUT_DIR / f"{sid}_original.png",
            f"<b>1. Original Satellite Scene</b><br>{rec['glacier_name']} (Zoom {int(rec['zoom'])}, {rec['ground_res_m_px']:.2f} m/px)",
        )
    with c2:
        show_plate_image(
            SAM_OUT_DIR / f"{sid}_unprompted_mask.png",
            f"<b>2. Unprompted SAM Mask</b><br>Auto Grid: IoU = {rec['unprompted_iou_vs_radiometric']:.3f}, Dice = {rec['unprompted_dice_f1_vs_radiometric']:.3f}",
        )
    with c3:
        show_plate_image(
            SAM_OUT_DIR / f"{sid}_prompted_mask.png",
            f"<b>3. Prompted SAM Mask</b><br>Box + Points: IoU = {rec['prompted_iou_vs_radiometric']:.3f}, Dice = {rec['prompted_dice_f1_vs_radiometric']:.3f}",
        )
    with c4:
        show_plate_image(
            SAM_OUT_DIR / f"{sid}_prompted_overlay.png",
            f"<b>4. Segmentation Overlay</b><br>SAM Conf = {rec['prompted_sam_score']:.3f} | Runtime = {rec['prompted_runtime_s']:.1f}s (vs {rec['unprompted_runtime_s']:.1f}s unp.)",
        )

    # Interactive Secondary Toggle for Prompts & Unprompted Overlay
    with st.expander("View Radiometric Reference & Prompt Markers for Selected Scene", expanded=False):
        ec1, ec2, ec3 = st.columns(3, gap="small")
        with ec1:
            show_plate_image(SAM_OUT_DIR / f"{sid}_prompts.png", "<b>Domain Prompts</b> (Bounding box + FG green circles / BG red crosses)")
        with ec2:
            show_plate_image(SAM_OUT_DIR / f"{sid}_ref_mask.png", "<b>Independent Radiometric Ice Reference</b> (Lab-HSV Otsu + morphological clean)")
        with ec3:
            show_plate_image(SAM_OUT_DIR / f"{sid}_unprompted_overlay.png", "<b>Unprompted SAM Overlay</b> (Over-segments rock walls & valley shadows)")

    # Extracted Morphology & Multi-Temporal Change Cards in Editorial Grid
    m_cols = st.columns(5)
    m_cols[0].metric("SAM ROI Area", f"{rec['sam_roi_area_km2']:.2f} km²", help="Extracted binary mask tongue footprint")
    m_cols[1].metric("SAM ROI Perimeter", f"{rec['sam_roi_perimeter_km']:.2f} km")
    m_cols[2].metric("Compactness (4pi*A/P²)", f"{rec['sam_roi_compactness']:.4f}")
    m_cols[3].metric("Elongation (Major/Minor)", f"{rec['sam_roi_elongation']:.2f}x", f"Axis {rec['sam_roi_major_axis_km']:.2f} km")
    m_cols[4].metric(f"WGMS Area ({int(rec['wgms_early_year'])}–{int(rec['wgms_late_year'])})", f"{rec['wgms_multitemporal_growth_pct']:+.2f}%", f"Ratio {rec['wgms_multitemporal_area_ratio']:.3f}")

    st.markdown("### Quantitative SAM Segmentation & Morphology Benchmark (4 Glaciers)")
    disp_sam = df_sam[[
        "glacier_id", "glacier_name", "ground_res_m_px",
        "unprompted_iou_vs_radiometric", "unprompted_dice_f1_vs_radiometric", "unprompted_runtime_s",
        "prompted_iou_vs_radiometric", "prompted_dice_f1_vs_radiometric", "prompted_sam_score", "prompted_runtime_s",
        "sam_roi_area_km2", "sam_roi_perimeter_km", "sam_roi_compactness", "sam_roi_elongation",
        "wgms_multitemporal_area_ratio", "wgms_multitemporal_growth_pct"
    ]].rename(columns={
        "glacier_id": "WGMS ID",
        "glacier_name": "Glacier",
        "ground_res_m_px": "Res (m/px)",
        "unprompted_iou_vs_radiometric": "Unp. IoU",
        "unprompted_dice_f1_vs_radiometric": "Unp. Dice",
        "unprompted_runtime_s": "Unp. Time (s)",
        "prompted_iou_vs_radiometric": "Prompt IoU",
        "prompted_dice_f1_vs_radiometric": "Prompt Dice",
        "prompted_sam_score": "SAM Conf",
        "prompted_runtime_s": "Prompt Time (s)",
        "sam_roi_area_km2": "ROI Area (km²)",
        "sam_roi_perimeter_km": "Perim (km)",
        "sam_roi_compactness": "Compact.",
        "sam_roi_elongation": "Elong.",
        "wgms_multitemporal_area_ratio": "WGMS Area Ratio",
        "wgms_multitemporal_growth_pct": "WGMS Growth (%)",
    })
    st.dataframe(disp_sam, width="stretch", hide_index=True)

    with st.expander("Open Full 4-Scene Composite Plate (Figure 23)", expanded=False):
        show_plate_image(
            FIG_DIR / "fig23_sam_glacier_segmentation_comparison.png",
            "<b>Figure 23. Full 4&times;4 Pretrained SAM (ViT-B) Segmentation Comparison.</b> "
            "Prompted SAM raises mean IoU from 0.153 to 0.579 (Dice 0.245 to 0.727) while halving CPU runtime (65.5s to 32.4s)."
        )


# ═════════════════════════════════════════════════════════════════════════════
# SECTION D: PREDICTIVE MODELLING
# ═════════════════════════════════════════════════════════════════════════════
def render_section_predictive_modelling():
    st.markdown("## D. Ensemble Predictive Modelling Methodology")

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown("### Feature Sets Designed for Clean Ablation")
        st.markdown(
            """
            - **`F1` (PBL-I Baseline, 64 encoded features):** Lagged terminus velocity (`prev_rate_slog`,
              `mean3_rate_slog`), history counts, `gap_years`, observation period, `begin_year`, coordinates, and `country`.
            - **`F2` (`F1` + Causal Sequential / Cluster, 75 features):** Train-only $K=6$ K-Means profile assignment
              and **forward-only Gaussian HMM filtering posteriors** $P(z_t \\mid y_{1:t-1})$ (`DisallowViterbi`).
            - **`F3` (`F1` + Causal Morphology / Topo, 76 features):** Causal `state.csv` log-area, log-length,
              elevation relief, mean elevation, elongation, compactness proxy, physical slope proxy (`arctan(relief/length)`),
              state age, multi-temporal area ratio & growth rate, plus historical prior event flags.
            - **`F_ALL` (Combined, 87 features):** Union of `F1 + F2 + F3` imputed strictly via training medians.
            """
        )
    with col2:
        st.markdown("### Bagging, Boosting & Hybrid Ensembles")
        st.markdown(
            """
            1. **Signed-Log Target Regression (`RF`, `XGBoost L1`, `VotingRegressor`, `Hybrid SVR+RF+XGB`):**
               Front-variation rates exhibit extreme kurtosis (`[-1735, +1465] m/yr`). Fitting raw-target Random
               Forest overfits to surge outliers (`23.256 m/yr` Test MAE). Transforming targets via
               $z = \\text{sign}(y)\\ln(1+|y|)$ and combining `Linear SVR`, `RandomForestRegressor`, and L1
               `XGBRegressor` with validation-tuned convex weights reduces Test MAE to **19.806 m/yr**.
            2. **Soft-Voting & Prior-Calibrated Classification (`RF`, `XGBoost`, `Soft Voting`, `Calibrated Hybrid`):**
               `RandomForestClassifier (balanced_subsample)`, inverse-frequency weighted `XGBClassifier`,
               unweighted `VotingClassifier(voting='soft')`, and `Calibrated Hybrid Soft-Voting (RF+XGB+LR)` with
               validation-tuned class multipliers correcting for the 21st-century retreat shift (`75.5% -> 90.7%`).
            """
        )

    st.markdown(
        """
        <div class="caution-callout">
            <b>Task Separation — Motion vs. Retreat-Severity Proxy vs. Documented Hazards:</b> Rather than adopting unverified
            heuristic cutoffs (e.g. -10/-30 m/yr) as physical "GLOF hazard labels," PBL-III separates three distinct tasks:
            (1) <b>3-Class Motion Classification</b> (<code>retreat / stationary / advance</code>);
            (2) a transparent <b>Train-Quantile Retreat-Severity Proxy</b> defined strictly by the training 20th-percentile retreat
            threshold (<code>-23.02 m/yr</code>, fitted on Train &lt; 2003); and
            (3) an <b>Exploratory Documented Hazard Task</b> on <code>event.csv</code> (where only 95 positive intervals, or 1.36%, occur in Test).
        </div>
        """,
        unsafe_allow_html=True,
    )


# ═════════════════════════════════════════════════════════════════════════════
# SECTION E: EXPERIMENTAL FINDINGS
# ═════════════════════════════════════════════════════════════════════════════
def render_section_experimental_findings(data):
    st.markdown("## E. Experimental Findings: Temporal Evaluation vs. Unseen-Glacier Validation")
    df_reg = data["reg"]
    df_clf = data["clf"]
    df_risk = data["risk"]
    df_imp = data["imp"]
    df_gcv = data["gcv"]
    cm_json = load_json_artifact("pbl3_demo_confusion_matrices.json")

    st.info(
        "**Evaluation Regime Distinction:** Subsections E.1–E.4 report strict **Out-of-Time Held-Out Test Performance (2007–2025, N = 7,009)** "
        "for future glacier intervals. Subsection E.5 reports **5-Fold Glacier-Grouped Cross-Validation (GroupKFold by glacier_id)** "
        "without lagged history to evaluate spatial generalization to completely unseen glaciers.",
        icon=None,
    )

    # ── E.1 Regression Comparison ────────────────────────────────────────────
    st.markdown("### E.1 Regression Ensemble Performance (Temporal Test Set, 2007–2025)")
    r_col1, r_col2 = st.columns([1.35, 1.0], gap="medium")
    with r_col1:
        reg_sub = df_reg[~df_reg["Model"].str.contains("Dummy|raw target")].copy()
        reg_sub["Model_Short"] = reg_sub["Model"].str.replace(r"\s*\(w=.*", "", regex=True).replace({
            "Linear SVR (signed-log, C=0.01)": "Linear SVR (PBL-I Baseline)",
            "Random Forest (signed-log, d=12)": "Random Forest (signed-log)",
            "XGBoost (signed-log, d=5)": "XGBoost (signed-log)",
            "XGBoost (signed-log, d=6)": "XGBoost (signed-log)",
            "VotingRegressor (RF + XGB)": "VotingRegressor (RF+XGB)",
            "Hybrid Ensemble (SVR+RF+XGB, w=0.06/0.02/0.92)": "Hybrid Ensemble (SVR+RF+XGB)",
            "Hybrid Ensemble (SVR+RF+XGB, w=0.00/0.10/0.90)": "Hybrid Ensemble (SVR+RF+XGB)",
            "Hybrid Ensemble (SVR+RF+XGB, w=0.00/0.05/0.95)": "Hybrid Ensemble (SVR+RF+XGB)",
            "Hybrid Ensemble (SVR+RF+XGB, w=0.00/0.00/1.00)": "Hybrid Ensemble (SVR+RF+XGB)",
        })
        metric_pick = st.radio(
            "Regression Metric View:",
            ["MAE (m/yr) — Lower Better", "MedAE (m/yr) — Lower Better", "RMSE (m/yr) — Lower Better"],
            horizontal=True,
            key="reg_metric_pick",
        )
        m_col = metric_pick.split(" ")[0]
        color_map_reg = {
            "Linear SVR (PBL-I Baseline)": MUTED_SLATE,
            "Random Forest (signed-log)": "#7B8FA1",
            "VotingRegressor (RF+XGB)": GLACIER_SOFT,
            "XGBoost (signed-log)": GLACIER_MID,
            "Hybrid Ensemble (SVR+RF+XGB)": GLACIER_DEEP,
        }
        fig_r = px.bar(
            reg_sub,
            x="Feature_Set",
            y=m_col,
            color="Model_Short",
            barmode="group",
            color_discrete_map=color_map_reg,
            text=reg_sub[m_col].round(2),
        )
        fig_r.update_traces(textposition="outside", textfont_size=9.5)
        if m_col == "MAE":
            fig_r.add_hline(y=20.555, line_dash="dash", line_color=RUST_TERRACOTTA, annotation_text="PBL-I Champion SVR (20.55 m/yr)", annotation_position="top right")
            fig_r.update_yaxes(range=[18.5, 22.2])
        elif m_col == "MedAE":
            fig_r.add_hline(y=7.773, line_dash="dash", line_color=RUST_TERRACOTTA, annotation_text="PBL-I SVR MedAE (7.77 m/yr)", annotation_position="top right")
            fig_r.update_yaxes(range=[6.8, 8.3])
        else:
            fig_r.update_yaxes(range=[65.0, 69.2])
        apply_editorial_plotly_layout(fig_r, f"Test {m_col} Across Feature Sets & Ensembles (N=7,009)", height=400, x_title="Feature Set", y_title=f"Test {m_col} (m/yr)", legend_bottom=True)
        st.plotly_chart(fig_r, width="stretch", theme=None)

    with r_col2:
        st.markdown("**Key Test Regression Highlights & Morphology-Complete Subset (`N=5,944`)**")
        st.dataframe(
            reg_sub[["Feature_Set", "Model_Short", "MAE", "MedAE", "RMSE", "MAE_annual_only"]].rename(columns={
                "Feature_Set": "Features",
                "Model_Short": "Model",
                "MAE_annual_only": "MAE (<=1yr)",
            }).round(3),
            width="stretch",
            height=330,
            hide_index=True,
        )
        st.caption("On the 5,944 test observations with causal morphology (`84.8%`), F3 `XGBoost` & `Hybrid` achieve **18.600 m/yr MAE** (vs 19.169 for F1 SVR), and F3 `VotingRegressor` achieves **6.991 m/yr MedAE**.")

    with st.expander("View Publication Figure 25 (Regression & Morphology-Complete Subset)", expanded=False):
        show_plate_image(FIG_DIR / "fig25_pbl3_regression_ensemble_comparison.png", "<b>Figure 25. Regression Ensemble & Morphology-Complete Subset Analysis.</b>")

    # ── E.2 Classification Soft-Voting & Risk Proxy ──────────────────────────
    st.markdown("### E.2 Three-Class Motion Classification & Soft-Voting Ensembles")
    c_col1, c_col2 = st.columns(2, gap="medium")
    clf_sub = df_clf[df_clf["Model"] != "Dummy (majority)"].copy()
    clf_sub["Model_Short"] = clf_sub["Model"].replace({
        "Logistic Regression (balanced, C=0.001)": "Logistic Regression (PBL-I Baseline)",
        "Random Forest (d=16, balanced_subsample)": "Random Forest",
        "Random Forest (d=12, balanced_subsample)": "Random Forest",
        "XGBoost (d=6, w_pow=1.0)": "XGBoost",
        "Soft Voting (RF + XGBoost)": "Soft Voting (RF + XGB)",
        "Calibrated Hybrid Soft-Voting (RF+XGB+LR)": "Calibrated Hybrid Soft-Voting",
    })
    color_map_clf = {
        "Logistic Regression (PBL-I Baseline)": MUTED_SLATE,
        "Random Forest": SAGE_TEAL,
        "XGBoost": AMBER_OCHRE,
        "Soft Voting (RF + XGB)": GLACIER_MID,
        "Calibrated Hybrid Soft-Voting": GLACIER_DEEP,
    }
    with c_col1:
        fig_f1 = px.bar(
            clf_sub,
            x="Feature_Set",
            y="F1_macro",
            color="Model_Short",
            barmode="group",
            color_discrete_map=color_map_clf,
            text=clf_sub["F1_macro"].round(3),
        )
        fig_f1.update_traces(textposition="outside", textfont_size=9)
        fig_f1.add_hline(y=0.431, line_dash="dash", line_color=RUST_TERRACOTTA, annotation_text="PBL-I Champion (0.431)", annotation_position="top left")
        fig_f1.update_yaxes(range=[0.34, 0.54])
        apply_editorial_plotly_layout(fig_f1, "3-Class Motion Test Macro-F1", height=390, x_title="", y_title="Macro-F1", legend_bottom=True)
        st.plotly_chart(fig_f1, width="stretch", theme=None)

    with c_col2:
        fig_auc = px.bar(
            clf_sub,
            x="Feature_Set",
            y="AUC_ROC_ovr_macro",
            color="Model_Short",
            barmode="group",
            color_discrete_map=color_map_clf,
            text=clf_sub["AUC_ROC_ovr_macro"].round(3),
        )
        fig_auc.update_traces(textposition="outside", textfont_size=9)
        fig_auc.add_hline(y=0.658, line_dash="dash", line_color=RUST_TERRACOTTA, annotation_text="PBL-I Logistic AUC (0.658)", annotation_position="top left")
        fig_auc.update_yaxes(range=[0.60, 0.81])
        apply_editorial_plotly_layout(fig_auc, "3-Class Motion OvR Macro ROC-AUC", height=390, x_title="", y_title="OvR Macro ROC-AUC", legend_bottom=True)
        st.plotly_chart(fig_auc, width="stretch", theme=None)

    with st.expander("View Retreat-Severity Proxy, Exploratory Hazard Task & Figure 26", expanded=False):
        st.dataframe(
            df_risk[["Task", "Feature_Set", "Model", "Accuracy", "Balanced_acc", "F1_macro", "AUC_ROC_ovr_macro"]].round(4),
            width="stretch",
            hide_index=True,
        )
        show_plate_image(FIG_DIR / "fig26_pbl3_classification_soft_voting_analysis.png", "<b>Figure 26. Classification, Soft Voting & Retreat-Severity Proxy Analysis.</b>")

    # ── E.3 Confusion Matrices ───────────────────────────────────────────────
    st.markdown("### E.3 Test Set Confusion Matrices (`N = 7,009`)")
    if cm_json is not None:
        cm_c1, cm_c2, cm_c3 = st.columns([1.2, 1.0, 1.0])
        with cm_c1:
            cm_fset = st.selectbox("Feature Set for Confusion Matrix:", list(cm_json["motion_3class"].keys()), index=3, key="cm_fs_sel")
        with cm_c2:
            cm_norm = st.checkbox("Row-Normalize (Class Recall %)", value=True, key="cm_norm_chk")
        with cm_c3:
            cm_mode = st.selectbox("View Style:", ["Compare Key Ensembles Side-by-Side", "Single Model + Severity Proxy"], index=0, key="cm_mode_sel")

        labels_m = cm_json["motion_3class"][cm_fset]["labels"]
        mats = cm_json["motion_3class"][cm_fset]["matrices"]

        def build_cm_fig(mat_raw, labels_list, title_txt):
            arr = np.asarray(mat_raw, dtype=float)
            row_sums = arr.sum(axis=1, keepdims=True)
            pct = np.divide(arr, row_sums, out=np.zeros_like(arr), where=row_sums > 0) * 100.0
            z_vals = pct if cm_norm else arr
            text_vals = [[f"{int(arr[r, c]):,}<br>({pct[r, c]:.1f}%)" for c in range(len(labels_list))] for r in range(len(labels_list))]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=z_vals,
                    x=[x.replace("_Proxy", "") for x in labels_list],
                    y=[y.replace("_Proxy", "") for y in labels_list],
                    text=text_vals,
                    texttemplate="%{text}",
                    textfont=dict(size=10.5),
                    colorscale=[[0.0, "#F4F7FA"], [0.5, "#98C1D9"], [1.0, "#1B4965"]],
                    showscale=False,
                )
            )
            fig_cm.update_yaxes(autorange="reversed")
            apply_editorial_plotly_layout(fig_cm, title_txt, height=320, x_title="Predicted Class", y_title="True Class")
            return fig_cm

        if cm_mode == "Compare Key Ensembles Side-by-Side":
            k1, k2, k3 = st.columns(3, gap="small")
            with k1:
                st.plotly_chart(build_cm_fig(mats["Logistic Regression (balanced)"], labels_m, "PBL-I Baseline (Logistic Balanced)"), width="stretch", theme=None)
            with k2:
                st.plotly_chart(build_cm_fig(mats["Random Forest"], labels_m, "Random Forest (balanced_subsample)"), width="stretch", theme=None)
            with k3:
                st.plotly_chart(build_cm_fig(mats["Calibrated Hybrid Soft-Voting (RF+XGB+LR)"], labels_m, "Calibrated Hybrid Soft-Voting"), width="stretch", theme=None)
        else:
            s_col1, s_col2 = st.columns(2, gap="medium")
            with s_col1:
                chosen_m = st.selectbox("Select 3-Class Motion Model:", list(mats.keys()), index=3, key="cm_single_sel")
                st.plotly_chart(build_cm_fig(mats[chosen_m], labels_m, f"{chosen_m} ({cm_fset[:5]})"), width="stretch", theme=None)
            with s_col2:
                sev_mats = cm_json["retreat_severity_proxy"]["F_ALL (F1 + F2 + F3 Combined)"]
                st.plotly_chart(
                    build_cm_fig(sev_mats["matrices"]["Hybrid Soft-Voting (RF+XGB+LR)"], sev_mats["labels"], "Retreat-Severity Proxy: Hybrid Soft-Voting (F_ALL)"),
                    width="stretch",
                    theme=None,
                )
    else:
        st.warning("Confusion matrices artifact `models/pbl3_demo_confusion_matrices.json` not found.")

    # ── E.4 Feature Importance & Ablation ────────────────────────────────────
    st.markdown("### E.4 Multi-Modal Feature Importance & Ablation (`F1` vs `F2` vs `F3` vs `F_ALL`)")
    df_imp_c = df_imp.copy()
    def _modality(f):
        if str(f).startswith("f2_"):
            return "F2: Causal Cluster / Forward-HMM"
        if str(f).startswith("morph_") or str(f).startswith("state_") or str(f).startswith("has_causal_"):
            return "F3: Causal Morphology & Topo"
        return "F1: Spatio-Temporal Baseline"

    df_imp_c["Modality"] = df_imp_c["feature"].apply(_modality)
    imp_col1, imp_col2 = st.columns([1.4, 1.0], gap="medium")
    with imp_col1:
        top15 = df_imp_c.head(15).iloc[::-1]
        fig_imp = px.bar(
            top15,
            x="mean_ensemble_importance",
            y="feature",
            color="Modality",
            orientation="h",
            color_discrete_map={
                "F1: Spatio-Temporal Baseline": GLACIER_MID,
                "F2: Causal Cluster / Forward-HMM": AMBER_OCHRE,
                "F3: Causal Morphology & Topo": SAGE_TEAL,
            },
        )
        apply_editorial_plotly_layout(fig_imp, "Top 15 Predictors (Mean Across RF & XGBoost Reg/Clf)", height=420, x_title="Mean Normalized Importance", y_title="", legend_bottom=True)
        st.plotly_chart(fig_imp, width="stretch", theme=None)

    with imp_col2:
        mod_share = df_imp_c.groupby("Modality")[["rf_reg_importance", "xgb_reg_importance", "rf_clf_importance", "xgb_clf_importance", "mean_ensemble_importance"]].sum()
        mod_share = (mod_share.div(mod_share.sum(axis=0), axis=1) * 100.0).round(1).reset_index()
        mod_share.columns = ["Modality", "RF Reg (%)", "XGB Reg (%)", "RF Clf (%)", "XGB Clf (%)", "Mean (%)"]
        st.markdown("**Modality Contribution Share Across Ensembles**")
        st.dataframe(mod_share, width="stretch", hide_index=True)
        st.markdown(
            '<div class="editorial-callout" style="margin-top:0.6rem;">While historical rate lags (<code>F1</code>) dominate '
            'predictions when glacier records exist (56.6%), causal HMM/clusters contribute <b>28.5%</b> and physical morphology/topo contribute <b>14.9%</b> — rising dramatically when forecasting unseen glaciers without history.</div>',
            unsafe_allow_html=True,
        )

    with st.expander("View Publication Figure 27 (Full Top-20 Importance & Stacked Share)", expanded=False):
        show_plate_image(FIG_DIR / "fig27_pbl3_feature_ablation_and_importance.png", "<b>Figure 27. Multi-Modal Feature Importance Across Tree Ensembles.</b>")

    # ── E.5 Five-Fold Glacier-Grouped CV (Unseen Glaciers) ───────────────────
    st.markdown("### E.5 Five-Fold Unseen-Glacier Generalization (`GroupKFold` Without Rate History)")
    g_col1, g_col2 = st.columns(2, gap="medium")
    gcv_reg = df_gcv[df_gcv["Task"] == "Regression_MAE"]
    gcv_clf = df_gcv[df_gcv["Task"] == "Classification_MacroF1"]
    gcv_colors = {"Static F1 (No Morphology)": MUTED_SLATE, "Static F3 (+ Morphology & Topo)": GLACIER_DEEP}

    with g_col1:
        fig_gr = px.bar(
            gcv_reg,
            x="Model",
            y="Mean",
            error_y="Std",
            color="Feature_Set",
            barmode="group",
            color_discrete_map=gcv_colors,
            text=gcv_reg["Mean"].round(2),
        )
        fig_gr.update_traces(textposition="outside", textfont_size=9.5)
        fig_gr.update_yaxes(range=[14.5, 20.3])
        apply_editorial_plotly_layout(fig_gr, "Unseen-Glacier 5-Fold Regression MAE (m/yr)", height=380, x_title="", y_title="CV MAE ± SD (m/yr)", legend_bottom=True)
        st.plotly_chart(fig_gr, width="stretch", theme=None)

    with g_col2:
        fig_gc = px.bar(
            gcv_clf,
            x="Model",
            y="Mean",
            error_y="Std",
            color="Feature_Set",
            barmode="group",
            color_discrete_map=gcv_colors,
            text=gcv_clf["Mean"].round(3),
        )
        fig_gc.update_traces(textposition="outside", textfont_size=9.5)
        fig_gc.update_yaxes(range=[0.22, 0.57])
        apply_editorial_plotly_layout(fig_gc, "Unseen-Glacier 5-Fold 3-Class Macro-F1", height=380, x_title="", y_title="CV Macro-F1 ± SD", legend_bottom=True)
        st.plotly_chart(fig_gc, width="stretch", theme=None)

    with st.expander("View Publication Figure 28 (5-Fold GroupKFold Unseen Glaciers)", expanded=False):
        show_plate_image(FIG_DIR / "fig28_pbl3_unseen_glacier_grouped_cv.png", "<b>Figure 28. Spatial Generalization Gain From Static Morphology & Topography.</b>")


# ═════════════════════════════════════════════════════════════════════════════
# SECTION F: INTERACTIVE PREDICTION LABORATORY (LIVE INFERENCE)
# ═════════════════════════════════════════════════════════════════════════════
def render_section_prediction_lab(data):
    st.markdown("## F. Interactive Prediction Laboratory (Live Model Inference)")

    bundle = load_serialized_models()
    showcase = load_json_artifact("pbl3_demo_showcase_index.json") or []

    if bundle is None:
        st.error(
            "Pretrained serialized model bundle `models/pbl3_demo_models.joblib` was not found. "
            "Run `python scripts/prepare_pbl3_demo_assets.py` offline to generate it cleanly without retraining inside the UI."
        )
        return

    st.markdown(
        f"""
        <div class="editorial-callout">
            <b>Live Inference Verification (Zero Startup Retraining):</b> Models below are loaded directly from
            <code>models/pbl3_demo_models.joblib</code> (fitted exclusively on historical observations &le; 2006;
            Train+Val N = {bundle['metadata']['train_rows']:,}). Selecting any held-out observation (2007–2025, N = {bundle['metadata']['test_rows']:,})
            executes live forward prediction through the saved scikit-learn and XGBoost pipelines and compares outputs against the actual WGMS measurement.
        </div>
        """,
        unsafe_allow_html=True,
    )

    df_main = data["main"]
    te_df = df_main[df_main["split"] == "test"].copy()

    # Observation Selector Controls
    ctrl1, ctrl2 = st.columns([1.3, 1.0], gap="large")
    with ctrl1:
        mode_sel = st.radio(
            "Held-Out Test Observation Selection Mode:",
            ["Curated Landmark Glaciers (Recommended for Viva)", "Filter Any Held-Out Test Observation (N = 7,009)"],
            horizontal=True,
            key="lab_mode_sel",
        )
    with ctrl2:
        fs_choice = st.selectbox(
            "Trained Pipeline Feature Set:",
            ["F_ALL (F1 + F2 + F3 Combined)", "F3 (F1 + Causal Morphology/Topo)"],
            index=0,
            key="lab_fs_sel",
        )

    if mode_sel.startswith("Curated") and showcase:
        labels_list = [f"{item['label']} — {item['glacier_name']} ({item['begin_year']}–{item['end_year']})" for item in showcase]
        chosen_idx = st.selectbox("Select Landmark Held-Out Observation:", range(len(labels_list)), format_func=lambda i: labels_list[i], key="lab_curated_sel")
        selected_orig_idx = showcase[chosen_idx]["orig_index"]
        obs_row = df_main.loc[[selected_orig_idx]]
    else:
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            te_countries = ["All"] + sorted(te_df["country"].dropna().unique().tolist())
            c_pick = st.selectbox("Country:", te_countries, index=0, key="lab_c_pick")
        with fc2:
            m_pick = st.selectbox("Actual Motion Class:", ["All", "retreat", "stationary", "advance"], index=0, key="lab_m_pick")
        with fc3:
            need_morph = st.checkbox("Has Causal Morphology", value=True, key="lab_morph_pick")

        cand_df = te_df.copy()
        if c_pick != "All":
            cand_df = cand_df[cand_df["country"] == c_pick]
        if m_pick != "All":
            cand_df = cand_df[cand_df["motion"] == m_pick]
        if need_morph:
            cand_df = cand_df[cand_df["has_causal_morphology"] == 1]

        if len(cand_df) == 0:
            st.warning("No test observations match all active filters; broadening filter to all causal morphology rows.")
            cand_df = te_df[te_df["has_causal_morphology"] == 1]

        cand_sample = cand_df.head(150)
        row_opts = {
            idx: f"ID {int(r['glacier_id'])} · {r['glacier_name']} ({r['country']}, {int(r['begin_year']) if pd.notna(r['begin_year']) else '?'}–{int(r['end_year'])}) | Actual: {r['rate']:+.2f} m/yr [{r['motion']}]"
            for idx, r in cand_sample.iterrows()
        }
        chosen_orig_idx = st.selectbox("Select Observation:", list(row_opts.keys()), format_func=lambda k: row_opts[k], key="lab_custom_sel")
        obs_row = df_main.loc[[chosen_orig_idx]]

    r0 = obs_row.iloc[0]

    # 1. Input Feature Summary Plate
    st.markdown("### 1. Held-Out Observation Input Feature Summary")
    s1, s2, s3 = st.columns(3, gap="medium")
    with s1:
        st.markdown("**Identity & Temporal Lags (`F1`)**")
        f1_tbl = pd.DataFrame([
            ("Glacier / Country", f"{r0['glacier_name']} (ID {int(r0['glacier_id'])}, {r0['country']})"),
            ("Interval", f"{int(r0['begin_year']) if pd.notna(r0['begin_year']) else '?'} – {int(r0['end_year'])} ({r0['observation_period_years']:.2f} yr)"),
            ("Prior Obs Count", f"{int(r0['n_prior']) if pd.notna(r0['n_prior']) else 0}"),
            ("Prev Rate (raw approx)", f"{inv_slog(r0['prev_rate_slog']):+.2f} m/yr (slog={r0['prev_rate_slog']:.2f})"),
            ("3-Obs Mean (raw approx)", f"{inv_slog(r0['mean3_rate_slog']):+.2f} m/yr"),
        ], columns=["Feature", "Observed Value"])
        st.dataframe(f1_tbl, width="stretch", hide_index=True)

    with s2:
        st.markdown("**Causal Morphology & Topo (`F3`)**")
        area_km2 = (float(r0["state_area"]) / 1e6) if pd.notna(r0["state_area"]) else np.nan
        f3_tbl = pd.DataFrame([
            ("Causal State Year", f"{int(r0['state_year']) if pd.notna(r0['state_year']) else 'Unavailable'} (<= {int(r0['begin_year']) if pd.notna(r0['begin_year']) else '?'})"),
            ("Glacier Area / Length", f"{area_km2:.2f} km² / {r0['state_length']:.0f} m" if pd.notna(area_km2) else "Imputed via Train Median"),
            ("Elevation Relief / Mean", f"{r0['morph_elevation_relief']:.0f} m / {r0['morph_mean_elevation']:.0f} m" if pd.notna(r0["morph_mean_elevation"]) else "N/A"),
            ("Slope Proxy / Compactness", f"{r0['morph_slope_deg_proxy']:.1f}° / {r0['morph_compactness_proxy']:.3f}" if pd.notna(r0["morph_slope_deg_proxy"]) else "N/A"),
            ("Prior Area Growth (%)", f"{r0['state_area_growth_pct']:+.2f}%" if pd.notna(r0["state_area_growth_pct"]) else "Single-Survey Only"),
        ], columns=["Feature", "Observed Value"])
        st.dataframe(f3_tbl, width="stretch", hide_index=True)

    with s3:
        st.markdown("**Causal Sequential / Risk Context (`F2`)**")
        f2_tbl = pd.DataFrame([
            ("Train K-Means Archetype", f"Cluster {r0['f2_causal_kmeans_cluster']}"),
            ("Forward HMM Expected Rate", f"{r0['f2_hmm_expected_rate']:+.2f} m/yr"),
            ("Forward HMM P(S0 / S1 / S2)", f"{r0['f2_hmm_DisallowViterbi_prob_s0']:.2f} / {r0['f2_hmm_DisallowViterbi_prob_s1']:.2f} / {r0['f2_hmm_DisallowViterbi_prob_s2']:.2f}"),
            ("Causal Median / Retreat Frac", f"{r0['f2_causal_median_rate']:+.2f} m/yr / {100*r0['f2_causal_retreat_frac']:.0f}%"),
            ("Prior Documented Hazard / Surge", f"{int(r0['prior_documented_hazard'])} / {int(r0['prior_documented_surge'])}"),
        ], columns=["Feature", "Observed Value"])
        st.dataframe(f2_tbl, width="stretch", hide_index=True)

    # 2. Live Inference Through Loaded Models
    reg_b = bundle["reg_models"][fs_choice]
    clf_b = bundle["clf_models"][fs_choice]
    sev_b = bundle["severity_models"]

    X_reg_in = obs_row[reg_b["cols"]].copy()
    for c in reg_b["cat_cols"]:
        X_reg_in[c] = X_reg_in[c].astype(str)

    p_svr = float(inv_slog(reg_b["svr_pipe"].predict(X_reg_in))[0])
    p_rf_r = float(inv_slog(reg_b["rf_pipe"].predict(X_reg_in))[0])
    p_xgb_r = float(inv_slog(reg_b["xgb_pipe"].predict(X_reg_in))[0])
    p_vot_r = float(inv_slog(reg_b["vot_pipe"].predict(X_reg_in))[0])
    w_r = reg_b["hybrid_weights"]
    p_hyb_r = float(w_r[0] * p_svr + w_r[1] * p_rf_r + w_r[2] * p_xgb_r)

    X_clf_in = obs_row[clf_b["cols"]].copy()
    for c in clf_b["cat_cols"]:
        X_clf_in[c] = X_clf_in[c].astype(str)
    X_clf_mat = clf_b["preprocessor"].transform(X_clf_in)

    pr_lr = clf_b["lr_model"].predict_proba(X_clf_mat)[0]
    pr_rf = clf_b["rf_model"].predict_proba(X_clf_mat)[0]
    pr_xgb = clf_b["xgb_model"].predict_proba(X_clf_mat)[0]
    pr_soft = 0.5 * pr_rf + 0.5 * pr_xgb

    wc = clf_b["hyb_weights"]
    mc = np.asarray(clf_b["hyb_multipliers"], dtype=float)
    pr_hyb = (wc[0] * pr_rf + wc[1] * pr_xgb + wc[2] * pr_lr) * mc
    pr_hyb /= pr_hyb.sum()

    cls_names = clf_b["classes"]  # ['advance', 'retreat', 'stationary']
    pred_soft_cls = cls_names[int(np.argmax(pr_soft))]
    pred_hyb_cls = cls_names[int(np.argmax(pr_hyb))]

    # Retreat-Severity Proxy Live Prediction
    X_sev_in = obs_row[sev_b["cols"]].copy()
    for col in ["country", "gtng_region", "f2_causal_kmeans_cluster"]:
        if col in X_sev_in.columns:
            X_sev_in[col] = X_sev_in[col].astype(str)
    X_sev_mat = sev_b["preprocessor"].transform(X_sev_in)
    pr_sev_rf = sev_b["rf_model"].predict_proba(X_sev_mat)[0]
    pr_sev_xgb = sev_b["xgb_model"].predict_proba(X_sev_mat)[0]
    pr_sev_lr = sev_b["lr_model"].predict_proba(X_sev_mat)[0]
    ws = sev_b["soft_weights"]
    pr_sev_soft = ws[0] * pr_sev_rf + ws[1] * pr_sev_xgb + ws[2] * pr_sev_lr
    pred_sev_cls = sev_b["classes"][int(np.argmax(pr_sev_soft))]

    actual_rate = float(r0["rate"])
    actual_motion = str(r0["motion"])
    actual_sev = str(r0["retreat_severity_proxy"])

    st.markdown("### 2. Live Predictions vs. Actual WGMS Outcomes")
    out1, out2 = st.columns([1.05, 1.15], gap="large")

    with out1:
        st.markdown("**Live Regression Predictions (`m/year`)**")
        reg_live_rows = [
            {"Model": f"Linear SVR (C={reg_b['svr_c']})", "Predicted Rate (m/yr)": p_svr, "Actual Rate (m/yr)": actual_rate, "Abs Error (m/yr)": abs(p_svr - actual_rate)},
            {"Model": f"Random Forest (d={reg_b['rf_d']})", "Predicted Rate (m/yr)": p_rf_r, "Actual Rate (m/yr)": actual_rate, "Abs Error (m/yr)": abs(p_rf_r - actual_rate)},
            {"Model": f"XGBoost (d={reg_b['xgb_cfg'][1]})", "Predicted Rate (m/yr)": p_xgb_r, "Actual Rate (m/yr)": actual_rate, "Abs Error (m/yr)": abs(p_xgb_r - actual_rate)},
            {"Model": "VotingRegressor (RF + XGB)", "Predicted Rate (m/yr)": p_vot_r, "Actual Rate (m/yr)": actual_rate, "Abs Error (m/yr)": abs(p_vot_r - actual_rate)},
            {"Model": f"Hybrid (w={w_r[0]:.2f}/{w_r[1]:.2f}/{w_r[2]:.2f})", "Predicted Rate (m/yr)": p_hyb_r, "Actual Rate (m/yr)": actual_rate, "Abs Error (m/yr)": abs(p_hyb_r - actual_rate)},
        ]
        st.dataframe(pd.DataFrame(reg_live_rows).round(2), width="stretch", hide_index=True)

        # Headline Actual vs Predicted Summary Bar
        st.markdown(
            f"""
            <div style="background:{CARD_BG}; border:1px solid {BORDER_RULE}; padding:0.75rem 0.95rem; margin-top:0.5rem;">
                <b>Headline Live Regression Check ({fs_choice[:5]}):</b><br>
                VotingRegressor Prediction: <b>{p_vot_r:+.2f} m/yr</b> &nbsp;|&nbsp;
                Hybrid Ensemble Prediction: <b>{p_hyb_r:+.2f} m/yr</b> &nbsp;|&nbsp;
                <b>Actual WGMS Rate: {actual_rate:+.2f} m/yr</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with out2:
        st.markdown("**Live 3-Class Motion Probabilities & Classification**")
        prob_df = pd.DataFrame({
            "Model": ["Logistic Regression", "Random Forest", "XGBoost", "Soft Voting (RF+XGB)", "Calibrated Hybrid Soft-Voting"],
            "P(advance)": [pr_lr[0], pr_rf[0], pr_xgb[0], pr_soft[0], pr_hyb[0]],
            "P(retreat)": [pr_lr[1], pr_rf[1], pr_xgb[1], pr_soft[1], pr_hyb[1]],
            "P(stationary)": [pr_lr[2], pr_rf[2], pr_xgb[2], pr_soft[2], pr_hyb[2]],
            "Predicted Class": [
                cls_names[int(np.argmax(pr_lr))],
                cls_names[int(np.argmax(pr_rf))],
                cls_names[int(np.argmax(pr_xgb))],
                pred_soft_cls,
                pred_hyb_cls,
            ],
        })
        fig_prob = go.Figure()
        cls_colors = {"P(retreat)": RUST_TERRACOTTA, "P(stationary)": AMBER_OCHRE, "P(advance)": GLACIER_MID}
        for c_key, col_hex in cls_colors.items():
            fig_prob.add_trace(go.Bar(
                y=prob_df["Model"],
                x=prob_df[c_key] * 100.0,
                name=c_key,
                orientation="h",
                marker_color=col_hex,
                text=[f"{v*100:.1f}%" if v >= 0.08 else "" for v in prob_df[c_key]],
                textposition="inside",
            ))
        fig_prob.update_layout(barmode="stack")
        fig_prob.update_xaxes(range=[0, 100])
        apply_editorial_plotly_layout(fig_prob, f"Live Class Probabilities (Actual Motion: {actual_motion.upper()})", height=275, x_title="Predicted Probability (%)", y_title="", legend_bottom=False)
        st.plotly_chart(fig_prob, width="stretch", theme=None)

        match_str = "MATCH" if pred_hyb_cls == actual_motion else "MISMATCH"
        st.markdown(
            f"""
            <div style="background:{CARD_BG}; border:1px solid {BORDER_RULE}; padding:0.75rem 0.95rem;">
                <b>3-Class Motion Verdict:</b> Calibrated Hybrid predicts <b><code>{pred_hyb_cls}</code></b>
                (Soft-Vote: <code>{pred_soft_cls}</code>) vs Actual <b><code>{actual_motion}</code></b> [{match_str}]<br>
                <b>Retreat-Severity Proxy (F_ALL):</b> Predicted <code>{pred_sev_cls}</code> (Actual: <code>{actual_sev}</code>, threshold &le; -23.02 m/yr)
            </div>
            """,
            unsafe_allow_html=True,
        )


# ═════════════════════════════════════════════════════════════════════════════
# SECTION G: LIMITATIONS & CONCLUSION
# ═════════════════════════════════════════════════════════════════════════════
def render_section_limitations_conclusion():
    st.markdown("## G. Scientific Limitations & Concluding Synthesis")

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown("### Methodological Limitations & Scope Boundaries")
        st.markdown(
            """
            1. **Four-Scene SAM Scope vs. Regional Alpine Inventories:** Pretrained SAM (ViT-B) was benchmarked on
               four representative valley glaciers (`Rhonegletscher`, `Grosser Aletsch`, `Athabasca`, `Pasterze`) using
               RGB imagery rather than the full 1,593-glacier multi-spectral + DEM DL4GAM Alps dataset.
            2. **Optical Debris-Cover Ambiguity:** As observed on `Athabasca Glacier (IoU = 0.394)`, supraglacial moraine
               debris shares RGB reflectance with adjacent bedrock; accurate automated terminus delineation on heavily
               debris-covered tongues requires SWIR bands (NDSI) and DEM slope/dh-dt inputs.
            3. **Decoupled SAM & Tabular Ensembles:** In PBL-III, SAM demonstrates satellite geometric extraction on four
               real glaciers while the 45,088-row ensemble experiments rely on verified causal WGMS `state.csv` morphology.
            4. **Extreme Tail Variance & Class Imbalance:** Surge-type glaciers produce multi-hundred-meter outlier spikes,
               keeping Test $R^2$ modest (`+0.034`) despite strong typical accuracy (`MedAE = 7.26 m/yr`). Meanwhile,
               global warming shifted retreat prevalence from `75.5%` (Train) to `90.7%` (Test), limiting `stationary` recall.
            5. **Motion vs. Physical Hazard Distinction:** Documented hazards (`event.csv`) remain rare in Test (`95 / 7,009 = 1.36%`),
               so operational early-warning risk modeling must remain distinct from terminus motion and retreat-severity proxies.
            """
        )
    with col2:
        st.markdown("### Concluding Synthesis & Future Work")
        st.markdown(
            """
            - **Zero-Leakage Multi-Modal Gains Verified:** Enforcing causal `state_year <= begin_year` linkage and
              forward-only HMM filtering improves Test 3-class Macro-F1 from **0.431** (`PBL-I Logistic`) to **0.493**
              (`Random Forest`) and OvR ROC-AUC to **0.772** (`Soft Voting RF+XGB`), while cutting Regression MAE to
              **19.806 m/yr** (**18.600 m/yr** on morphology-complete glaciers; **6.991 m/yr** Voting MedAE).
            - **Spatial Generalization Bottleneck Resolved:** Static `state.csv` geometry and elevation topography cut
              5-fold unseen-glacier `GroupKFold` MAE from `17.769` to **16.720 m/yr** and lift unseen-glacier
              Macro-F1 from `0.318` to **0.509**.
            - **Domain-Prompted Vision Validation:** Supplying domain box/point prompts lifts pretrained SAM ViT-B
              mean IoU by **3.8&times;** (**0.153 $\\rightarrow$ 0.579**, Dice **0.727**) while halving CPU runtime.
            - **Next Research Milestone:** Fuse prompt-guided multi-temporal Sentinel-2 SAM contours (with NDSI &
              DEM terrain channels) directly into continental WGMS forecast pipelines at annual cadence.
            """
        )

    st.markdown(
        f'<div style="border-top:1px solid {BORDER_RULE}; padding-top:0.8rem; margin-top:1.5rem; font-size:0.82rem; color:{MUTED_SLATE};">'
        "All tables, figures, and live model evaluations reflect immutable PBL-III experimental outputs saved in "
        "<code>results/pbl3_*.csv</code> and <code>models/pbl3_demo_models.joblib</code>. Existing PBL-I and PBL-II deliverables remain unmodified."
        "</div>",
        unsafe_allow_html=True,
    )


# ═════════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════
def main():
    inject_academic_css()
    data = load_all_results()

    # Editorial Masthead
    st.markdown(
        '<div class="journal-kicker">Computer Science PBL-III · Cryospheric Machine Learning Monograph &amp; Experimental Portal</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        "<h1>Glacier Growth Monitoring and Risk Prediction Using Segment Anything Model (SAM) and Hybrid Ensemble Learning</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="subtitle-deck">Integrating Causal WGMS Terminus &amp; Morphological Histories, Foundation Vision Segmentation (SAM ViT-B), '
        "and Signed-Log / Soft-Voting Hybrid Ensembles Under Zero-Leakage Validation</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="meta-byline">'
        "<span><b>Lineage:</b> PBL-I Baselines &rarr; PBL-II Clustering/HMM &rarr; PBL-III SAM + Ensembles</span>"
        "<span><b>Corpus:</b> WGMS FoG (45,088 rows, 2,482 glaciers, 41 countries)</span>"
        "<span><b>Validation:</b> Strict Temporal Split (Test 2007–2025) &amp; 5-Fold Unseen-Glacier GroupKFold</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    nav_options = [
        "All Sections (Monograph View)",
        "A. Overview",
        "B. Data & Methodology",
        "C. SAM Segmentation",
        "D. Predictive Modelling",
        "E. Experimental Findings",
        "F. Prediction Laboratory (Live)",
        "G. Limitations & Conclusion",
        "H. Satellite Monitoring & Forecasting (Andes · Alps · Himalayas)",
    ]
    nav_choice = st.radio("Research Portal Navigation", nav_options, index=0, horizontal=True, label_visibility="collapsed", key="main_nav")

    if nav_choice == "All Sections (Monograph View)":
        render_section_overview(data)
        render_section_data_methodology(data)
        render_section_segmentation(data)
        render_section_predictive_modelling()
        render_section_experimental_findings(data)
        render_section_prediction_lab(data)
        render_section_limitations_conclusion()
    elif nav_choice == "A. Overview":
        render_section_overview(data)
    elif nav_choice == "B. Data & Methodology":
        render_section_data_methodology(data)
    elif nav_choice == "C. SAM Segmentation":
        render_section_segmentation(data)
    elif nav_choice == "D. Predictive Modelling":
        render_section_predictive_modelling()
    elif nav_choice == "E. Experimental Findings":
        render_section_experimental_findings(data)
    elif nav_choice == "F. Prediction Laboratory (Live)":
        render_section_prediction_lab(data)
    elif nav_choice == "G. Limitations & Conclusion":
        render_section_limitations_conclusion()
    elif nav_choice.startswith("H. Satellite"):
        import sys as _sys
        _sp = os.path.join(ROOT, "simple_pbl3")
        if _sp not in _sys.path:
            _sys.path.insert(0, _sp)
        from satellite_section import render_satellite_monitoring_section
        render_satellite_monitoring_section(st)


if __name__ == "__main__":
    main()
