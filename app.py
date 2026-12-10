import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import streamlit as st

st.set_page_config(page_title="PasteCore v1.1 — Backfill Engineering Workbench", layout="wide")

# Paths (works seamlessly in Google Colab/Drive, local clone, and Streamlit Cloud)
BASE_DIR = "/content/drive/MyDrive/PasteCore_Data"
if not os.path.exists(BASE_DIR):
    BASE_DIR = "."

DIG_DIR   = os.path.join(BASE_DIR, "02_Digitised")
DATA_DIR  = os.path.join(BASE_DIR, "03_Dataset")
CLEAN_CSV = os.path.join(DATA_DIR, "PasteCore_Cleaned_RealCases.csv")
META_CSV  = os.path.join(DATA_DIR, "site_metadata.csv")
LOMO_CSV  = os.path.join(DATA_DIR, "LOMO_7Sites_Results.csv")

# Default conformal upper-bound margin from 7-fold nested-LOMO validation (+37.14 kPa)
DEFAULT_Q90_KPA = 37.14
if os.path.exists(LOMO_CSV):
    try:
        DEFAULT_Q90_KPA = float(pd.read_csv(LOMO_CSV)["Conformal_q90_kPa"].mean())
    except Exception:
        pass

def multistage_phys(t, rr, ts1, te1, ts2, te2, s2_att, cv, k_arch, r_inf):
    dt1 = np.maximum(te1 - ts1, 1.0)
    r1  = np.clip((t - ts1) / dt1, 0.0, 1.0)
    d1  = r_inf + (1.0 - r_inf) * np.exp(-cv * np.maximum(t - te1, 0.0))
    p1  = (19.5 * rr * dt1 * k_arch) * r1 * d1

    has_s2 = 1.0 if te2 > ts2 else 0.0
    dt2 = max(te2 - ts2, 1.0)
    r2  = np.clip((t - ts2) / dt2, 0.0, 1.0)
    d2  = r_inf + (1.0 - r_inf) * np.exp(-cv * np.maximum(t - te2, 0.0))
    p2  = has_s2 * s2_att * (19.5 * rr * dt2 * k_arch) * r2 * d2
    return p1 + p2

st.title("PasteCore v1.1 — Physics-Informed Paste Backfill Workbench")
st.caption("Multi-Stage Retaining-Wall Pressure, Live Bayesian Site Updating, Conformal Safety Bounds & Indian Fly Ash–OB Mix Optimizer | IIT (ISM) Dhanbad")

tab1, tab2, tab3 = st.tabs([
    "1. Retaining-Wall Pressure & Live Site Updating",
    "2. BCCL Fly Ash–OB Cost & CO₂ Optimizer",
    "3. Benchmark Dataset Explorer"
])

# ==============================================================================
# TAB 1: RETAINING-WALL PRESSURE, LIVE BAYESIAN UPDATING & CONFORMAL DESIGN
# ==============================================================================
with tab1:
    st.subheader("Retaining-Wall Pressure Forecast, Bayesian Early-Pour Calibration & Conformal Safety Envelope")
    c1, c2 = st.columns([1, 2])

    with c1:
        st.markdown("**1. Pour Schedule & Prior Parameters**")
        rise_rate = st.slider("Fill Rise Rate (m/hr)", 0.10, 0.85, 0.45, 0.05)
        t_s1      = st.number_input("Stage 1 Barricade Arrival Time (hr)", 0.0, 100.0, 0.0, 1.0)
        t_e1      = st.number_input("Stage 1 Pour End Time (hr)", 4.0, 300.0, 24.0, 2.0)
        two_stage = st.checkbox("Include Stage 2 Pour (Plug + Main Fill)", value=False)
        if two_stage:
            t_s2   = st.number_input("Stage 2 Start Time (hr)", float(t_e1), 350.0, float(t_e1 + 24.0), 4.0)
            t_e2   = st.number_input("Stage 2 End Time (hr)", float(t_s2 + 4.0), 450.0, float(t_s2 + 24.0), 4.0)
            s2_att = st.slider("Stage 2 Arching Attenuation Factor", 0.15, 1.00, 0.50, 0.05)
        else:
            t_s2, t_e2, s2_att = 0.0, 0.0, 0.50

        k_arch   = st.slider("Effective Arching Ratio (k_arch)", 0.05, 0.90, 0.45, 0.05)
        cv_decay = st.slider("Post-Pour Decay Rate (c_v, 1/hr)", 0.002, 0.080, 0.015, 0.002, format="%.3f")
        r_inf    = st.slider("Locked-In Hydration Stress Floor (r_inf)", 0.05, 0.85, 0.50, 0.05)
        wall_cap = st.number_input("Retaining-Wall Design Capacity (kPa)", 50, 1000, 250, 10)
        q90_margin = st.number_input("Conformal Upper-Bound Margin (kPa)", 0.0, 100.0, round(DEFAULT_Q90_KPA, 2), 1.0)

        st.markdown("**2. Field Curve Overlay or Live Telemetry Upload**")
        curve_files = sorted(glob.glob(os.path.join(DIG_DIR, "*_wall_pressure_curve.csv")))
        curve_names = ["None (Custom Forecast Only)"] + [os.path.basename(f).replace("_wall_pressure_curve.csv", "") for f in curve_files]
        selected_curve = st.selectbox("Overlay Digitized Benchmark Curve", curve_names)
        uploaded_csv = st.file_uploader("Upload Early-Pour Sensor CSV (columns: time_hr, horiz_wall_pressure_kpa)", type=["csv"])

    with c2:
        t_horizon = max(140.0, float(max(t_e1, t_e2) * 3.0))
        obs_df = None

        if uploaded_csv is not None:
            obs_df = pd.read_csv(uploaded_csv).sort_values("time_hr")
            t_horizon = max(t_horizon, float(obs_df["time_hr"].max() * 1.2))
        elif selected_curve != "None (Custom Forecast Only)":
            obs_df = pd.read_csv(os.path.join(DIG_DIR, f"{selected_curve}_wall_pressure_curve.csv")).sort_values("time_hr")
            obs_df["time_hr"] = obs_df["time_hr"] - obs_df["time_hr"].min()
            t_horizon = max(t_horizon, float(obs_df["time_hr"].max() * 1.1))
            if os.path.exists(META_CSV):
                mdf = pd.read_csv(META_CSV).set_index("mine_id")
                if selected_curve in mdf.index:
                    m = mdf.loc[selected_curve]
                    rise_rate, t_s1, t_e1, t_s2, t_e2, s2_att = (
                        float(m["rise_rate_m_hr"]), float(m["t_s1"]), float(m["t_e1"]),
                        float(m["t_s2"]), float(m["t_e2"]), float(m["s2_atten"])
                    )

        # Optional live Bayesian MAP calibration on uploaded early-pour points
        calib_note = "Prior Parameters"
        if uploaded_csv is not None and obs_df is not None and len(obs_df) >= 3:
            def map_obj(params):
                cv_p, k_p, r_p = params
                pred_c = multistage_phys(obs_df["time_hr"].values, rise_rate, t_s1, t_e1, t_s2, t_e2, s2_att, cv_p, k_p, r_p)
                mse = np.mean((pred_c - obs_df["horiz_wall_pressure_kpa"].values)**2)
                prior = 2.0 * (np.log(k_p) - np.log(k_arch))**2 + 25.0 * (np.log(cv_p) - np.log(cv_decay))**2 + 15.0 * (r_p - r_inf)**2
                return mse + prior

            opt = minimize(map_obj, [cv_decay, k_arch, r_inf], bounds=[(0.0005, 0.2), (0.01, 0.95), (0.05, 0.90)])
            cv_decay, k_arch, r_inf = [float(x) for x in opt.x]
            calib_note = f"Bayesian MAP Calibrated (k_arch={k_arch:.2f}, c_v={cv_decay:.3f}, r_inf={r_inf:.2f})"

        t = np.linspace(0.0, t_horizon, 250)
        p_pred  = multistage_phys(t, rise_rate, t_s1, t_e1, t_s2, t_e2, s2_att, cv_decay, k_arch, r_inf)
        p_upper = p_pred + q90_margin

        peak_upper  = float(p_upper.max())
        min_wall_mm = 120.0 + 0.85 * peak_upper

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Nominal Peak Pressure", f"{p_pred.max():.1f} kPa")
        m2.metric("Conformal Upper Bound", f"{peak_upper:.1f} kPa", f"+{q90_margin:.1f} kPa")
        m3.metric("Min. Wall Thickness", f"{min_wall_mm:.0f} mm")
        m4.metric("Safety Status", "SAFE" if peak_upper <= wall_cap else "UNSAFE")
        st.caption(f"Active Model State: {calib_note}")

        fig, ax = plt.subplots(figsize=(8.8, 4.3))
        ax.plot(t, p_pred, color="#1f77b4", lw=2.2, label="PasteCore Physics-Informed Forecast")
        ax.fill_between(t, p_pred, p_upper, color="#1f77b4", alpha=0.20, label=f"Conformal Safety Envelope (+{q90_margin:.1f} kPa)")
        ax.axhline(wall_cap, color="#d62728", ls="--", lw=1.5, label=f"Wall Capacity ({wall_cap} kPa)")

        if obs_df is not None:
            lbl = "Uploaded Sensor Telemetry" if uploaded_csv is not None else f"Field Data: {selected_curve}"
            ax.scatter(obs_df["time_hr"], obs_df["horiz_wall_pressure_kpa"], color="black", s=20, zorder=5, label=lbl)

        ax.set_xlabel("Elapsed Time (hr)")
        ax.set_ylabel("Horizontal Retaining-Wall Pressure (kPa)")
        ax.set_title("Retaining-Wall Load Forecast & Conformal Upper Bound")
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.3)
        st.pyplot(fig)

# ==============================================================================
# TAB 2: BCCL FLY ASH-OB COST & CO2 OPTIMIZER
# ==============================================================================
with tab2:
    st.subheader("Indian Class F Fly Ash–Overburden Mix & Cost–CO₂ Optimizer")
    c1, c2 = st.columns([1, 2])

    with c1:
        target_ucs = st.slider("Target 56-Day In-Situ UCS (kPa)", 500, 2500, 1000, 50)
        curing_age = st.selectbox("Design Curing Age (days)", [28, 56, 90], index=1)
        st.markdown("**Regional Unit Costs (₹/tonne)**")
        cost_opc  = st.number_input("OPC 43/53 (₹/t)", 4000, 12000, 7500, 100)
        cost_ggbs = st.number_input("GGBS (₹/t)", 1500, 6000, 3200, 100)
        cost_fa   = st.number_input("Class F Fly Ash (₹/t)", 0, 1500, 400, 50)
        cost_ob   = st.number_input("Crushed Coal OB (₹/t)", 0, 1000, 250, 50)

    CO2 = {"OPC": 850.0, "GGBS": 70.0, "FA": 15.0, "OB": 8.0, "WATER": 0.5, "PUMP": 6.0}
    rows = []
    for opc in [2, 3, 4, 5, 6, 7]:
        for ggbs in [0, 2, 4]:
            for fa_share in [0.3, 0.5, 0.7]:
                dry_t = 1.45
                m_opc, m_ggbs = dry_t * opc / 100.0, dry_t * ggbs / 100.0
                rem = dry_t - m_opc - m_ggbs
                m_fa, m_ob = rem * fa_share, rem * (1.0 - fa_share)

                cost_m3 = m_opc*cost_opc + m_ggbs*cost_ggbs + m_fa*cost_fa + m_ob*cost_ob + 0.45*20.0 + 180.0
                co2_m3  = m_opc*CO2["OPC"] + m_ggbs*CO2["GGBS"] + m_fa*CO2["FA"] + m_ob*CO2["OB"] + 0.45*CO2["WATER"] + CO2["PUMP"]
                eff_binder = opc + 0.65 * ggbs + 0.15 * (fa_share * 10.0)
                pred_ucs = float(np.exp(5.146 + 0.106 * eff_binder + 0.342 * np.log1p(curing_age)))
                rows.append({
                    "OPC (%)": opc, "GGBS (%)": ggbs, "FA:OB": f"{int(fa_share*100)}:{int((1-fa_share)*100)}",
                    "Cost (₹/m³)": round(cost_m3, 1), "CO₂ (kg/m³)": round(co2_m3, 1),
                    f"Pred. {curing_age}d UCS (kPa)": round(pred_ucs, 0)
                })

    df_mix = pd.DataFrame(rows)
    ucs_col = f"Pred. {curing_age}d UCS (kPa)"
    feasible = df_mix[df_mix[ucs_col] >= target_ucs].sort_values("Cost (₹/m³)")

    with c2:
        if len(feasible) > 0:
            best = feasible.iloc[0]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Optimal Mix", f"{best['OPC (%)']}% OPC + {best['GGBS (%)']}% GGBS")
            k2.metric("FA : OB Ratio", best["FA:OB"])
            k3.metric("Paste Cost", f"₹{best['Cost (₹/m³)']:.0f} / m³")
            k4.metric("Embodied Carbon", f"{best['CO₂ (kg/m³)']:.1f} kg CO₂/m³")
        else:
            best = None
            st.warning("No mix meets the selected target UCS. Try lowering target UCS or increasing curing age.")

        fig2, ax2 = plt.subplots(figsize=(8.5, 4.2))
        sc = ax2.scatter(df_mix["CO₂ (kg/m³)"], df_mix["Cost (₹/m³)"], c=df_mix[ucs_col], cmap="viridis", s=55, alpha=0.85)
        if best is not None:
            ax2.scatter(best["CO₂ (kg/m³)"], best["Cost (₹/m³)"], color="red", s=160, marker="*", zorder=6, label="Optimal Feasible Mix")
            ax2.legend()
        plt.colorbar(sc, ax=ax2, label=ucs_col)
        ax2.set_xlabel("Embodied Carbon (kg CO₂ / m³)")
        ax2.set_ylabel("Unit Mix Cost (₹ / m³)")
        ax2.set_title("Cost vs. Embodied CO₂ Pareto Frontier (Indian Fly Ash–OB Pastes)")
        ax2.grid(alpha=0.3)
        st.pyplot(fig2)

        st.dataframe(feasible.head(8) if len(feasible) > 0 else df_mix.head(8), use_container_width=True)

# ==============================================================================
# TAB 3: LIVE BENCHMARK DATASET EXPLORER
# ==============================================================================
with tab3:
    st.subheader("PasteCore_Data — Live Benchmark Dataset Explorer")
    if os.path.exists(CLEAN_CSV):
        df_real = pd.read_csv(CLEAN_CSV)
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Total Extracted Cases", len(df_real))
        s2.metric("Unique Studies (PDFs)", df_real["source_id"].nunique())
        s3.metric("Unique Mine / Test IDs", df_real["mine_id_clean"].nunique())
        s4.metric("Digitized Field Curves", len(curve_files))

        src_filter = st.multiselect("Filter by Source ID", sorted(df_real["source_id"].dropna().unique()))
        view_df = df_real[df_real["source_id"].isin(src_filter)] if src_filter else df_real
        st.dataframe(view_df, use_container_width=True, height=400)
    else:
        st.info(f"Dataset CSV not found at {CLEAN_CSV}. Mount Google Drive or place PasteCore_Cleaned_RealCases.csv in 03_Dataset/.")
