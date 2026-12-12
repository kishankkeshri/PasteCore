import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import streamlit as st

st.set_page_config(
    page_title="PasteCore v3.1 — Barricade Pressure & TARP Explorer",
    page_icon="🛡️",
    layout="wide",
)

# ------------------------------------------------------------------------------
# PATH RESOLUTION (Works seamlessly on Streamlit Cloud, local git clone, & Drive)
# ------------------------------------------------------------------------------
def find_path(*candidates):
    for p in candidates:
        if os.path.exists(p):
            return p
    return candidates[0]

CURVE_DIR = find_path(
    "data/curves_0p5h",
    "02c_v3_Manual_WPD_Curves",
    "/content/drive/MyDrive/PasteCore_Data/02c_v3_Manual_WPD_Curves",
)
META_CSV = find_path(
    "data/v3_field_metadata.csv",
    "v3_field_metadata.csv",
    os.path.join(CURVE_DIR, "v3_field_metadata.csv"),
    "/content/drive/MyDrive/PasteCore_Data/02c_v3_Manual_WPD_Curves/v3_field_metadata.csv",
)
RES_DIR = find_path(
    "results",
    "03_Dataset/v3_Results",
    "/content/drive/MyDrive/PasteCore_Data/03_Dataset/v3_Results",
)
FIG_DIR = find_path(
    "figures",
    "05_Code/figures_v3_StopThePour",
    "/content/drive/MyDrive/PasteCore_Data/05_Code/figures_v3_StopThePour",
)

# ------------------------------------------------------------------------------
# EXACT PROTOCOL v3.0 BAYESIAN GRID ENGINE (100x100, ZERO RANDOM SEEDS)
# ------------------------------------------------------------------------------
S_GRID = np.geomspace(0.1, 40.0, 100)
TAU_GRID = np.geomspace(1.5, 120.0, 100)
SS_2D, TT_2D = np.meshgrid(S_GRID, TAU_GRID, indexing="ij")

# Verified Stage-1 training curve fits across the 9 field mines (Protocol v3.0)
TRAINING_FITS = pd.DataFrame([
    ("CAYELI_685N20",    "CAYELI",          2.7700,  16.681),
    ("CAYELI_715N22",    "CAYELI",          6.4671,  86.805),
    ("GEORGE_FISHER",    "GEORGE_FISHER",   5.1272,  23.101),
    ("LUOHE_IRON",       "LUOHE_IRON",      0.5284, 120.000),
    ("RED_LAKE",         "RED_LAKE",        0.3308,  62.279),
    ("WILLIAMS_9415",    "WILLIAMS",        4.9074,   7.279),
    ("WILLIAMS_9500L70", "WILLIAMS",        5.4693,   6.476),
    ("MINEX_STOPE_A",    "MINE_X",         21.1147,   4.092),
    ("MINEX_STOPE_C",    "MINE_X",         16.3078,   8.329),
    ("LANFRANCHI_382A",  "LANFRANCHI",      7.5646,   7.684),
    ("NTO_073L",         "NEWMONT_TANAMI",  1.0674,  54.424),
    ("NTO_100D",         "NEWMONT_TANAMI",  3.1001,   8.867),
    ("WU2025_IRON_G1",   "CHINA_IRON_WU25", 0.1000,  57.686),
], columns=["curve_id", "mine_group", "S_fit", "tau_fit"])


@st.cache_data
def get_mine_weighted_prior(held_mine: str):
    fit_path = os.path.join(RES_DIR, "v3_LOMO_Training_Curve_Fits.csv")
    fdf = pd.read_csv(fit_path) if os.path.exists(fit_path) else TRAINING_FITS
    tr = fdf[fdf["mine_group"] != held_mine]
    if len(tr) == 0:
        tr = fdf
    by_m = tr.groupby("mine_group").agg(
        ln_S=("S_fit", lambda x: float(np.mean(np.log(x)))),
        ln_tau=("tau_fit", lambda x: float(np.mean(np.log(x)))),
    )
    infl = np.sqrt(1.0 + 1.0 / len(by_m))
    p_S = (float(by_m["ln_S"].mean()), max(float(by_m["ln_S"].std(ddof=1)) * infl, 0.50))
    p_tau = (float(by_m["ln_tau"].mean()), max(float(by_m["ln_tau"].std(ddof=1)) * infl, 0.40))
    return p_S, p_tau


def grid_quantiles(v2d, w2d, qs=(0.10, 0.50, 0.90)):
    v, w = v2d.ravel(), w2d.ravel()
    order = np.argsort(v)
    cw = np.cumsum(w[order])
    return [float(v[order[min(np.searchsorted(cw, q), len(v) - 1)]]) for q in qs]


@st.cache_data
def run_pour_simulation(t_tuple, y_tuple, ts1, te1, ts2, te2, held_mine, cap_kpa, sig=3.5, df=4.0):
    t_arr = np.asarray(t_tuple, dtype=float)
    y_arr = np.asarray(y_tuple, dtype=float)
    (mu_S, sd_S), (mu_T, sd_T) = get_mine_weighted_prior(held_mine)

    lp_S = -0.5 * ((np.log(S_GRID) - mu_S) / sd_S) ** 2
    lp_S -= np.max(lp_S)
    w_S = np.exp(lp_S)
    w_S /= np.sum(w_S)
    lp_S = np.log(w_S + 1e-300)

    lp_T = -0.5 * ((np.log(TAU_GRID) - mu_T) / sd_T) ** 2
    lp_T -= np.max(lp_T)
    w_T = np.exp(lp_T)
    w_T /= np.sum(w_T)

    stages = [(float(ts1), float(te1), 1)]
    if float(te2) > float(ts2):
        stages.append((float(ts2), float(te2), 2))

    rows = []
    snaps = {}
    stage_meta = {}
    for t0, tend, st_num in stages:
        dur = max(tend - t0, 0.5)
        idx = np.where((t_arr >= t0 - 1e-6) & (t_arr <= tend + 1e-6))[0]
        if len(idx) == 0:
            continue
        P0 = float(y_arr[idx[0]])
        stage_meta[st_num] = (t0, tend, P0, dur)
        log_post = lp_S[:, None] + np.log(w_T[None, :] + 1e-300)
        stage_end_pk = P0 + SS_2D * TT_2D * (1.0 - np.exp(-dur / TT_2D))

        for k in idx:
            tk, yk = float(t_arr[k]), float(y_arr[k])
            dt_el = max(tk - t0, 0.0)
            if dt_el > 0.0:
                pred = P0 + SS_2D * TT_2D * (1.0 - np.exp(-dt_el / TT_2D))
                r = (yk - pred) / sig
                log_post = log_post - 0.5 * (df + 1.0) * np.log1p((r ** 2) / df)
            w = np.exp(log_post - np.max(log_post))
            w /= np.sum(w)
            rem_pk = np.maximum(stage_end_pk, yk)
            p10, p50, p90 = grid_quantiles(rem_pk, w)
            p_ex = float(np.sum(w[rem_pk > cap_kpa]))
            rows.append({
                "t": tk, "y": yk, "stage": st_num, "elapsed_stage_hr": dt_el,
                "p10": p10, "p50": p50, "p90": p90, "p_ex": p_ex,
            })
            snaps[round(tk, 3)] = (w.copy(), st_num)
        # Carry Stage 1 marginal on tau forward to Stage 2
        w_T = np.sum(w, axis=0)
        w_T /= np.sum(w_T)

    return pd.DataFrame(rows), snaps, stage_meta


def first_debounced_alarm(tr_df, cond_arr, burn_in=2.0, debounce=2):
    for _, grp in tr_df.groupby("stage", sort=True):
        streak = 0
        for i in grp.index.values:
            if (tr_df.loc[i, "elapsed_stage_hr"] >= burn_in - 1e-6) and cond_arr[i]:
                streak += 1
                if streak >= debounce:
                    return float(tr_df.loc[i, "t"])
            else:
                streak = 0
    return np.nan


@st.cache_data
def load_metadata():
    if os.path.exists(META_CSV):
        return pd.read_csv(META_CSV)
    return pd.DataFrame()


@st.cache_data
def load_curve_csv(curve_id, t_offset_hr=0.0):
    p = os.path.join(CURVE_DIR, f"{curve_id}_consensus_0p5h.csv")
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p).sort_values("time_hr")
    t = (df["time_hr"].values - df["time_hr"].min()) + float(t_offset_hr)
    y = df["horiz_wall_pressure_kpa"].values
    return t, y


# Pre-verified field trade-off sweep tables (13 primary curves, 52 pooled non-independent evaluations)
FIELD_GRID_SWEEP = pd.DataFrame([
    (0.10, 18, 90.0, 18, 56.25, 27.00, 2094.2),
    (0.15, 18, 90.0, 16, 50.00, 27.00, 1727.2),
    (0.20, 17, 85.0, 15, 46.88, 23.50, 1671.8),
    (0.30, 17, 85.0, 14, 43.75, 23.50, 1584.3),
    (0.40, 17, 85.0, 11, 34.38,  9.00, 1111.9),
    (0.55, 15, 75.0,  9, 28.12,  9.00,  810.4),
    (0.60, 15, 75.0,  7, 21.88,  9.00,  543.9),
    (0.65, 15, 75.0,  5, 15.62,  9.00,  435.5),
    (0.70, 15, 75.0,  4, 12.50,  9.00,  199.5),
    (0.75, 15, 75.0,  4, 12.50,  9.00,  198.5),
    (0.80, 14, 70.0,  2,  6.25,  6.75,   86.2),
    (0.85, 14, 70.0,  2,  6.25,  6.75,   86.2),
    (0.90, 11, 55.0,  2,  6.25,  4.00,   86.2),
    (0.95,  9, 45.0,  2,  6.25,  2.00,   66.2),
], columns=["p", "TP", "Det_pct", "FP", "FAR_pct", "Med_Lead_hr", "Lost_hr"])

FIELD_TARP_SWEEP = pd.DataFrame([
    (50, 20, 100.0, 20, 62.50, 26.00, 1142.3),
    (55, 20, 100.0, 18, 56.25, 24.50,  943.0),
    (60, 20, 100.0, 14, 43.75, 22.25,  641.1),
    (65, 19,  95.0, 11, 34.38, 21.00,  533.1),
    (70, 18,  90.0, 10, 31.25, 18.50,  449.9),
    (75, 18,  90.0,  8, 25.00, 17.25,  305.4),
    (80, 18,  90.0,  5, 15.62,  7.75,  252.0),
    (85, 18,  90.0,  4, 12.50,  5.50,  228.5),
    (90, 17,  85.0,  3,  9.38,  4.50,  122.8),
    (95, 16,  80.0,  3,  9.38,  1.25,   76.5),
], columns=["TARP_pct", "TP", "Det_pct", "FP", "FAR_pct", "Med_Lead_hr", "Lost_hr"])

# ------------------------------------------------------------------------------
# HEADER & PLAIN-ENGLISH ONBOARDING ("WHAT IS THIS UI & HOW TO EXPLORE IT")
# ------------------------------------------------------------------------------
st.title("🛡️ PasteCore v3.1 — Barricade Pressure & TARP Decision Explorer")
st.caption(
    "Companion interactive dashboard for: *Evaluating sequential Bayesian forecasting of barricade pressure "
    "against trigger action response plans in cemented paste backfill* — Keshri & Behera (2026), IIT (ISM) Dhanbad"
)

with st.expander("📘 Start Here: What is this tool & how do I explore it? (Plain-English Guide)", expanded=True):
    st.markdown(
        """
**What this dashboard is:**  
When underground mines fill excavated stopes with wet **cemented paste backfill (CPB)**, a concrete/shotcrete **barricade wall** holds the slurry back until it hardens. If pressure exceeds the wall's capacity $C$, the barricade fails. Today, mines usually stop pouring when a sensor hits a fixed threshold (**75% TARP**).  

This app lets you interactively explore our **two-round pre-registered research study** (OSF Round 1 [`YHVS5`](https://doi.org/10.17605/OSF.IO/YHVS5) & Round 2 [`42E3Y`](https://doi.org/10.17605/OSF.IO/42E3Y)) testing whether updating a simple 2-parameter stiffening curve on an exact $100 \\times 100$ Bayesian grid every 30 minutes can beat fixed-threshold TARP alarms across **9 real underground mines**.

**Core takeaway up front (no spin):**  
Across 13 primary-source field curves from 9 mines, **fixed-threshold TARP caught more overloads than the 2-parameter Bayesian grid at every single false-stop level**. The grid's low false stops at its locked trigger ($p^* = 0.95$) came from a strict cutoff rather than better forecasting skill—and real multi-lift, stepped pours broke the smooth curve assumption, collapsing Bayesian uncertainty bands.

**4 Steps to Explore This UI:**
1. **Tab 1 — Live Pour Replay:** Pick any real mine pour (try **`MINEX_STOPE_C`** at `100 kPa` to see the one case where the grid warns earlier, then **`LUOHE_IRON`** or **`CAYELI_685N20`** at `40–80 kPa` to see why it misses), and drag the **Live Pour Clock** slider to watch the Bayesian grid update every 30 minutes alongside 75% TARP.
2. **Tab 2 — Field Trade-Off Explorer:** Compare **Fixed TARP (50%–95%)** vs. **Bayesian Grid ($p = 0.10$–$0.95$)** side-by-side at matched false-stop counts, inspect the collapsed 80% credible intervals (`5/13` covered), and review all 6 pre-registered gate outcomes.
3. **Tab 3 — Cayeli 2012 Collapse Replay:** Step through the real 2012 Cayeli planar barricade failure (rest pause `DO-NOT-RESUME` vs. active Stage 2 `STOP POUR`).
4. **Tab 4 — Data, QA & Layman Glossary:** Browse all 14 verified curves, sub-pixel digitization QA (`14/14` passed, mean RMSE `0.98 kPa`), and plain-English definitions of every technical term.
        """
    )

meta_df = load_metadata()

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Live Pour Replay (Grid vs. TARP)",
    "2. Field Trade-Off & Calibration Audit",
    "3. Cayeli 2012 Forensic Collapse",
    "4. Dataset, QA & Layman Glossary",
])

# ==============================================================================
# TAB 1: LIVE POUR REPLAY (EXACT 100x100 BAYESIAN GRID VS FIXED TARP)
# ==============================================================================
with tab1:
    st.subheader("Live Pour Replay: Watch the 100×100 Bayesian Grid Update Every 30 Minutes")
    st.info(
        "**How to use this tab:** Select a real mine curve (or upload your own CSV) on the left, pick a barricade "
        "capacity $C$, and slide the **Live Pour Clock** forward to see when the Bayesian Grid and Fixed TARP each "
        "call **STOP POUR**."
    )

    col_ctrl, col_viz = st.columns([1.0, 2.2])

    with col_ctrl:
        st.markdown("#### Step 1: Choose Field Pour or Upload CSV")
        lomo_list = meta_df[meta_df["split_role"] == "LOMO"]["curve_id"].tolist() if len(meta_df) > 0 else []
        source_mode = st.radio("Data Source", ["Pre-loaded 9-Mine Field Curve", "Upload Custom Sensor CSV"], horizontal=False)

        t_arr = y_arr = None
        held_mine = "CUSTOM"
        ts1, te1, ts2, te2 = 0.0, 24.0, 0.0, 0.0
        selected_label = "Custom Pour"

        if source_mode == "Pre-loaded 9-Mine Field Curve" and len(lomo_list) > 0:
            default_idx = lomo_list.index("MINEX_STOPE_C") if "MINEX_STOPE_C" in lomo_list else 0
            cid = st.selectbox("Select Field Curve (13 LOMO Curves)", lomo_list, index=default_idx)
            mrow = meta_df[meta_df["curve_id"] == cid].iloc[0]
            held_mine = str(mrow["mine_group"])
            ts1, te1, ts2, te2 = float(mrow["ts1"]), float(mrow["te1"]), float(mrow["ts2"]), float(mrow["te2"])
            loaded = load_curve_csv(cid, float(mrow["t_offset_hr"]))
            if loaded is not None:
                t_arr, y_arr = loaded
            selected_label = f"{cid} ({held_mine} held out from prior)"
            st.caption(f"Source: {mrow['source']}")
        else:
            up = st.file_uploader("Upload CSV (columns: `time_hr`, `horiz_wall_pressure_kpa`)", type=["csv"])
            if up is not None:
                udf = pd.read_csv(up).sort_values("time_hr")
                t_arr = udf["time_hr"].values - udf["time_hr"].min()
                y_arr = udf["horiz_wall_pressure_kpa"].values
                ts1, te1 = 0.0, float(t_arr.max())
                st.success(f"Loaded {len(udf)} readings (0 to {te1:.1f} h).")
            else:
                st.warning("Upload a CSV with `time_hr` and `horiz_wall_pressure_kpa` columns, or switch back to a pre-loaded mine curve.")

        st.markdown("#### Step 2: Set Wall Capacity & Alarm Rules")
        cap_kpa = st.select_slider("Barricade Wall Capacity C (kPa)", options=[40, 60, 80, 100, 120, 150], value=100)
        p_trig = st.slider("Bayesian Grid Trigger p* (Locked Protocol = 0.95)", 0.10, 0.95, 0.95, 0.05)
        tarp_pct = st.slider("Fixed TARP Stop Level (% of C, Standard = 75%)", 50, 95, 75, 5)

        st.caption("Both rules share identical 2.0 h burn-in and 2-reading (1.0 h) debounce per active stage.")

    with col_viz:
        if t_arr is not None and y_arr is not None:
            tr, snaps, st_meta = run_pour_simulation(
                tuple(t_arr.tolist()), tuple(y_arr.tolist()), ts1, te1, ts2, te2, held_mine, float(cap_kpa)
            )
            if len(tr) == 0:
                st.error("No active-stage readings found in this time window.")
            else:
                # Compute alarms & true exceedance
                ex_idx = np.where(tr["y"].values > cap_kpa)[0]
                is_exceed = len(ex_idx) > 0
                t_exceed = float(tr["t"].values[ex_idx[0]]) if is_exceed else np.nan
                t_grid = first_debounced_alarm(tr, tr["p_ex"].values > p_trig)
                t_tarp = first_debounced_alarm(tr, tr["y"].values >= (tarp_pct / 100.0) * cap_kpa)

                st.markdown("#### Step 3: Scrub the Live Pour Clock")
                t_vals = tr["t"].values
                t_now = st.slider(
                    "Live Pour Clock — Reveal telemetry up to time t (h):",
                    min_value=float(t_vals[0]),
                    max_value=float(t_vals[-1]),
                    value=float(t_vals[-1]),
                    step=0.5,
                )
                tr_vis = tr[tr["t"] <= t_now + 1e-6]
                cur_row = tr_vis.iloc[-1]
                cur_t = float(cur_row["t"])

                # Status metrics
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Current TEPC Pressure", f"{cur_row['y']:.1f} kPa", f"Limit C = {cap_kpa} kPa")
                m2.metric("Grid Median Peak (P50)", f"{cur_row['p50']:.1f} kPa", f"80% CI: [{cur_row['p10']:.0f}, {cur_row['p90']:.0f}]")

                grid_status = f"STOP @ {t_grid:.1f} h" if (pd.notna(t_grid) and t_grid <= cur_t) else "CONTINUE"
                tarp_status = f"STOP @ {t_tarp:.1f} h" if (pd.notna(t_tarp) and t_tarp <= cur_t) else "CONTINUE"
                m3.metric(f"Bayesian Grid (p={p_trig:.2f})", grid_status, f"Live Pr(>C) = {cur_row['p_ex']*100:.1f}%")
                m4.metric(f"Fixed TARP ({tarp_pct}% C)", tarp_status, f"Cutoff = {tarp_pct/100*cap_kpa:.1f} kPa")

                # Verdict strip
                if is_exceed:
                    g_lead = f"Caught ({t_exceed - t_grid:.1f} h lead)" if (pd.notna(t_grid) and t_grid <= t_exceed) else (
                        f"Missed (late by {t_grid - t_exceed:.1f} h)" if pd.notna(t_grid) else "Missed (no alarm)"
                    )
                    t_lead = f"Caught ({t_exceed - t_tarp:.1f} h lead)" if (pd.notna(t_tarp) and t_tarp <= t_exceed) else "Missed"
                    st.markdown(
                        f"**True Outcome (Overload at {t_exceed:.1f} h, active peak {tr['y'].max():.1f} kPa):** "
                        f"Bayesian Grid → **{g_lead}**  |  Fixed {tarp_pct}% TARP → **{t_lead}**"
                    )
                else:
                    g_fp = f"False Stop @ {t_grid:.1f} h" if pd.notna(t_grid) else "Correct (No False Stop)"
                    t_fp = f"False Stop @ {t_tarp:.1f} h" if pd.notna(t_tarp) else "Correct (No False Stop)"
                    st.markdown(
                        f"**True Outcome (Safe Pour, active peak {tr['y'].max():.1f} kPa ≤ {cap_kpa} kPa):** "
                        f"Bayesian Grid → **{g_fp}**  |  Fixed {tarp_pct}% TARP → **{t_fp}**"
                    )

                # Two-panel figure: Live Timeline + Exact 2D Posterior Heatmap at t_now
                fig = plt.figure(figsize=(11.5, 4.9))
                gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.65, 1.0], hspace=0.25, wspace=0.24)
                ax1 = fig.add_subplot(gs[0, 0])
                ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
                ax3 = fig.add_subplot(gs[:, 1])

                # Plot future faded, observed solid
                ax1.plot(tr["t"], tr["y"], color="#cccccc", lw=1.2, ls=":", label="Unseen future readings")
                ax1.plot(tr_vis["t"], tr_vis["y"], "ko-", ms=2.6, lw=1.5, label="Observed TEPC up to t")
                ax1.plot(tr_vis["t"], tr_vis["p50"], "-", color="#1f77b4", lw=1.9, label="Grid Median Peak (P50)")
                ax1.fill_between(tr_vis["t"], tr_vis["p10"], tr_vis["p90"], color="#1f77b4", alpha=0.18, label="80% Credible Band")
                ax1.axhline(cap_kpa, color="#d62728", ls="--", lw=1.3, label=f"Capacity C = {cap_kpa} kPa")
                ax1.axhline((tarp_pct / 100.0) * cap_kpa, color="#ff7f0e", ls=":", lw=1.3, label=f"{tarp_pct}% TARP")
                if pd.notna(t_grid) and t_grid <= cur_t:
                    ax1.axvline(t_grid, color="#1f77b4", ls="-.", lw=1.7, label=f"Grid Stop ({t_grid:.1f} h)")
                if pd.notna(t_tarp) and t_tarp <= cur_t:
                    ax1.axvline(t_tarp, color="#ff7f0e", ls="-.", lw=1.5, label=f"TARP Stop ({t_tarp:.1f} h)")
                if is_exceed and t_exceed <= cur_t:
                    ax1.axvline(t_exceed, color="#d62728", ls="-", lw=1.2, alpha=0.8)
                ax1.set_ylabel("Pressure (kPa)")
                ax1.set_ylim(0, max(cap_kpa * 1.45, float(tr["y"].max()) * 1.25))
                ax1.set_title(f"{selected_label}", fontsize=9.8, fontweight="bold")
                ax1.legend(fontsize=7.0, loc="upper left", ncol=2, framealpha=0.92)
                ax1.grid(alpha=0.28)

                ax2.plot(tr_vis["t"], tr_vis["p_ex"] * 100.0, "-s", ms=2.4, color="#1f77b4", lw=1.6)
                ax2.axhline(p_trig * 100.0, color="#444444", ls="--", lw=1.1, label=f"Trigger p* = {p_trig*100:.0f}%")
                ax2.set_xlabel("Elapsed Pour Time (h)")
                ax2.set_ylabel("Pr(Peak > C) %")
                ax2.set_ylim(-5, 108)
                ax2.legend(fontsize=7.5, loc="lower right")
                ax2.grid(alpha=0.28)

                # Right panel: Exact 2D posterior density on (S, tau) at current clock time
                snap_key = min(snaps.keys(), key=lambda x: abs(x - cur_t))
                w_now, st_now = snaps[snap_key]
                t0_s, tend_s, P0_s, dur_s = st_meta[st_now]
                ax3.contourf(
                    np.log10(TAU_GRID), np.log10(S_GRID), w_now / max(w_now.max(), 1e-12),
                    levels=[0.1, 0.3, 0.6, 0.85, 1.0],
                    colors=["#d4e6f1", "#7fb3d5", "#2980b9", "#1b4f72"], alpha=0.80,
                )
                S_crit = (cap_kpa - P0_s) / (TAU_GRID * (1.0 - np.exp(-dur_s / TAU_GRID)))
                m_sc = (S_crit >= 0.1) & (S_crit <= 40.0)
                if np.any(m_sc):
                    ax3.plot(np.log10(TAU_GRID[m_sc]), np.log10(S_crit[m_sc]), "k--", lw=1.6, label=f"Overload line (Peak = {cap_kpa} kPa)")
                ax3.set_xticks(np.log10([2, 5, 10, 20, 50, 100]))
                ax3.set_xticklabels(["2", "5", "10", "20", "50", "100"])
                ax3.set_yticks(np.log10([0.5, 1, 2, 5, 10, 20, 40]))
                ax3.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "40"])
                ax3.set_xlabel("Stiffening Time τ (h) [log scale]")
                ax3.set_ylabel("Initial Slope S (kPa/h) [log scale]")
                ax3.set_title(f"Exact 2D Posterior at t = {cur_t:.1f} h (Stage {st_now})", fontsize=9.6, fontweight="bold")
                ax3.legend(fontsize=7.5, loc="lower left", framealpha=0.92)
                ax3.grid(alpha=0.28)
                st.pyplot(fig)
                plt.close(fig)

# ==============================================================================
# TAB 2: FIELD TRADE-OFF EXPLORER & CALIBRATION AUDIT
# ==============================================================================
with tab2:
    st.subheader("Why Fixed TARP Beat the Bayesian Grid: Matched False-Stop Trade-Off Curve")
    st.markdown(
        "Comparing the Bayesian grid at its strict locked threshold (**$p^* = 0.95$**, 2 false stops) directly "
        "against standard **75% TARP** (8 false stops) is apples-to-oranges. Putting **both** methods on the same "
        "field trade-off curve shows that **Fixed TARP catches more overloads at every single false-stop level**."
    )

    c1, c2 = st.columns([1.0, 1.0])
    with c1:
        sel_p = st.select_slider("Inspect Bayesian Grid Operating Point (p)", options=FIELD_GRID_SWEEP["p"].tolist(), value=0.95)
        gr = FIELD_GRID_SWEEP[FIELD_GRID_SWEEP["p"] == sel_p].iloc[0]
        st.metric("Bayesian Grid Caught", f"{int(gr['TP'])}/20 ({gr['Det_pct']:.0f}%)", f"False Stops: {int(gr['FP'])}/32 ({gr['FAR_pct']:.1f}%)")
        st.caption(f"Median Lead: **{gr['Med_Lead_hr']:.2f} h** | Lost Pour Time: **{gr['Lost_hr']:.1f} h**")
    with c2:
        sel_tarp = st.select_slider("Inspect Fixed TARP Operating Point (% of C)", options=FIELD_TARP_SWEEP["TARP_pct"].tolist(), value=75)
        tr_row = FIELD_TARP_SWEEP[FIELD_TARP_SWEEP["TARP_pct"] == sel_tarp].iloc[0]
        st.metric(f"Fixed {int(sel_tarp)}% TARP Caught", f"{int(tr_row['TP'])}/20 ({tr_row['Det_pct']:.0f}%)", f"False Stops: {int(tr_row['FP'])}/32 ({tr_row['FAR_pct']:.1f}%)")
        st.caption(f"Median Lead: **{tr_row['Med_Lead_hr']:.2f} h** | Lost Pour Time: **{tr_row['Lost_hr']:.1f} h**")

    fig4_path = os.path.join(FIG_DIR, "Fig4_v3_Field_Tradeoff_and_Coverage.png")
    if os.path.exists(fig4_path):
        st.image(fig4_path, caption="Figure 4 (Manuscript v3.1): 9-Mine LOMO Field Trade-Off Curves & Stage-1 80% Credible Interval Collapse (5/13 = 38.5% covered).", use_container_width=True)
    else:
        fig_tr, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.5, 4.2))
        ax_a.plot(FIELD_TARP_SWEEP["FP"], FIELD_TARP_SWEEP["Det_pct"], "-s", color="#ff7f0e", lw=2.0, label="Fixed TARP (50–95%)")
        ax_a.plot(FIELD_GRID_SWEEP["FP"], FIELD_GRID_SWEEP["Det_pct"], "-o", color="#1f77b4", lw=2.0, label="Bayesian Grid (p = 0.10–0.95)")
        ax_a.scatter([gr["FP"]], [gr["Det_pct"]], s=120, color="#1f77b4", edgecolor="black", zorder=6)
        ax_a.scatter([tr_row["FP"]], [tr_row["Det_pct"]], s=120, marker="s", color="#ff7f0e", edgecolor="black", zorder=6)
        ax_a.set_xlabel("False Stops (out of 32 pooled)"); ax_a.set_ylabel("Overloads Caught (% of 20)")
        ax_a.set_title("Detection vs. False Stops"); ax_a.legend(); ax_a.grid(alpha=0.3)

        ax_b.plot(FIELD_TARP_SWEEP["FP"], FIELD_TARP_SWEEP["Med_Lead_hr"], "-s", color="#ff7f0e", lw=2.0, label="Fixed TARP (50–95%)")
        ax_b.plot(FIELD_GRID_SWEEP["FP"], FIELD_GRID_SWEEP["Med_Lead_hr"], "-o", color="#1f77b4", lw=2.0, label="Bayesian Grid (p = 0.10–0.95)")
        ax_b.scatter([gr["FP"]], [gr["Med_Lead_hr"]], s=120, color="#1f77b4", edgecolor="black", zorder=6)
        ax_b.scatter([tr_row["FP"]], [tr_row["Med_Lead_hr"]], s=120, marker="s", color="#ff7f0e", edgecolor="black", zorder=6)
        ax_b.set_xlabel("False Stops (out of 32 pooled)"); ax_b.set_ylabel("Median Lead Time (h)")
        ax_b.set_title("Lead Time vs. False Stops"); ax_b.legend(); ax_b.grid(alpha=0.3)
        st.pyplot(fig_tr)
        plt.close(fig_tr)

    st.markdown("#### Pre-Registered Protocol v3.0 Gate Outcomes (Reported Verbatim)")
    gates_df = pd.DataFrame([
        ("Gate 1 (Digitization QA)", "RMSE ≤ 2.5% Y-axis & peak diff ≤ 2.0% across 14 curves", "14/14 passed (mean RMSE 0.98 kPa = 1.20% Y-axis)", "PASS"),
        ("Gate 2a (Synthetic Lead)", "Beat 75% TARP on synthetic lead time at locked p*", "9.00 h vs. 11.50 h for 75% TARP at p* = 0.95", "FAIL"),
        ("Gate 2b (Synthetic Calib.)", "Bias ±10% & 80% CI coverage 70–90% at 35%/50% St. 1", "35% St. 1: −33.4% bias, 22.0% coverage; 50% St. 1: 15.2% coverage", "FAIL"),
        ("Gate 3a (Field LOMO)", "Beat TARP / no-update baseline at matched false stops", "45.0% (9/20) vs. 90.0% (18/20) TARP; TARP dominates entire sweep", "FAIL"),
        ("Gate 3b (Field Calib.)", "Empirical 80% CI coverage inside 70–90% at 35% St. 1", "5/13 covered (38.5%); all 8 misses were under-predictions", "FAIL"),
        ("Gate 4 (Forensic & Open)", "Separate Cayeli 2012 DNR vs. STOP POUR; open DOIs", "Published on OSF (YHVS5 & 42E3Y) + GitHub tag 8ed1e90", "PASS"),
    ], columns=["Pre-Registered Check", "Criterion", "Observed Outcome", "Result"])
    st.dataframe(gates_df, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 3: CAYELI 2012 FORENSIC COLLAPSE REPLAY
# ==============================================================================
with tab3:
    st.subheader("Separate Forensic Case Study: Cayeli 2012 Planar Barricade Collapse")
    st.markdown(
        "Reconstructed from Thompson et al. (2023) using the **Cayeli-excluded** 8-mine fold prior. "
        "Readings during the **19–25 h rest pause** (paste plant off) are scored separately as a **DO-NOT-RESUME** "
        "advisory, while **active Stage 2 (25.0–33.8 h)** is scored for **STOP POUR** at the site's 75 kPa SOP limit "
        "and the 100 kPa collapse-imminent threshold (actual wall collapse near 105 kPa at ~33.9 h)."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rest DO-NOT-RESUME (>75 / >100)", "No Alarm", "Max Pr = 62.2% / 27.9% (<95%)")
    k2.metric("Active St.2 Grid @ 75 kPa", "0.0 h Lead", "Alarm 28.0 h (vs TARP 27.5 h)")
    k3.metric("Active St.2 Grid @ 100 kPa", "Missed (−0.1 h)", "Alarm 33.6 h (crossed 33.5 h)")
    k4.metric("Active St.2 75% TARP @ 100 kPa", "5.0 h Lead", "Alarm 28.5 h (5.4 h before collapse)")

    fig5_path = os.path.join(FIG_DIR, "Fig5_v3_Cayeli2012_Forensic.png")
    if os.path.exists(fig5_path):
        st.image(fig5_path, caption="Figure 5 (Manuscript v3.1): Forensic timeline of the Cayeli 2012 barricade collapse.", use_container_width=True)
    else:
        st.info("Figure 5 image not found in ./figures/. Run 03_Push_Complete_Repo_v3_1.ipynb to sync figures.")

    forensic_tbl = pd.DataFrame([
        ("75 kPa (SOP)", "Rest-Period DO-NOT-RESUME (19–25 h)", "28.0 h", "None (max 62.2%)", "No", "—"),
        ("75 kPa (SOP)", "Active Stage-2 Bayesian Grid (p* = 0.95)", "28.0 h", "28.0 h", "Yes", "0.0 h"),
        ("75 kPa (SOP)", "Active Stage-2 TARP Fixed (75% C)", "28.0 h", "27.5 h", "Yes", "0.5 h"),
        ("75 kPa (SOP)", "Active Stage-2 Rate-of-Rise Linear", "28.0 h", "27.5 h", "Yes", "0.5 h"),
        ("100 kPa", "Rest-Period DO-NOT-RESUME (19–25 h)", "33.5 h", "None (max 27.9%)", "No", "—"),
        ("100 kPa", "Active Stage-2 Bayesian Grid (p* = 0.95)", "33.5 h", "33.6 h", "No", "−0.1 h (late)"),
        ("100 kPa", "Active Stage-2 TARP Fixed (75% C)", "33.5 h", "28.5 h", "Yes", "5.0 h"),
        ("100 kPa", "Active Stage-2 Rate-of-Rise Linear", "33.5 h", "27.5 h", "Yes", "6.0 h"),
    ], columns=["Threshold", "Method / Advisory", "Exceed Time", "Alarm Time", "Caught?", "Warning Lead"])
    st.dataframe(forensic_tbl, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 4: DATASET, DIGITIZATION QA & LAYMAN GLOSSARY
# ==============================================================================
with tab4:
    st.subheader("14 Primary-Source Curves, Digitization QA & Plain-English Glossary")

    qa_path = os.path.join(RES_DIR, "v3_Manual_WPD_QA_Summary.csv")
    if os.path.exists(qa_path):
        st.markdown("#### Dual-Method Sub-Pixel Digitization QA (14/14 Passed)")
        st.dataframe(pd.read_csv(qa_path), use_container_width=True, hide_index=True)
    elif len(meta_df) > 0:
        st.dataframe(meta_df, use_container_width=True, hide_index=True)

    st.markdown("#### Plain-English Glossary (For Readers New to Backfill Monitoring or Bayesian Stats)")
    glossary = pd.DataFrame([
        ("CPB (Cemented Paste Backfill)", "Thickened mine tailings mixed with cement and water, pumped underground to fill mined-out stopes."),
        ("Barricade & TEPC", "A concrete/shotcrete retaining wall built in the access drift to hold wet paste; a Total Earth Pressure Cell (TEPC) measures horizontal paste pressure against that wall in kPa."),
        ("TARP (Trigger Action Response Plan)", "A fixed safety rule: e.g., stop pouring paste as soon as the pressure sensor reaches 75% of wall capacity C."),
        ("2-Parameter Stiffening Curve", "P(t) = P0 + S*tau*(1 - exp(-(t - t0)/tau)). Starts rising linearly at slope S (kPa/h) while paste is fluid, then bends over timescale tau (h) as cement hardens."),
        ("Exact 100×100 Bayesian Grid", "Instead of guessing one (S, tau) pair, we score 10,000 candidate curves on a 100×100 grid every 30 minutes. Curves matching live data gain weight; mismatched curves lose weight."),
        ("Student-t Likelihood (nu = 4)", "A spike-resistant scoring formula so a single 30-minute water-flush spike doesn't permanently hijack the forecast."),
        ("LOMO (Leave-One-Mine-Out)", "Testing on one mine using priors learned strictly from the other 8 mines, preventing any mine from peeking at its own data."),
        ("Posterior Collapse", "Treating 100–350 correlated 30-minute readings on a slow pour as independent shrinks uncertainty too fast (variance shrinks as 1/N), making forecasts overconfident."),
        ("Pre-Registration (OSF)", "Locking code, thresholds, and evaluation rules publicly before running field tests so negative results are reported honestly without hindsight tweaking."),
    ], columns=["Term", "Plain-English Meaning"])
    st.dataframe(glossary, use_container_width=True, hide_index=True)

    st.markdown(
        "**Open-Science Links:**  \n"
        "- Round 1 Pre-Registration (Linear Ramp): [10.17605/OSF.IO/YHVS5](https://doi.org/10.17605/OSF.IO/YHVS5)  \n"
        "- Round 2 Pre-Registration (Protocol v3.0): [10.17605/OSF.IO/42E3Y](https://doi.org/10.17605/OSF.IO/42E3Y)  \n"
        "- Frozen GitHub Tag: [`v3.0-protocol-freeze` (`8ed1e90`)](https://github.com/kishankkeshri/PasteCore/tree/v3.0-protocol-freeze)"
    )
