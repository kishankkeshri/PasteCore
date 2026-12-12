# PasteCore — Evaluating Sequential Bayesian Forecasting of Barricade Pressure Against TARPs in Cemented Paste Backfill

[![OSF Protocol v3.0](https://img.shields.io/badge/OSF_Round_2_(v3.0)-10.17605/OSF.IO/42E3Y-blue)](https://doi.org/10.17605/OSF.IO/42E3Y)
[![OSF Protocol v2.0](https://img.shields.io/badge/OSF_Round_1_(v2.0)-10.17605/OSF.IO/YHVS5-lightgrey)](https://doi.org/10.17605/OSF.IO/YHVS5)
[![Frozen Code Tag](https://img.shields.io/badge/Pre--LOMO_Freeze-v3.0--protocol--freeze-green)](https://github.com/kishankkeshri/PasteCore/tree/v3.0-protocol-freeze)

Official code, verified 14-curve primary-source dataset, unedited results, publication figures, and interactive Streamlit explorer for:

> **Keshri, K. K., & Behera, S. K. (2026).** *Evaluating sequential Bayesian forecasting of barricade pressure against trigger action response plans in cemented paste backfill.* Department of Mining Engineering, IIT (ISM) Dhanbad (submitted to *Georisk*).

---

## Plain-English Summary of Findings

Underground mines usually stop cemented paste backfill (CPB) pours when a barricade total earth pressure cell (TEPC) reaches a fixed **Trigger Action Response Plan (TARP)** threshold (commonly **75% of wall capacity $C$**). Across two pre-registered rounds, we tested whether fitting a simple curve sequentially to live 30-minute TEPC readings can warn earlier than fixed TARP without causing more false stops:

1. **Round 1 ([OSF `YHVS5`](https://doi.org/10.17605/OSF.IO/YHVS5)):** A linear-ramp particle filter ignored paste stiffening, over-predicted all 8 unseen mine curves (median `+48.7 kPa`), and caused `59.1%` false stops vs. `22.7%` for 75% TARP.
2. **Round 2 ([OSF `42E3Y`](https://doi.org/10.17605/OSF.IO/42E3Y), Protocol v3.0):** Replaced the linear ramp with a 2-parameter stiffening curve, $P(t) = P_0 + S\tau(1 - e^{-(t-t_0)/\tau})$, updated every `0.5 h` on an exact `100 × 100` Bayesian grid (Student-$t$ likelihood, $\nu = 4, \sigma = 3.5\text{ kPa}$, 2-reading debounce). Calibrating on 500 independent height-based Li–Aubertin synthetic pours locked **`p* = 0.95`** at `5.0%` synthetic false stops.
3. **Field Result Across 9 Mines (13 Primary Curves, Non-Blind LOMO):**
   * At locked `p* = 0.95`, the Bayesian grid caught **`9/20` (`45.0%`, `2.00 h` lead, `2/32` false stops)** vs. **`18/20` (`90.0%`, `17.25 h` lead, `8/32` false stops)** for 75% TARP.
   * **Decisive Trade-Off Sweep (`TARP 50–95%` vs. `Grid p = 0.10–0.95`):** Fixed TARP caught more overloads than the Bayesian grid at **every matched false-stop count** (e.g., `95% TARP` achieved `3/32` false stops and `76.5 h` lost while catching `16/20 = 80.0%`).
   * **Separate Forensic Case (Cayeli 2012 Collapse):** No rest-period `DO-NOT-RESUME` warning fired at `p* = 0.95`; active Stage 2 gave `0.0 h` lead at `75 kPa` (vs. `0.5 h` TARP) and missed `100 kPa` by `0.1 h` (vs. `5.0 h` TARP).
   * **Root Cause:** Systematic model mismatch on stepped, multi-lift, and delayed-stiffening pours compounded by treating correlated `0.5 h` residuals as independent—collapsing 80% credible intervals to `22.0%` synthetic coverage and `38.5%` (`5/13`) field coverage.
   * **Bottom Line for Mines:** On currently available public field data, simple **75%–80% TARP rules remain more reliable** than standalone 2-parameter Bayesian curve-fitting.

---

## Interactive Streamlit UI (`app.py`)

Explore the live `100 × 100` Bayesian grid updating step-by-step on all 13 mine curves, compare the matched false-stop trade-off curves interactively, replay the Cayeli 2012 collapse, or upload your own sensor CSV (`time_hr`, `horiz_wall_pressure_kpa`):

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Repository Structure

```text
PasteCore/
├── app.py                                      # Interactive Streamlit UI (v3.1) with guided 4-step walkthrough
├── README.md                                   # Project overview & reproducibility guide
├── requirements.txt                            # Lightweight Python dependencies (no PyTorch/ML required)
├── CITATION.cff                                # Citation metadata (includes both OSF DOIs)
├── LICENSE                                     # MIT License
├── notebooks/
│   ├── 00_StopThePour_Protocol_v3_0.ipynb      # Frozen end-to-end analysis (QA, 500 synthetic, 9-mine LOMO, Cayeli 2012)
│   ├── 01_AutoDigitize_SubPixel_v3.ipynb       # Automated 350-DPI dual-pass sub-pixel curve extractor
│   └── 02_Fix_QA_Curves_v3.ipynb               # Targeted 6-curve repair using Gemini 4 / 3.8 Flash + fine rulers
├── data/
│   ├── v3_field_metadata.csv                   # Active pour stage windows (ts1, te1, ts2, te2) for all 14 curves
│   └── curves_0p5h/                            # All 14 curves (Pass A, Pass B, and 0.5 h consensus CSVs)
├── results/                                    # All 10 verified Protocol v3.0 CSV output tables
└── figures/                                    # Final 5 publication-grade 300-DPI figures (Fig1–Fig5)
```

*(Note: The original pre-LOMO freeze tag [`v3.0-protocol-freeze`](https://github.com/kishankkeshri/PasteCore/tree/v3.0-protocol-freeze) at commit `8ed1e90` is permanently preserved unaltered; tag `v3.1-manuscript-release` captures the complete final dataset, results, figures, and updated UI.)*
