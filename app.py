import io
import zipfile
import os
import math
import tempfile
import subprocess
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IS_WIN = os.name == "nt"
WORK_DIR = BASE_DIR if IS_WIN else tempfile.gettempdir()
EXE_NAME = "solver.exe" if IS_WIN else "solver"
SOLVER_EXE = os.path.join(BASE_DIR if IS_WIN else WORK_DIR, EXE_NAME)
SOLVER_C = os.path.join(BASE_DIR, "solver.c")

st.set_page_config(
    page_title="Black-Scholes PDE Option Pricing Studio",
    page_icon="📈",
    layout="wide"
)

# Auto-compile solver.c on Linux (Streamlit Cloud) or if binary is missing
if not os.path.exists(SOLVER_EXE) and os.path.exists(SOLVER_C):
    build = subprocess.run(["gcc", SOLVER_C, "-O2", "-o", SOLVER_EXE, "-lm"], capture_output=True, text=True)
    if build.returncode != 0:
        st.error(f"Failed to compile solver.c:\n{build.stderr}")
        st.stop()

# Clean Investopedia / Zerodha Fintech CSS
st.markdown("""
<style>
    .stApp { background-color: #F8FAFC; color: #0F172A; }
    [data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #E2E8F0; }
    #MainMenu, footer { visibility: hidden; }
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 20px rgba(37, 99, 235, 0.10);
        border-color: #BFDBFE;
    }
    .metric-label { font-size: 11.5px; color: #64748B; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 4px; }
    .metric-val-green { font-size: 24px; color: #059669; font-weight: 700; }
    .metric-val-blue  { font-size: 24px; color: #2563EB; font-weight: 700; }
    .metric-val-red   { font-size: 24px; color: #E11D48; font-weight: 700; }
    .metric-val-slate { font-size: 24px; color: #1E293B; font-weight: 700; }
    .info-banner, .accuracy-banner {
        padding: 12px 16px;
        border-radius: 8px;
        font-size: 13.5px;
        min-height: 54px;
        display: flex;
        align-items: center;
        margin: 10px 0 12px 0;
    }
    .info-banner { background: #EFF6FF; border-left: 4px solid #2563EB; color: #1E3A8A; }
    .accuracy-banner { background: #ECFDF5; border-left: 4px solid #059669; color: #065F46; }
    .greek-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 12px 16px;
        font-size: 13.5px;
        color: #334155;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Exact Analytical Black-Scholes Helpers (Prices, All Greeks, Prob, IV)
# ----------------------------------------------------------------------------
def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def norm_pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

def bs_analytic(S, K, days, vol_pct, rate_pct):
    T = max(days / 365.0, 1e-9)
    sig, r = vol_pct / 100.0, rate_pct / 100.0
    sq = sig * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sig * sig) * T) / sq
    d2 = d1 - sq
    disc = K * math.exp(-r * T)
    pdf = norm_pdf(d1)
    decay = -S * pdf * sig / (2.0 * math.sqrt(T))
    return dict(
        call=S * norm_cdf(d1) - disc * norm_cdf(d2),
        put=disc * norm_cdf(-d2) - S * norm_cdf(-d1),
        delta_c=norm_cdf(d1),
        delta_p=norm_cdf(d1) - 1.0,
        gamma=pdf / (S * sq),
        theta_c=(decay - r * disc * norm_cdf(d2)) / 365.0,
        theta_p=(decay + r * disc * norm_cdf(-d2)) / 365.0,
        vega=S * pdf * math.sqrt(T) / 100.0,
        rho_c=T * disc * norm_cdf(d2) / 100.0,
        rho_p=-T * disc * norm_cdf(-d2) / 100.0,
    )

def prob_above(S, target, days, vol_pct, rate_pct):
    T = max(days / 365.0, 1e-9)
    sig, r = vol_pct / 100.0, rate_pct / 100.0
    d2 = (math.log(S / target) + (r - 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    return norm_cdf(d2)

def implied_vol(price, S, K, days, rate_pct, kind="call"):
    T, r = max(days / 365.0, 1e-9), rate_pct / 100.0
    disc = K * math.exp(-r * T)
    lower = max(S - disc, 0.0) if kind == "call" else max(disc - S, 0.0)
    upper = S if kind == "call" else disc
    if not (lower < price < upper):
        return None
    lo, hi = 0.01, 500.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if bs_analytic(S, K, days, mid, rate_pct)[kind] > price:
            hi = mid
        else:
            lo = mid
    mid = 0.5 * (lo + hi)
    return None if (mid < 0.011 or mid > 499.0) else mid

def grade_accuracy(abs_err, exact_val):
    rel = abs_err / max(abs(exact_val), 1e-12)
    if abs_err < 0.05 or rel < 0.005:
        return "Excellent"
    if rel < 0.02:
        return "Good"
    if rel < 0.05:
        return "Rough"
    return "Poor"

def grid_health(S0, K, days, vol_pct, rate_pct, summary, exact_call, exact_put):
    T, sig, r = days / 365.0, vol_pct / 100.0, rate_pct / 100.0
    M, N, dS = int(summary["M"]), int(summary["N"]), float(summary["dS"])
    ref = 0.5 * (S0 + K)
    cells = sig * math.sqrt(T) * ref / dS
    cfl = (T / N) * (sig ** 2 * (M - 1) ** 2 + r)
    sig_sqrt_t = sig * math.sqrt(T)
    monotone = (sig ** 2 * (K / dS)) >= r

    notes = []
    if cells < 2.0:
        notes.append(("warn", f"Coarse grid warning: Only {cells:.1f} grid cells span one standard-deviation move, so the kink at the strike is slightly smeared (expect a few % error)."))
    elif cells < 3.5:
        notes.append(("info", f"Moderate grid density ({cells:.1f} cells per 1σ move). Expect ~1% approximation error near the strike."))
    if sig_sqrt_t > 0.85:
        notes.append(("warn", f"Large σ√T ({sig_sqrt_t:.2f}): The upper grid boundary (S_max = {M*dS:,.0f}) starts clipping extreme high-price paths."))
    if not monotone:
        notes.append(("warn", "Low volatility vs. interest rate: The PDE becomes convection-dominated (σ²·K/dS < r), so tiny Gamma wiggles may appear."))
    if min(exact_call, exact_put) < 0.10:
        notes.append(("info", "One option is nearly worthless (< ₹ 0.10). Judge numerical accuracy in Rupees rather than percentage."))

    metrics = dict(cells=cells, cfl=cfl, sig_sqrt_t=sig_sqrt_t, monotone=monotone, s_max=M * dS)
    return metrics, notes

# 1-Click Market Presets
PRESETS = {
    "Zerodha Sample (OTM, 30d)":   (8400.0, 8600.0, 30, 18.0, 7.0),
    "At-The-Money Balanced":       (8500.0, 8500.0, 30, 18.0, 7.0),
    "High Volatility Spike (40%)": (8400.0, 8600.0, 45, 40.0, 7.0),
    "1-Day Expiry (Gamma Surge)":  (8500.0, 8500.0, 1, 18.0, 7.0),
    "Deep In-The-Money (ITM)":     (9200.0, 8600.0, 60, 18.0, 7.0),
}

if "last_preset" not in st.session_state:
    st.session_state.last_preset = "Zerodha Sample (OTM, 30d)"
    s0, k0, d0, v0, r0 = PRESETS[st.session_state.last_preset]
    st.session_state.spot = s0
    st.session_state.strike = k0
    st.session_state.days = d0
    st.session_state.vol = v0
    st.session_state.rate = r0

st.markdown("## 📈 Black-Scholes PDE Option Pricing Studio")
st.caption("Explicit Finite Difference Method (C Engine) • Real-Time Valuation, Greeks, Animations, Diagnostics & Exact Benchmark")

# Sidebar Inputs
with st.sidebar:
    st.markdown("### 🎯 Market Presets")
    chosen_preset = st.selectbox("Load Scenario", list(PRESETS.keys()))
    if chosen_preset != st.session_state.last_preset:
        st.session_state.last_preset = chosen_preset
        s0, k0, d0, v0, r0 = PRESETS[chosen_preset]
        st.session_state.spot = s0
        st.session_state.strike = k0
        st.session_state.days = d0
        st.session_state.vol = v0
        st.session_state.rate = r0

    st.divider()
    st.markdown("### ⚙️ Custom Parameters")
    spot = st.number_input("Spot Price (S)", min_value=10.0, max_value=100000.0, step=50.0, format="%.2f", key="spot")
    strike = st.number_input("Strike Price (K)", min_value=10.0, max_value=100000.0, step=50.0, format="%.2f", key="strike")
    days = st.slider("Days to Expiry", min_value=1, max_value=365, step=1, key="days")
    vol = st.number_input("Volatility σ (%)", min_value=0.10, max_value=150.0, step=0.10, format="%.2f", key="vol")
    rate = st.number_input("Risk-Free Rate r (%)", min_value=0.00, max_value=30.0, step=0.10, format="%.2f", key="rate")

    st.divider()
    st.markdown("### 🔍 Chart Display")
    zoom_pct = st.slider("X-Axis Zoom Width (±%)", min_value=10, max_value=50, value=28, step=2)
    export_png = st.button("📸 Save Report PNG Charts", use_container_width=True)

# Run C Solver
user_input = f"{spot}\n{strike}\n{days}\n{vol}\n{rate}\n"
proc = subprocess.run([SOLVER_EXE], input=user_input, text=True, capture_output=True, cwd=WORK_DIR)

if proc.returncode != 0:
    st.error("Error running solver! Make sure solver.c compiles cleanly.")
    st.stop()

summary = pd.read_csv(os.path.join(WORK_DIR, "summary.csv")).iloc[0]
df = pd.read_csv(os.path.join(WORK_DIR, "results.csv"))
evo = pd.read_csv(os.path.join(WORK_DIR, "evolution.csv"))

# Exact Analytical Black-Scholes Comparison & Probabilities
exact = bs_analytic(spot, strike, days, vol, rate)
abs_err_c = abs(summary["CallPrice"] - exact["call"])
acc_pct = max(0.0, 100.0 * (1.0 - abs_err_c / max(exact["call"], 1.0)))
grade_lbl = grade_accuracy(abs_err_c, exact["call"])
p_itm_call = 100.0 * prob_above(spot, strike, days, vol, rate)
expected_move = spot * (vol / 100.0) * math.sqrt(days / 365.0)

health_metrics, health_notes = grid_health(spot, strike, days, vol, rate, summary, exact["call"], exact["put"])

# Top KPI Cards
c1, c2, c3, c4, c5, c6 = st.columns(6)
with c1:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Call Premium</div><div class="metric-val-green">₹ {summary["CallPrice"]:.2f}</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Put Premium</div><div class="metric-val-blue">₹ {summary["PutPrice"]:.2f}</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Call Delta (Δ)</div><div class="metric-val-slate">{summary["CallDelta"]:.3f}</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Put Delta (Δ)</div><div class="metric-val-red">{summary["PutDelta"]:.3f}</div></div>', unsafe_allow_html=True)
with c5:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Gamma (Γ)</div><div class="metric-val-slate">{summary["Gamma"]:.5f}</div></div>', unsafe_allow_html=True)
with c6:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Daily Theta (Θ)</div><div class="metric-val-red">{summary["Theta"]:.3f}</div></div>', unsafe_allow_html=True)

# Breakdown + Accuracy + Probability Banners
call_intrinsic = max(spot - strike, 0.0)
call_time_val = max(summary["CallPrice"] - call_intrinsic, 0.0)
moneyness = "In-The-Money (ITM)" if spot > strike else ("At-The-Money (ATM)" if spot == strike else "Out-of-The-Money (OTM)")

b1, b2 = st.columns([1.25, 1.0])
with b1:
    st.markdown(
        f'<div class="info-banner"><div>'
        f'<b>Call ({moneyness}):</b> ₹ {summary["CallPrice"]:.2f} = Intrinsic (₹ {call_intrinsic:.2f}) + Time (₹ {call_time_val:.2f}) '
        f'&nbsp;|&nbsp; <b>1σ Expected Move:</b> ±₹ {expected_move:.0f} &nbsp;|&nbsp; <b>P(S_T > K):</b> {p_itm_call:.1f}%'
        f'</div></div>', unsafe_allow_html=True
    )
with b2:
    st.markdown(
        f'<div class="accuracy-banner"><div>'
        f'<b>C FDM vs Exact BS:</b> ₹ {summary["CallPrice"]:.2f} vs ₹ {exact["call"]:.2f} '
        f'&nbsp;|&nbsp; <b>{grade_lbl} ({acc_pct:.2f}%)</b>'
        f'</div></div>', unsafe_allow_html=True
    )

# Show Grid Health Alerts only when edge cases trigger
for lvl, msg in health_notes:
    if lvl == "warn":
        st.warning(f"⚠️ **Grid Diagnostic:** {msg}")
    else:
        st.info(f"ℹ️ **Grid Note:** {msg}")

# Dynamic Zoom Range
low = (1.0 - zoom_pct / 100.0) * min(spot, strike)
high = (1.0 + zoom_pct / 100.0) * max(spot, strike)
df_z = df[(df["S"] >= low) & (df["S"] <= high)].copy()
evo_z = evo[(evo["S"] >= low) & (evo["S"] <= high)].copy()

COMMON_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#FFFFFF",
    font=dict(family="Inter, Segoe UI, sans-serif", size=13, color="#1E293B"),
    hovermode="x unified",
    dragmode=False
)

CHART_CONFIG_2D = {
    "displayModeBar": "hover",
    "displaylogo": False,
    "scrollZoom": False,
    "modeBarButtonsToRemove": ["zoom2d", "pan2d", "select2d", "lasso2d", "zoomIn2d", "zoomOut2d", "autoScale2d", "resetScale2d"]
}

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Valuation & P&L",
    "📐 Option Greeks",
    "⏳ Animated Time Decay",
    "🧊 3D Price Surface",
    "🔬 Benchmark, Health & IV"
])

with tab1:
    col_ctrl1, col_ctrl2 = st.columns([2, 1.5])
    with col_ctrl1:
        opt_type = st.radio("Select Curve View:", ["Call Option", "Put Option", "Compare Both"], horizontal=True)
    with col_ctrl2:
        show_pnl = st.checkbox("Show Net Buyer P&L & Breakeven", value=False)

    fig1 = go.Figure()

    if opt_type in ["Call Option", "Compare Both"]:
        fig1.add_trace(go.Scatter(
            x=df_z["S"], y=df_z["CallPayoff"], name="Call Intrinsic Payoff (Expiry)",
            line=dict(color="#94A3B8", width=2, dash="dash")
        ))
        fig1.add_trace(go.Scatter(
            x=df_z["S"], y=df_z["CallPrice"], name="Call Option Value V(S, 0)",
            line=dict(color="#2563EB", width=3.5),
            fill="tonexty" if opt_type == "Call Option" else None,
            fillcolor="rgba(37, 99, 235, 0.12)"
        ))
        fig1.add_trace(go.Scatter(
            x=[spot], y=[summary["CallPrice"]], mode="markers", name="Current Call Price",
            marker=dict(color="#2563EB", size=11, line=dict(color="#FFFFFF", width=2.5)),
            showlegend=False
        ))
        if show_pnl and opt_type == "Call Option":
            net_call_pnl = df_z["CallPayoff"] - summary["CallPrice"]
            breakeven_c = strike + summary["CallPrice"]
            fig1.add_trace(go.Scatter(
                x=df_z["S"], y=net_call_pnl, name=f"Net Buyer P&L (Breakeven: {breakeven_c:.0f})",
                line=dict(color="#F59E0B", width=2.5)
            ))
            fig1.add_hline(y=0, line_color="#64748B", line_width=1)

    if opt_type in ["Put Option", "Compare Both"]:
        fig1.add_trace(go.Scatter(
            x=df_z["S"], y=df_z["PutPayoff"], name="Put Intrinsic Payoff (Expiry)",
            line=dict(color="#CBD5E1", width=2, dash="dot")
        ))
        fig1.add_trace(go.Scatter(
            x=df_z["S"], y=df_z["PutPrice"], name="Put Option Value P(S, 0)",
            line=dict(color="#0D9488", width=3.5),
            fill="tonexty" if opt_type == "Put Option" else None,
            fillcolor="rgba(13, 148, 136, 0.12)"
        ))
        fig1.add_trace(go.Scatter(
            x=[spot], y=[summary["PutPrice"]], mode="markers", name="Current Put Price",
            marker=dict(color="#0D9488", size=11, line=dict(color="#FFFFFF", width=2.5)),
            showlegend=False
        ))
        if show_pnl and opt_type == "Put Option":
            net_put_pnl = df_z["PutPayoff"] - summary["PutPrice"]
            breakeven_p = strike - summary["PutPrice"]
            fig1.add_trace(go.Scatter(
                x=df_z["S"], y=net_put_pnl, name=f"Net Buyer P&L (Breakeven: {breakeven_p:.0f})",
                line=dict(color="#F59E0B", width=2.5)
            ))
            fig1.add_hline(y=0, line_color="#64748B", line_width=1)

    if opt_type == "Call Option":
        fig1.add_vrect(x0=low, x1=strike, fillcolor="#FEF3C7", opacity=0.30, line_width=0)
        fig1.add_vrect(x0=strike, x1=high, fillcolor="#D1FAE5", opacity=0.30, line_width=0)
        fig1.add_annotation(x=(low + strike) / 2, y=0.95, yref="paper", text="Out-of-the-Money (OTM)",
                            showarrow=False, font=dict(color="#92400E", size=12))
        fig1.add_annotation(x=(strike + high) / 2, y=0.95, yref="paper", text="In-the-Money (ITM)",
                            showarrow=False, font=dict(color="#065F46", size=12))

    fig1.add_vline(x=strike, line_dash="dot", line_color="#E11D48", line_width=2)
    fig1.add_annotation(x=strike, y=0.84, yref="paper", text=f"Strike K = {strike:.0f}", showarrow=False,
                        bgcolor="rgba(255,255,255,0.92)", bordercolor="#E11D48", font=dict(color="#BE123C", size=12))

    fig1.add_vline(x=spot, line_dash="dashdot", line_color="#059669", line_width=2)
    fig1.add_annotation(x=spot, y=0.72, yref="paper", text=f"Spot S = {spot:.0f}", showarrow=False,
                        bgcolor="rgba(255,255,255,0.92)", bordercolor="#059669", font=dict(color="#047857", size=12))

    fig1.update_layout(
        **COMMON_LAYOUT, height=490,
        title=dict(text="Option Price vs. Intrinsic Payoff (Shaded Band = Time Value)", y=0.96, font=dict(size=16, color="#0F172A")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=85, b=50),
        xaxis=dict(title="Underlying Stock Price (S)", gridcolor="#E2E8F0", fixedrange=True),
        yaxis=dict(title="Option Value / P&L (₹)", gridcolor="#E2E8F0", fixedrange=True)
    )
    st.plotly_chart(fig1, use_container_width=True, theme=None, config=CHART_CONFIG_2D)

with tab2:
    fig2 = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Delta (Δ = ∂V/∂S)", "Gamma (Γ = ∂²V/∂S²)", "Daily Theta (Θ = ∂V/∂t)")
    )
    fig2.add_trace(go.Scatter(x=df_z["S"], y=df_z["Delta"], name="Call Delta",
                              line=dict(color="#059669", width=3), fill="tozeroy", fillcolor="rgba(5, 150, 105, 0.10)"), row=1, col=1)
    fig2.add_trace(go.Scatter(x=[spot], y=[summary["CallDelta"]], mode="markers", name="Spot Delta",
                              marker=dict(color="#059669", size=10, line=dict(color="#FFFFFF", width=2))), row=1, col=1)

    fig2.add_trace(go.Scatter(x=df_z["S"], y=df_z["Gamma"], name="Gamma",
                              line=dict(color="#4F46E5", width=3), fill="tozeroy", fillcolor="rgba(79, 70, 229, 0.10)"), row=1, col=2)
    fig2.add_trace(go.Scatter(x=[spot], y=[summary["Gamma"]], mode="markers", name="Spot Gamma",
                              marker=dict(color="#4F46E5", size=10, line=dict(color="#FFFFFF", width=2))), row=1, col=2)

    fig2.add_trace(go.Scatter(x=df_z["S"], y=df_z["Theta"], name="Daily Theta",
                              line=dict(color="#E11D48", width=3), fill="tozeroy", fillcolor="rgba(225, 29, 72, 0.10)"), row=1, col=3)
    fig2.add_trace(go.Scatter(x=[spot], y=[summary["Theta"]], mode="markers", name="Spot Theta",
                              marker=dict(color="#E11D48", size=10, line=dict(color="#FFFFFF", width=2))), row=1, col=3)

    for col_i in [1, 2, 3]:
        fig2.add_vline(x=strike, line_dash="dot", line_color="#94A3B8", row=1, col=col_i)
        fig2.add_vline(x=spot, line_dash="dash", line_color="#0F172A", row=1, col=col_i)

    fig2.update_layout(**COMMON_LAYOUT, height=420, showlegend=False)
    fig2.update_xaxes(title_text="Stock Price (S)", gridcolor="#E2E8F0", fixedrange=True)
    fig2.update_yaxes(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1", fixedrange=True)
    st.plotly_chart(fig2, use_container_width=True, theme=None, config=CHART_CONFIG_2D)

    g1, g2, g3, g4 = st.columns(4)
    with g1:
        st.markdown(f'<div class="greek-box"><b>📌 Delta:</b> A ₹100 rise in stock adds <b>₹ {summary["CallDelta"]*100:.2f}</b> to Call (Put drops ₹ {abs(summary["PutDelta"])*100:.2f}).</div>', unsafe_allow_html=True)
    with g2:
        st.markdown(f'<div class="greek-box"><b>📌 Gamma:</b> Peaks near Strike <b>{strike:.0f}</b>. A ₹100 stock move shifts Delta by <b>{summary["Gamma"]*100:.3f}</b>.</div>', unsafe_allow_html=True)
    with g3:
        st.markdown(f'<div class="greek-box"><b>📌 Theta:</b> Time decay erodes <b>₹ {abs(summary["Theta"]):.2f}</b> per day from this Call if stock stays flat.</div>', unsafe_allow_html=True)
    with g4:
        st.markdown(f'<div class="greek-box"><b>📌 Vega & Rho:</b> +1% Volatility adds <b>₹ {exact["vega"]:.2f}</b>. +1% Rate adds <b>₹ {exact["rho_c"]:.2f}</b> (Call).</div>', unsafe_allow_html=True)

with tab3:
    col_t1, col_t2 = st.columns([1.45, 1.0])
    with col_t1:
        piv_anim = evo_z.pivot(index="TimeRemaining", columns="S", values="V").sort_index()
        t_orig = piv_anim.index.values.astype(float)
        s_vals = piv_anim.columns.values.astype(float)
        z_orig = piv_anim.values

        # Interpolate in sqrt(time) into 31 physically accurate, silky-smooth frames
        t_smooth = np.linspace(0.0, t_orig[-1], 31)
        z_smooth = np.zeros((31, len(s_vals)))
        for ci in range(len(s_vals)):
            z_smooth[:, ci] = np.interp(np.sqrt(t_smooth), np.sqrt(t_orig), z_orig[:, ci])

        max_y = float(np.max(z_smooth))
        frames = []
        slider_steps = []
        for k in range(31):
            if days <= 2:
                d_label = f"{t_smooth[k]*365*24:.0f}h"
            elif days < 15:
                d_label = f"{t_smooth[k]*365:.1f}d"
            else:
                d_label = f"{round(t_smooth[k]*365)}d"
            fname = f"f_{k}"
            frames.append(go.Frame(
                data=[go.Scatter(x=s_vals, y=z_smooth[k, :])],
                traces=[1],
                name=fname
            ))
            slider_steps.append(dict(
                method="animate",
                args=[[fname], dict(mode="immediate", frame=dict(duration=90, redraw=False), transition=dict(duration=70))],
                label=d_label
            ))

        fig3 = go.Figure(
            data=[
                go.Scatter(x=s_vals, y=z_smooth[0, :], name="Payoff at Expiry (0d)",
                           line=dict(color="#94A3B8", width=2, dash="dash")),
                go.Scatter(x=s_vals, y=z_smooth[-1, :], name="Evolving Value V(S, t)",
                           line=dict(color="#2563EB", width=3.5),
                           fill="tonexty", fillcolor="rgba(37, 99, 235, 0.12)")
            ],
            frames=frames
        )
        fig3.add_vline(x=strike, line_dash="dot", line_color="#E11D48")
        fig3.update_layout(
            **COMMON_LAYOUT, height=530,
            title=dict(text="Smooth √t Backward PDE March (Choose Speed & Press Play)", y=0.96, font=dict(size=15, color="#0F172A")),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
            margin=dict(t=85, b=145),
            xaxis=dict(title="Stock Price (S)", gridcolor="#E2E8F0", fixedrange=True),
            yaxis=dict(title="Call Option Value (₹)", gridcolor="#E2E8F0", range=[-30, max_y * 1.06], fixedrange=True),
            updatemenus=[dict(
                type="buttons", direction="right", showactive=True,
                x=0.0, y=-0.16, xanchor="left", yanchor="top",
                bgcolor="#EFF6FF", bordercolor="#93C5FD", borderwidth=1,
                font=dict(family="Inter, Segoe UI, sans-serif", size=12.5, color="#1E3A8A"),
                buttons=[
                    dict(label="▶ Play (1x)", method="animate",
                         args=[None, dict(frame=dict(duration=90, redraw=False), fromcurrent=False,
                                          transition=dict(duration=75, easing="linear"))]),
                    dict(label="🐢 0.5x", method="animate",
                         args=[None, dict(frame=dict(duration=200, redraw=False), fromcurrent=False,
                                          transition=dict(duration=180, easing="linear"))]),
                    dict(label="⚡ 2x", method="animate",
                         args=[None, dict(frame=dict(duration=38, redraw=False), fromcurrent=False,
                                          transition=dict(duration=32, easing="linear"))]),
                    dict(label="⏸ Pause", method="animate",
                         args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate",
                                            transition=dict(duration=0))])
                ]
            )],
            sliders=[dict(
                active=30,
                yanchor="top", y=-0.30, xanchor="left", x=0.0, len=1.0,
                font=dict(family="Inter, Segoe UI, sans-serif", size=11, color="#475569"),
                currentvalue=dict(prefix="Time Remaining: ", visible=True, font=dict(size=13, color="#0F172A")),
                steps=slider_steps
            )]
        )
        st.plotly_chart(fig3, use_container_width=True, theme=None, config=CHART_CONFIG_2D)

    with col_t2:
        st.markdown("#### 📅 Option Price Scenario Matrix")
        st.caption("Estimated Call Value across Stock Prices & Time Remaining")
        row_idx = np.unique(np.linspace(0, piv_anim.shape[1] - 1, min(9, piv_anim.shape[1]), dtype=int))
        col_idx = np.unique(np.linspace(0, piv_anim.shape[0] - 1, min(5, piv_anim.shape[0]), dtype=int))
        mat_small = piv_anim.iloc[col_idx, row_idx].T.copy()

        # Always guarantee unique column & index labels (even for 1-day expiry)
        if days <= 2:
            mat_small.columns = [f"{c*365*24:.1f}h" for c in mat_small.columns]
        elif days < 15:
            mat_small.columns = [f"{c*365:.1f}d" for c in mat_small.columns]
        else:
            mat_small.columns = [f"{round(c*365)}d" for c in mat_small.columns]

        mat_small.index = [f"₹ {s:.2f}" if spot < 100 else f"₹ {s:.0f}" for s in mat_small.index]
        st.dataframe(mat_small.style.background_gradient(cmap="Blues").format("₹ {:.1f}"), use_container_width=True, height=430)

with tab4:
    surf_mode = st.radio(
        "Select 3D Surface:",
        ["Call Surface V(S, t)", "Put Surface P(S, t)", "3D Gamma Ridge Γ(S, t)"],
        horizontal=True
    )
    piv = evo_z.pivot(index="TimeRemaining", columns="S", values="V").sort_index()
    s_cols = piv.columns.values.astype(float)
    t_days = piv.index.values.astype(float) * 365.0

    if surf_mode == "Call Surface V(S, t)":
        x_vals, y_vals, z_data = s_cols, t_days, piv.values
        z_title, c_scale = "Call Price (₹)", "YlGnBu"
    elif surf_mode == "Put Surface P(S, t)":
        x_vals, y_vals = s_cols, t_days
        z_data = piv.values - s_cols[None, :] + strike * np.exp(-(rate / 100.0) * piv.index.values[:, None])
        z_title, c_scale = "Put Price (₹)", "YlGnBu"
    else:
        dS_grid = s_cols[1] - s_cols[0]
        x_vals, y_vals = s_cols[1:-1], t_days[1:]
        z_data = (piv.values[1:, 2:] - 2.0 * piv.values[1:, 1:-1] + piv.values[1:, :-2]) / (dS_grid ** 2)
        z_title, c_scale = "Gamma (Γ)", "Plasma"

    z_top = max(float(np.max(z_data) * 1.06), 1e-6)
    fig4 = go.Figure(data=[go.Surface(
        z=z_data, x=x_vals, y=y_vals,
        colorscale=c_scale, opacity=0.95,
        lighting=dict(ambient=0.65, diffuse=0.8, specular=0.25, roughness=0.4),
        contours=dict(z=dict(show=True, usecolormap=True, project_z=True))
    )])
    fig4.update_layout(
        template="plotly_white", paper_bgcolor="#FFFFFF", font=dict(color="#1E293B"),
        title=dict(text=f"Interactive 3D {surf_mode} — Drag to Rotate", font=dict(size=16, color="#0F172A")),
        scene=dict(
            aspectmode="cube",
            dragmode="turntable",
            xaxis=dict(title="Stock Price (S)", range=[float(x_vals.min()), float(x_vals.max())], backgroundcolor="#F8FAFC", gridcolor="#CBD5E1"),
            yaxis=dict(title="Days Left", range=[float(y_vals.min()), float(y_vals.max())], backgroundcolor="#F8FAFC", gridcolor="#CBD5E1"),
            zaxis=dict(title=z_title, range=[0, z_top], backgroundcolor="#F8FAFC", gridcolor="#CBD5E1"),
            camera=dict(eye=dict(x=1.95, y=-1.95, z=1.05))
        ),
        margin=dict(l=20, r=20, t=55, b=25),
        height=580
    )
    st.plotly_chart(fig4, use_container_width=True, theme=None, config={"displaylogo": False})

with tab5:
    col_d1, col_d2 = st.columns([1.35, 1.0])
    with col_d1:
        st.markdown("#### Numerical Validation: C Explicit FDM vs. Analytical Black-Scholes")
        bench_df = pd.DataFrame({
            "Metric": ["Call Price (₹)", "Put Price (₹)", "Call Delta (Δ)", "Put Delta (Δ)", "Gamma (Γ)", "Daily Theta (Θ)", "Vega (per 1% σ)", "Rho Call (per 1% r)"],
            "C Explicit FDM": [
                f"{summary['CallPrice']:.4f}", f"{summary['PutPrice']:.4f}",
                f"{summary['CallDelta']:.4f}", f"{summary['PutDelta']:.4f}",
                f"{summary['Gamma']:.6f}", f"{summary['Theta']:.4f}", "—", "—"
            ],
            "Exact Analytical BS": [
                f"{exact['call']:.4f}", f"{exact['put']:.4f}",
                f"{exact['delta_c']:.4f}", f"{exact['delta_p']:.4f}",
                f"{exact['gamma']:.6f}", f"{exact['theta_c']:.4f}",
                f"{exact['vega']:.4f}", f"{exact['rho_c']:.4f}"
            ],
            "Grade": [
                grade_accuracy(abs(summary['CallPrice'] - exact['call']), exact['call']),
                grade_accuracy(abs(summary['PutPrice'] - exact['put']), exact['put']),
                grade_accuracy(abs(summary['CallDelta'] - exact['delta_c']), exact['delta_c']),
                grade_accuracy(abs(summary['PutDelta'] - exact['delta_p']), exact['delta_p']),
                grade_accuracy(abs(summary['Gamma'] - exact['gamma']), exact['gamma']),
                grade_accuracy(abs(summary['Theta'] - exact['theta_c']), exact['theta_c']),
                "Analytical", "Analytical"
            ]
        })
        st.table(bench_df)

    with col_d2:
        st.markdown("#### 🩺 Numerical Grid Health Check")
        health_df = pd.DataFrame({
            "Diagnostic Check": ["Grid Resolution (M × N)", "Spatial Step (dS)", "Cells per 1σ Move", "CFL Stability (≤ 1.0)", "PDE Monotonicity (σ²K/dS ≥ r)"],
            "Value": [
                f"{int(summary['M'])} × {int(summary['N']):,}",
                f"₹ {summary['dS']:.2f}",
                f"{health_metrics['cells']:.1f} cells",
                f"{health_metrics['cfl']:.4f} ({'Stable' if health_metrics['cfl'] <= 1.0 else 'Unstable'})",
                "Met" if health_metrics["monotone"] else "Drift-Dominated"
            ]
        })
        st.table(health_df)

        st.markdown("#### 🔍 Implied Volatility (IV) Finder")
        iv_col1, iv_col2 = st.columns(2)
        with iv_col1:
            iv_kind = st.radio("Type", ["call", "put"], horizontal=True)
        with iv_col2:
            mkt_price = st.number_input("Market Option Price (₹)", min_value=0.05, value=115.0, step=1.0)
        iv_res = implied_vol(mkt_price, spot, strike, days, rate, kind=iv_kind)
        if iv_res is not None:
            st.success(f"Implied Volatility for ₹ {mkt_price:.2f} {iv_kind.title()}: **{iv_res:.2f}%**")
        else:
            st.warning("Price violates no-arbitrage bounds for these Spot/Strike/Rate inputs.")

    st.divider()
    col_e1, col_e2 = st.columns([3, 1])
    with col_e1:
        st.markdown("#### Live C Grid Table (Zoomed Around Spot)")
    with col_e2:
        csv_bytes = df.round(6).to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download results.csv", data=csv_bytes, file_name="black_scholes_grid.csv", mime="text/csv", use_container_width=True)

    st.dataframe(df_z[["S", "CallPrice", "PutPrice", "Delta", "Gamma", "Theta"]].round(4), use_container_width=True, height=300)

# Save Report PNGs
if export_png:
    plt.style.use('default')
    plt.rcParams.update({'axes.edgecolor': '#CBD5E1', 'axes.linewidth': 0.9, 'figure.facecolor': 'white'})

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        f1, a1 = plt.subplots(figsize=(7.5, 4.5))
        a1.plot(df_z["S"], df_z["CallPayoff"], '--', color='#64748B', label="Payoff at Expiry")
        a1.plot(df_z["S"], df_z["CallPrice"], color='#2563EB', linewidth=2.5, label="Call Price Today V(S,0)")
        a1.fill_between(df_z["S"], df_z["CallPayoff"], df_z["CallPrice"], color='#2563EB', alpha=0.12, label="Time Value")
        a1.axvline(strike, color='#E11D48', linestyle=':', linewidth=1.8, label=f"Strike K={strike:.0f}")
        a1.axvline(spot, color='#059669', linestyle='-.', linewidth=1.8, label=f"Spot S={spot:.0f}")
        a1.set_title("Call Option Valuation & Time Value", fontweight='bold')
        a1.set_xlabel("Stock Price (S)"); a1.set_ylabel("Option Value (₹)")
        a1.grid(alpha=0.25); a1.legend()
        f1.tight_layout()
        b1_img = io.BytesIO()
        f1.savefig(b1_img, format="png", dpi=300)
        zf.writestr("report_fig1_price.png", b1_img.getvalue())
        if IS_WIN:
            f1.savefig(os.path.join(BASE_DIR, "report_fig1_price.png"), dpi=300)
        plt.close(f1)

        f2, (g1, g2, g3) = plt.subplots(1, 3, figsize=(12, 3.8))
        g1.plot(df_z["S"], df_z["Delta"], color='#059669', linewidth=2.2); g1.set_title("Delta (∂V/∂S)"); g1.grid(alpha=0.25)
        g2.plot(df_z["S"], df_z["Gamma"], color='#4F46E5', linewidth=2.2); g2.set_title("Gamma (∂²V/∂S²)"); g2.grid(alpha=0.25)
        g3.plot(df_z["S"], df_z["Theta"], color='#E11D48', linewidth=2.2); g3.set_title("Daily Theta (∂V/∂t)"); g3.grid(alpha=0.25)
        f2.tight_layout()
        b2_img = io.BytesIO()
        f2.savefig(b2_img, format="png", dpi=300)
        zf.writestr("report_fig2_greeks.png", b2_img.getvalue())
        if IS_WIN:
            f2.savefig(os.path.join(BASE_DIR, "report_fig2_greeks.png"), dpi=300)
        plt.close(f2)

        f3 = plt.figure(figsize=(7.5, 5))
        ax3d = f3.add_subplot(111, projection='3d')
        Sg, Tg = np.meshgrid(piv.columns, piv.index * 365)
        ax3d.plot_surface(Sg, Tg, piv.values, cmap='YlGnBu', edgecolor='none', alpha=0.92)
        ax3d.set_title("3D Black-Scholes Option Surface V(S, t)", fontweight='bold')
        ax3d.set_xlabel("Stock Price (S)"); ax3d.set_ylabel("Days Left"); ax3d.set_zlabel("Option Value")
        f3.tight_layout()
        b3_img = io.BytesIO()
        f3.savefig(b3_img, format="png", dpi=300)
        zf.writestr("report_fig3_surface.png", b3_img.getvalue())
        if IS_WIN:
            f3.savefig(os.path.join(BASE_DIR, "report_fig3_surface.png"), dpi=300)
        plt.close(f3)

    st.session_state["report_zip"] = buf.getvalue()

if "report_zip" in st.session_state:
    st.sidebar.download_button(
        "⬇️ Download Report PNGs (.zip)",
        data=st.session_state["report_zip"],
        file_name="Black_Scholes_Report_Charts.zip",
        mime="application/zip",
        use_container_width=True
    )