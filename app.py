import io
import os
import math
import zipfile
import tempfile
import subprocess
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IS_WIN = os.name == "nt"
EXE_NAME = "solver.exe" if IS_WIN else "solver"
SOLVER_EXE = os.path.join(BASE_DIR if IS_WIN else tempfile.gettempdir(), EXE_NAME)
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

HAS_V2 = hasattr(st, "components") and hasattr(st.components, "v2")

PRESETS = {
    "Zerodha Sample (OTM, 30d)":   (8400.0, 8600.0, 30, 18.0, 7.0),
    "At-The-Money Balanced":       (8500.0, 8500.0, 30, 18.0, 7.0),
    "High Volatility Spike (40%)": (8400.0, 8600.0, 45, 40.0, 7.0),
    "1-Day Expiry (Gamma Surge)":  (8500.0, 8500.0, 1, 18.0, 7.0),
    "Deep In-The-Money (ITM)":     (9200.0, 8600.0, 60, 18.0, 7.0),
}

# Handle Hero Pill Clicks cleanly before rendering sidebar widgets
if "apply_hero_preset" in st.session_state:
    p_name = st.session_state.pop("apply_hero_preset")
    if p_name in PRESETS:
        s0, k0, d0, v0, r0 = PRESETS[p_name]
        st.session_state.last_preset = p_name
        st.session_state.preset_select = p_name
        st.session_state.spot = s0
        st.session_state.strike = k0
        st.session_state.days = d0
        st.session_state.vol = v0
        st.session_state.rate = r0

if "last_preset" not in st.session_state:
    st.session_state.last_preset = "Zerodha Sample (OTM, 30d)"
    s0, k0, d0, v0, r0 = PRESETS[st.session_state.last_preset]
    st.session_state.spot = s0
    st.session_state.strike = k0
    st.session_state.days = d0
    st.session_state.vol = v0
    st.session_state.rate = r0

# ---------------------------------------------------------------------------
# 1. Clean 3D Parallax Hero Banner (No background graph, all 5 scenarios)
# ---------------------------------------------------------------------------
if HAS_V2:
    _HERO_HTML = """
    <div class="bs-hero" id="bsHero">
      <div class="bs-layer bs-glow" data-depth="10"></div>
      <div class="bs-layer bs-content" data-depth="18">
        <div class="bs-left">
          <div class="bs-badges">
            <span class="bs-pill live"><span class="pulse-dot"></span> C99 ENGINE · 0.02s SOLVE</span>
            <span class="bs-pill">EXPLICIT FINITE DIFFERENCE</span>
            <span class="bs-pill">CFL STABILITY GUARD</span>
          </div>
          <h1 class="bs-title">Black–Scholes PDE Studio</h1>
          <p class="bs-sub">
            Real-time quantitative option valuation, Greeks, √t time-decay diffusion &amp; 3D surface analytics powered by C.
          </p>
          <div class="bs-picks" id="bsPicks">
            <button type="button" class="bs-pick" data-pick="Zerodha Sample (OTM, 30d)">📊 Zerodha Sample (8400/8600)</button>
            <button type="button" class="bs-pick" data-pick="At-The-Money Balanced">⚖️ ATM Balanced (8500/8500)</button>
            <button type="button" class="bs-pick" data-pick="High Volatility Spike (40%)">⚡ High Vol Spike (40%)</button>
            <button type="button" class="bs-pick" data-pick="1-Day Expiry (Gamma Surge)">⏱️ 1-Day Gamma Surge</button>
            <button type="button" class="bs-pick" data-pick="Deep In-The-Money (ITM)">💰 Deep ITM (9200/8600)</button>
          </div>
        </div>
        <div class="bs-right">
          <div class="quant-orb">
            <div class="ring-spin"></div>
            <div class="orb-sym">∂V/∂t</div>
            <div class="orb-cap">PDE SOLVER</div>
          </div>
        </div>
      </div>
    </div>
    """

    _HERO_CSS = """
    .bs-hero {
        position: relative;
        width: 100%;
        min-height: 185px;
        border-radius: 20px;
        overflow: hidden;
        border: 1px solid rgba(56, 189, 248, 0.25);
        background: linear-gradient(125deg, #0A142B 0%, #050A16 58%, #0C2240 100%);
        box-shadow: 0 18px 46px rgba(0, 0, 0, 0.48), inset 0 1px 0 rgba(255, 255, 255, 0.08);
        font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, sans-serif;
        color: #F8FAFC;
        margin-bottom: 4px;
    }
    .bs-layer {
        position: relative;
        transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1);
        will-change: transform;
    }
    .bs-glow {
        position: absolute;
        right: -50px;
        top: -80px;
        width: 360px;
        height: 360px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(56, 189, 248, 0.20) 0%, rgba(52, 211, 153, 0.07) 50%, transparent 72%);
        pointer-events: none;
    }
    .bs-content {
        position: relative;
        z-index: 2;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 24px;
        padding: 20px 26px;
    }
    .bs-left { flex: 1; min-width: 0; }
    .bs-badges { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
    .bs-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.08em;
        padding: 4px 11px;
        border-radius: 999px;
        background: rgba(56, 189, 248, 0.09);
        border: 1px solid rgba(56, 189, 248, 0.25);
        color: #BAE6FD;
    }
    .bs-pill.live {
        background: rgba(16, 185, 129, 0.13);
        border-color: rgba(52, 211, 153, 0.40);
        color: #A7F3D0;
    }
    .pulse-dot {
        width: 7px; height: 7px; border-radius: 50%;
        background: #34D399; box-shadow: 0 0 10px #34D399;
        animation: bsPulse 2.4s ease-in-out infinite;
    }
    @keyframes bsPulse {
        0%, 100% { transform: scale(1); opacity: 1; }
        50% { transform: scale(1.28); opacity: 0.55; }
    }
    .bs-title {
        margin: 0 0 5px 0;
        font-family: 'Playfair Display', Georgia, serif;
        font-size: clamp(26px, 3.2vw, 38px);
        font-weight: 700;
        letter-spacing: -0.01em;
        background: linear-gradient(95deg, #FFFFFF 0%, #BAE6FD 52%, #5EEAD4 100%);
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .bs-sub {
        margin: 0 0 14px 0;
        font-size: 13.5px;
        line-height: 1.48;
        color: rgba(226, 232, 240, 0.84);
        max-width: 720px;
    }
    .bs-picks { display: flex; flex-wrap: wrap; gap: 7px; }
    .bs-pick {
        background: rgba(15, 28, 56, 0.88);
        border: 1px solid rgba(56, 189, 248, 0.30);
        color: #E0F2FE;
        padding: 6px 12px;
        border-radius: 999px;
        font-size: 11.5px;
        font-weight: 600;
        cursor: pointer;
        font-family: inherit;
        transition: transform 0.18s ease, background 0.18s ease, border-color 0.18s ease, color 0.18s ease;
    }
    .bs-pick:hover {
        transform: translateY(-2px);
        background: rgba(56, 189, 248, 0.22);
        border-color: #38BDF8;
    }
    .bs-pick.active {
        background: linear-gradient(135deg, #0284C7, #38BDF8);
        border-color: #BAE6FD;
        color: #030712;
        font-weight: 700;
        box-shadow: 0 4px 14px rgba(56, 189, 248, 0.35);
    }
    .bs-right { flex-shrink: 0; display: flex; align-items: center; justify-content: center; }
    .quant-orb {
        position: relative;
        width: 118px; height: 118px; border-radius: 50%;
        background: radial-gradient(circle at 35% 30%, rgba(56, 189, 248, 0.20), rgba(5, 10, 22, 0.92) 75%);
        border: 1px solid rgba(56, 189, 248, 0.34);
        box-shadow: 0 0 32px rgba(56, 189, 248, 0.16), inset 0 0 20px rgba(52, 211, 153, 0.09);
        display: flex; flex-direction: column; align-items: center; justify-content: center;
    }
    .ring-spin {
        position: absolute; inset: -6px; border-radius: 50%;
        border: 1.5px dashed rgba(52, 211, 153, 0.45);
        animation: orbSpin 24s linear infinite;
        pointer-events: none;
    }
    @keyframes orbSpin { to { transform: rotate(360deg); } }
    .orb-sym {
        font-size: 25px; font-weight: 800; color: #7DD3FC;
        font-family: Georgia, serif;
        text-shadow: 0 0 14px rgba(56, 189, 248, 0.45);
    }
    .orb-cap {
        margin-top: 5px; font-size: 9px; font-weight: 800;
        letter-spacing: 0.18em; color: #6EE7B7;
    }
    @media (max-width: 760px) {
        .bs-content { flex-direction: column; align-items: flex-start; padding: 18px; }
        .bs-right { display: none; }
    }
    """

    _HERO_JS = """
    export default function ({ parentElement, data, setTriggerValue }) {
        const hero = parentElement.querySelector("#bsHero");
        if (!hero) return;
        const layers = Array.from(hero.querySelectorAll(".bs-layer"));
        const activePreset = data && data.active ? data.active : "";

        const picks = Array.from(hero.querySelectorAll(".bs-pick"));
        picks.forEach((btn) => {
            btn.classList.toggle("active", btn.getAttribute("data-pick") === activePreset);
        });

        const onMove = (e) => {
            const r = hero.getBoundingClientRect();
            const nx = (e.clientX - (r.left + r.width / 2)) / Math.max(r.width, 1);
            const ny = (e.clientY - (r.top + r.height / 2)) / Math.max(r.height, 1);
            layers.forEach((el) => {
                const d = parseFloat(el.dataset.depth || "14");
                el.style.transform = `translate3d(${(-nx * d).toFixed(1)}px, ${(-ny * d * 0.65).toFixed(1)}px, 0)`;
            });
        };
        const onLeave = () => {
            layers.forEach((el) => { el.style.transform = "translate3d(0px, 0px, 0)"; });
        };

        hero.addEventListener("mousemove", onMove, { passive: true });
        hero.addEventListener("mouseleave", onLeave);

        const handlers = [];
        picks.forEach((btn) => {
            const fn = () => {
                const p = btn.getAttribute("data-pick");
                if (p) setTriggerValue("hero_pick", p);
            };
            btn.addEventListener("click", fn);
            handlers.push([btn, fn]);
        });

        return () => {
            hero.removeEventListener("mousemove", onMove);
            hero.removeEventListener("mouseleave", onLeave);
            handlers.forEach(([b, fn]) => b.removeEventListener("click", fn));
        };
    }
    """

    _parallax_hero = st.components.v2.component(
        "bs_parallax_hero_clean",
        html=_HERO_HTML,
        css=_HERO_CSS,
        js=_HERO_JS,
        isolate_styles=True,
    )

    # -----------------------------------------------------------------------
    # 2. Smooth UI Controller: Tab Animations + Click-Anywhere Chart Zoom +
    #    Auto-Collapsing Sidebar + Lightweight Ambient Particles
    # -----------------------------------------------------------------------
    _ui_enhancer = st.components.v2.component(
        "bs_ui_enhancer",
        js="""
        export default function () {
            // A. Load Plotly globally once so modal clones are 100% interactive
            if (typeof window.Plotly === "undefined" && !window.__bsPlotlyScriptLoaded) {
                window.__bsPlotlyScriptLoaded = true;
                const sc = document.createElement("script");
                sc.src = "https://cdn.plot.ly/plotly-2.35.2.min.js";
                document.head.appendChild(sc);
            }

            // B. Lightweight 16-mote ambient background (zero blur = zero lag)
            let bgCanvas = document.getElementById("bsLightMotes");
            const appEl = document.querySelector('[data-testid="stApp"]') || document.body;
            if (!bgCanvas) {
                bgCanvas = document.createElement("canvas");
                bgCanvas.id = "bsLightMotes";
                bgCanvas.style.cssText = "position:fixed;inset:0;width:100vw;height:100vh;z-index:0;pointer-events:none;opacity:0.65;";
                appEl.prepend(bgCanvas);
            }
            if (!window.__bsMotesLoop) {
                window.__bsMotesLoop = true;
                const ctx = bgCanvas.getContext("2d");
                let w = 0, h = 0, t = 0, last = 0;
                const resize = () => { w = bgCanvas.width = window.innerWidth; h = bgCanvas.height = window.innerHeight; };
                window.addEventListener("resize", resize);
                resize();
                const motes = Array.from({ length: 16 }, () => ({
                    x: Math.random(), y: Math.random(),
                    vy: 0.00012 + Math.random() * 0.00022,
                    r: 1.3 + Math.random() * 2.0,
                    ph: Math.random() * Math.PI * 2,
                    mint: Math.random() > 0.45
                }));
                function drawMotes(now) {
                    requestAnimationFrame(drawMotes);
                    if (now - last < 36) return; // gentle ~28fps, ultra-lightweight
                    last = now;
                    ctx.clearRect(0, 0, w, h);
                    for (const m of motes) {
                        m.y -= m.vy;
                        if (m.y < -0.02) { m.y = 1.02; m.x = Math.random(); }
                        const px = m.x * w + Math.sin(t + m.ph) * 14;
                        const py = m.y * h;
                        const a = 0.12 + 0.24 * (0.5 + 0.5 * Math.sin(t * 1.4 + m.ph));
                        ctx.fillStyle = m.mint ? `rgba(52, 211, 153, ${a})` : `rgba(56, 189, 248, ${a})`;
                        ctx.beginPath();
                        ctx.arc(px, py, m.r, 0, Math.PI * 2);
                        ctx.fill();
                    }
                    t += 0.02;
                }
                requestAnimationFrame(drawMotes);
            }

            // C. Modal Styles & DOM (z-index max so nothing can cover it)
            if (!document.getElementById("bsChartLbStyle")) {
                const st = document.createElement("style");
                st.id = "bsChartLbStyle";
                st.textContent = `
                    [data-testid="stPlotlyChart"] {
                        border-radius: 14px;
                        transition: transform 0.20s ease, box-shadow 0.20s ease;
                    }
                    [data-testid="stPlotlyChart"]:hover {
                        box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.45), 0 14px 32px rgba(0, 0, 0, 0.35);
                    }
                    [data-testid="stPlotlyChart"] .nsewdrag {
                        cursor: zoom-in !important;
                    }
                    #bsChartOverlay {
                        position: fixed;
                        inset: 0;
                        z-index: 2147483647 !important;
                        display: none;
                        align-items: center;
                        justify-content: center;
                        background: rgba(2, 5, 14, 0);
                        transition: background 0.35s ease;
                        padding: 20px;
                    }
                    #bsChartOverlay.open { display: flex; }
                    #bsChartOverlay.active { background: rgba(2, 5, 14, 0.86); }
                    #bsChartModal {
                        position: relative;
                        width: min(1180px, 92vw);
                        height: min(690px, 85vh);
                        background: linear-gradient(155deg, #0B152C 0%, #050A16 100%);
                        border: 1px solid rgba(56, 189, 248, 0.50);
                        border-radius: 20px;
                        box-shadow: 0 36px 95px rgba(0, 0, 0, 0.90), 0 0 55px rgba(56, 189, 248, 0.16);
                        padding: 18px 22px;
                        display: flex;
                        flex-direction: column;
                        will-change: transform, opacity;
                    }
                    #bsChartClose {
                        position: absolute;
                        top: 14px;
                        right: 16px;
                        z-index: 10;
                        width: 34px;
                        height: 34px;
                        border-radius: 50%;
                        border: 1px solid rgba(148, 163, 184, 0.35);
                        background: rgba(10, 18, 36, 0.92);
                        color: #E2E8F0;
                        font-size: 15px;
                        font-weight: 700;
                        cursor: pointer;
                    }
                    #bsChartClose:hover { border-color: #FB7185; color: #FB7185; }
                    #bsChartModalPlot { width: 100%; height: 100%; }
                `;
                document.head.appendChild(st);
            }

            if (!document.getElementById("bsChartOverlay")) {
                const ov = document.createElement("div");
                ov.id = "bsChartOverlay";
                ov.innerHTML = `
                    <div id="bsChartModal">
                        <button id="bsChartClose" title="Close (Esc)">✕</button>
                        <div id="bsChartModalPlot"></div>
                    </div>
                `;
                document.body.appendChild(ov);

                const closeOverlay = () => {
                    const modal = document.getElementById("bsChartModal");
                    ov.classList.remove("active");
                    if (modal) {
                        modal.style.transition = "transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.24s ease";
                        modal.style.transform = "scale(0.84)";
                        modal.style.opacity = "0";
                    }
                    setTimeout(() => {
                        ov.classList.remove("open");
                        const target = document.getElementById("bsChartModalPlot");
                        if (target && window.Plotly) {
                            try { window.Plotly.purge(target); } catch (e) {}
                            target.innerHTML = "";
                        }
                    }, 280);
                };
                window.__bsCloseChartModal = closeOverlay;
                ov.addEventListener("click", (e) => {
                    if (e.target === ov) closeOverlay();
                });
                document.getElementById("bsChartClose").addEventListener("click", closeOverlay);
                document.addEventListener("keydown", (e) => {
                    if (e.key === "Escape" && ov.classList.contains("open")) closeOverlay();
                });
            }

            // D. Collapse Streamlit Sidebar automatically when zooming a graph
            function collapseSidebarIfOpen() {
                const sb = document.querySelector('section[data-testid="stSidebar"]');
                if (!sb) return;
                const isExpanded = sb.getAttribute("aria-expanded") === "true" || sb.getBoundingClientRect().width > 80;
                if (!isExpanded) return;
                const btn =
                    sb.querySelector('[data-testid="stSidebarCollapseButton"] button') ||
                    sb.querySelector('[data-testid="stSidebarHeader"] button') ||
                    sb.querySelector('button[aria-label*="Close" i], button[aria-label*="Collapse" i]') ||
                    document.querySelector('[data-testid="stSidebarCollapseButton"] button');
                if (btn) btn.click();
            }

            function cloneSafe(v) {
                if (ArrayBuffer.isView(v)) return Array.from(v);
                if (Array.isArray(v)) return v.map(cloneSafe);
                if (v && typeof v === "object") {
                    const o = {};
                    for (const k of Object.keys(v)) o[k] = cloneSafe(v[k]);
                    return o;
                }
                return v;
            }

            function openChartModal(plotEl) {
                if (!plotEl || typeof window.Plotly === "undefined") return;
                collapseSidebarIfOpen();

                const ov = document.getElementById("bsChartOverlay");
                const modal = document.getElementById("bsChartModal");
                const target = document.getElementById("bsChartModalPlot");

                const srcRect = plotEl.getBoundingClientRect();
                const data = cloneSafe(plotEl.data || []);
                const layout = cloneSafe(plotEl.layout || {});
                const frames = (plotEl._transitionData && plotEl._transitionData._frames)
                    ? cloneSafe(plotEl._transitionData._frames)
                    : null;

                delete layout.width;
                delete layout.height;
                layout.autosize = true;
                layout.paper_bgcolor = "rgba(8, 15, 32, 0)";
                layout.plot_bgcolor = "rgba(5, 10, 22, 0.72)";

                // Keep drag-zoom disabled even inside the zoomed modal for 2D charts
                if (!layout.scene) {
                    layout.dragmode = false;
                    if (layout.xaxis) layout.xaxis.fixedrange = true;
                    if (layout.yaxis) layout.yaxis.fixedrange = true;
                }

                ov.classList.add("open");
                const dstRect = modal.getBoundingClientRect();
                const dx = (srcRect.left + srcRect.width / 2) - (dstRect.left + dstRect.width / 2);
                const dy = (srcRect.top + srcRect.height / 2) - (dstRect.top + dstRect.height / 2);
                const sx = Math.max(0.25, srcRect.width / Math.max(dstRect.width, 1));

                modal.style.transition = "none";
                modal.style.transform = `translate(${dx}px, ${dy}px) scale(${sx})`;
                modal.style.opacity = "0.25";
                void modal.offsetWidth;

                requestAnimationFrame(() => {
                    ov.classList.add("active");
                    modal.style.transition = "transform 0.36s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.28s ease";
                    modal.style.transform = "translate(0px, 0px) scale(1)";
                    modal.style.opacity = "1";
                });

                setTimeout(() => {
                    const spec = frames ? { data, layout, frames } : { data, layout };
                    const cfg = layout.scene
                        ? { responsive: true, displaylogo: false, displayModeBar: true }
                        : {
                            responsive: true,
                            displaylogo: false,
                            scrollZoom: false,
                            doubleClick: false,
                            modeBarButtonsToRemove: ["zoom2d", "pan2d", "select2d", "lasso2d", "zoomIn2d", "zoomOut2d", "autoScale2d", "resetScale2d"]
                        };
                    window.Plotly.newPlot(target, spec.data, spec.layout, cfg).then(() => {
                        if (frames && frames.length) window.Plotly.addFrames(target, frames);
                    });
                }, 60);
            }

            // E. Bind Click-Anywhere-On-Chart (capture phase so Plotly SVG layer never swallows it!)
            function bindCharts() {
                const plots = document.querySelectorAll('[data-testid="stPlotlyChart"] .js-plotly-plot');
                plots.forEach((plotEl) => {
                    if (plotEl.dataset.bsClickBound === "1") return;
                    if (!plotEl.data) return;
                    plotEl.dataset.bsClickBound = "1";

                    let sx = 0, sy = 0;
                    plotEl.addEventListener("pointerdown", (e) => {
                        sx = e.clientX; sy = e.clientY;
                    }, true);

                    plotEl.addEventListener("pointerup", (e) => {
                        if (e.button !== 0) return;
                        const dist = Math.hypot(e.clientX - sx, e.clientY - sy);
                        const is3D = !!(plotEl.layout && plotEl.layout.scene);
                        if (dist > (is3D ? 6 : 12)) return;
                        if (e.target.closest(".modebar, .updatemenu-container, .slider-container, .legend")) return;
                        openChartModal(plotEl);
                    }, true);
                });
            }

            if (!window.__bsUiObserver) {
                window.__bsUiObserver = new MutationObserver(() => {
                    bindCharts();
                });
                window.__bsUiObserver.observe(document.body, { childList: true, subtree: true });
            }
            bindCharts();
        }
        """,
    )

# ---------------------------------------------------------------------------
# Cached C Solver & Analytical Helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def run_c_solver(spot_val, strike_val, days_val, vol_val, rate_val, mtime_key):
    user_input = f"{spot_val}\n{strike_val}\n{days_val}\n{vol_val}\n{rate_val}\n"
    if IS_WIN:
        run_dir = BASE_DIR
        proc = subprocess.run([SOLVER_EXE], input=user_input, text=True, capture_output=True, cwd=run_dir)
        if proc.returncode != 0:
            return None, None, None, proc.stderr
        s_row = pd.read_csv(os.path.join(run_dir, "summary.csv")).iloc[0].to_dict()
        df_res = pd.read_csv(os.path.join(run_dir, "results.csv"))
        df_evo = pd.read_csv(os.path.join(run_dir, "evolution.csv"))
        return s_row, df_res, df_evo, ""
    else:
        with tempfile.TemporaryDirectory(prefix="bs_") as td:
            proc = subprocess.run([SOLVER_EXE], input=user_input, text=True, capture_output=True, cwd=td)
            if proc.returncode != 0:
                return None, None, None, proc.stderr
            s_row = pd.read_csv(os.path.join(td, "summary.csv")).iloc[0].to_dict()
            df_res = pd.read_csv(os.path.join(td, "results.csv"))
            df_evo = pd.read_csv(os.path.join(td, "evolution.csv"))
            return s_row, df_res, df_evo, ""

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

# ==================== CLEAN PROFESSIONAL SIDEBAR ====================
with st.sidebar:
    st.markdown("### 🎯 Market Presets")
    chosen_preset = st.selectbox("Load Scenario", list(PRESETS.keys()), key="preset_select")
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
    st.markdown("### 🔍 Chart & Report")
    zoom_pct = st.slider("X-Axis Zoom Width (±%)", min_value=10, max_value=50, value=28, step=2)
    export_png = st.button("📸 Save Report PNG Charts", use_container_width=True)

# ==================== HIGH-PERFORMANCE SMOOTH DARK CSS ====================
st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [data-testid="stApp"], [data-testid="stMain"] {
    font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, sans-serif;
    color: #F8FAFC;
}

[data-testid="stApp"] {
    background: radial-gradient(circle at 75% 14%, #0E234A 0%, #061024 45%, #03060F 100%) !important;
}

[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stHeader"] {
    background: transparent !important;
}

[data-testid="stMain"] {
    position: relative;
    z-index: 2;
}

[data-testid="stMainBlockContainer"] {
    max-width: 1220px;
    padding-top: 1rem !important;
    padding-bottom: 3.5rem !important;
}

section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div {
    background: rgba(7, 13, 28, 0.96) !important;
}
section[data-testid="stSidebar"] {
    border-right: 1px solid rgba(56, 189, 248, 0.18) !important;
}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #F1F5F9 !important;
} {
    color: #F1F5F9 !important;
}

.metric-card {
    background: linear-gradient(155deg, rgba(12, 22, 46, 0.94), rgba(6, 12, 26, 0.94));
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 14px;
    padding: 14px 18px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.36);
    transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.22s ease;
}
.metric-card:hover {
    transform: translateY(-3px);
    border-color: #38BDF8;
}
.metric-label {
    font-size: 11px; color: #94A3B8; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.6px; margin-bottom: 4px;
}
.metric-val-green { font-size: 24px; color: #34D399; font-weight: 800; }
.metric-val-blue  { font-size: 24px; color: #38BDF8; font-weight: 800; }
.metric-val-red   { font-size: 24px; color: #FB7185; font-weight: 800; }
.metric-val-slate { font-size: 24px; color: #F8FAFC; font-weight: 800; }

.info-banner, .accuracy-banner {
    padding: 12px 16px;
    border-radius: 10px;
    font-size: 13.5px;
    min-height: 52px;
    display: flex;
    align-items: center;
    margin: 10px 0 14px 0;
}
.info-banner {
    background: rgba(14, 34, 68, 0.88);
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-left: 4px solid #38BDF8;
    color: #E0F2FE;
}
.accuracy-banner {
    background: rgba(6, 46, 38, 0.88);
    border: 1px solid rgba(52, 211, 153, 0.22);
    border-left: 4px solid #34D399;
    color: #D1FAE5;
}
.greek-box {
    background: rgba(11, 20, 42, 0.94);
    border: 1px solid rgba(56, 189, 248, 0.20);
    border-radius: 12px;
    padding: 13px 16px;
    font-size: 13.5px;
    color: #CBD5E1;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.28);
}

[data-baseweb="tab-list"] {
    background: rgba(8, 15, 32, 0.90) !important;
    padding: 6px 10px !important;
    border-radius: 14px !important;
    border: 1px solid rgba(56, 189, 248, 0.18) !important;
    gap: 6px !important;
}
[data-baseweb="tab"] {
    color: #94A3B8 !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    transition: background-color 0.22s ease, color 0.22s ease !important;
}
[data-baseweb="tab"]:hover {
    color: #E0F2FE !important;
    background: rgba(56, 189, 248, 0.08) !important;
}
[data-baseweb="tab"][aria-selected="true"] {
    color: #38BDF8 !important;
    background: rgba(56, 189, 248, 0.15) !important;
}

[data-testid="stMain"] [data-baseweb="radio"] > div:first-child {
    display: none !important;
}
[data-testid="stMain"] [data-baseweb="radio"] {
    background: rgba(11, 20, 42, 0.85) !important;
    border: 1px solid rgba(56, 189, 248, 0.26) !important;
    border-radius: 999px !important;
    padding: 5px 14px !important;
    margin: 3px 6px 3px 0 !important;
    transition: all 0.2s ease !important;
}
[data-testid="stMain"] [data-baseweb="radio"]:has(input:checked) {
    background: linear-gradient(135deg, #0284C7 0%, #38BDF8 100%) !important;
    border-color: #7DD3FC !important;
}
[data-testid="stMain"] [data-baseweb="radio"]:has(input:checked) p {
    color: #030712 !important;
    font-weight: 700 !important;
}

#MainMenu, footer { visibility: hidden; }
</style>
""")

# Mount Hero Banner & Interactive UI Enhancer (Lightbox + Tab Animations + Motes)
if HAS_V2:
    hero_res = _parallax_hero(
        key="bs_hero_clean",
        data={"active": chosen_preset},
        on_hero_pick_change=lambda: None,
    )
    hero_pick = getattr(hero_res, "hero_pick", None)
    if hero_pick and hero_pick in PRESETS:
        st.session_state["apply_hero_preset"] = hero_pick
        st.rerun()

    _ui_enhancer(key="bs_ui_fx")
else:
    st.markdown("## 📈 Black–Scholes PDE Option Pricing Studio")
    st.caption("Explicit Finite Difference Method (C99 Engine) • Real-Time Valuation, Greeks & 3D Analytics")

# Run Cached C Solver
exe_mtime = os.path.getmtime(SOLVER_EXE) if os.path.exists(SOLVER_EXE) else 0.0
summary, df, evo, err_msg = run_c_solver(spot, strike, days, vol, rate, exe_mtime)

if summary is None:
    st.error(f"Error running solver! Make sure solver.c compiles cleanly.\n{err_msg}")
    st.stop()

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

# Breakdown + Accuracy Banners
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
    template="plotly_dark",
    paper_bgcolor="rgba(10, 18, 36, 0.88)",
    plot_bgcolor="rgba(5, 10, 22, 0.80)",
    font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", size=13, color="#E2E8F0"),
    hovermode="x unified",
    dragmode=False
)

CHART_CONFIG_2D = {
    "displayModeBar": "hover",
    "displaylogo": False,
    "scrollZoom": False,
    "doubleClick": False,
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
            line=dict(color="#64748B", width=2, dash="dash")
        ))
        fig1.add_trace(go.Scatter(
            x=df_z["S"], y=df_z["CallPrice"], name="Call Option Value V(S, 0)",
            line=dict(color="#38BDF8", width=3.5),
            fill="tonexty" if opt_type == "Call Option" else None,
            fillcolor="rgba(56, 189, 248, 0.14)"
        ))
        fig1.add_trace(go.Scatter(
            x=[spot], y=[summary["CallPrice"]], mode="markers", name="Current Call Price",
            marker=dict(color="#38BDF8", size=11, line=dict(color="#FFFFFF", width=2.5)),
            showlegend=False
        ))
        if show_pnl and opt_type == "Call Option":
            net_call_pnl = df_z["CallPayoff"] - summary["CallPrice"]
            breakeven_c = strike + summary["CallPrice"]
            fig1.add_trace(go.Scatter(
                x=df_z["S"], y=net_call_pnl, name=f"Net Buyer P&L (Breakeven: {breakeven_c:.0f})",
                line=dict(color="#FBBF24", width=2.5)
            ))
            fig1.add_hline(y=0, line_color="#475569", line_width=1)

    if opt_type in ["Put Option", "Compare Both"]:
        fig1.add_trace(go.Scatter(
            x=df_z["S"], y=df_z["PutPayoff"], name="Put Intrinsic Payoff (Expiry)",
            line=dict(color="#475569", width=2, dash="dot")
        ))
        fig1.add_trace(go.Scatter(
            x=df_z["S"], y=df_z["PutPrice"], name="Put Option Value P(S, 0)",
            line=dict(color="#34D399", width=3.5),
            fill="tonexty" if opt_type == "Put Option" else None,
            fillcolor="rgba(52, 211, 153, 0.14)"
        ))
        fig1.add_trace(go.Scatter(
            x=[spot], y=[summary["PutPrice"]], mode="markers", name="Current Put Price",
            marker=dict(color="#34D399", size=11, line=dict(color="#FFFFFF", width=2.5)),
            showlegend=False
        ))
        if show_pnl and opt_type == "Put Option":
            net_put_pnl = df_z["PutPayoff"] - summary["PutPrice"]
            breakeven_p = strike - summary["PutPrice"]
            fig1.add_trace(go.Scatter(
                x=df_z["S"], y=net_put_pnl, name=f"Net Buyer P&L (Breakeven: {breakeven_p:.0f})",
                line=dict(color="#FBBF24", width=2.5)
            ))
            fig1.add_hline(y=0, line_color="#475569", line_width=1)

    if opt_type == "Call Option":
        fig1.add_vrect(x0=low, x1=strike, fillcolor="#FBBF24", opacity=0.05, line_width=0)
        fig1.add_vrect(x0=strike, x1=high, fillcolor="#34D399", opacity=0.06, line_width=0)
        fig1.add_annotation(x=(low + strike) / 2, y=0.95, yref="paper", text="Out-of-the-Money (OTM)",
                            showarrow=False, font=dict(color="#FDE68A", size=12))
        fig1.add_annotation(x=(strike + high) / 2, y=0.95, yref="paper", text="In-the-Money (ITM)",
                            showarrow=False, font=dict(color="#6EE7B7", size=12))

    fig1.add_vline(x=strike, line_dash="dot", line_color="#FB7185", line_width=2)
    fig1.add_annotation(x=strike, y=0.84, yref="paper", text=f"Strike K = {strike:.0f}", showarrow=False,
                        bgcolor="rgba(15,23,42,0.92)", bordercolor="#FB7185", font=dict(color="#FDA4AF", size=12))

    fig1.add_vline(x=spot, line_dash="dashdot", line_color="#34D399", line_width=2)
    fig1.add_annotation(x=spot, y=0.72, yref="paper", text=f"Spot S = {spot:.0f}", showarrow=False,
                        bgcolor="rgba(15,23,42,0.92)", bordercolor="#34D399", font=dict(color="#6EE7B7", size=12))

    fig1.update_layout(
        **COMMON_LAYOUT, height=480,
        title=dict(text="Option Price vs. Intrinsic Payoff (Click Chart to Expand)", y=0.96, font=dict(size=16, color="#F8FAFC")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=85, b=50),
        xaxis=dict(title="Underlying Stock Price (S)", gridcolor="rgba(148,163,184,0.12)", fixedrange=True),
        yaxis=dict(title="Option Value / P&L (₹)", gridcolor="rgba(148,163,184,0.12)", fixedrange=True)
    )
    st.plotly_chart(fig1, use_container_width=True, theme=None, config=CHART_CONFIG_2D)

with tab2:
    st.caption("Click anywhere on Delta, Gamma, or Theta to zoom it centered & interactive.")
    gcol1, gcol2, gcol3 = st.columns(3)

    def make_greek_fig(y_col, y_spot, title_txt, col_hex, fill_rgba):
        fg = go.Figure()
        fg.add_trace(go.Scatter(x=df_z["S"], y=df_z[y_col], name=title_txt,
                                line=dict(color=col_hex, width=3), fill="tozeroy", fillcolor=fill_rgba))
        fg.add_trace(go.Scatter(x=[spot], y=[y_spot], mode="markers", name="Current Spot",
                                marker=dict(color=col_hex, size=10, line=dict(color="#FFFFFF", width=2)),
                                showlegend=False))
        fg.add_vline(x=strike, line_dash="dot", line_color="#64748B")
        fg.add_vline(x=spot, line_dash="dash", line_color="#F8FAFC")
        fg.update_layout(
            **COMMON_LAYOUT, height=370, showlegend=False,
            title=dict(text=title_txt, font=dict(size=14, color="#F8FAFC")),
            margin=dict(t=55, l=48, r=18, b=45),
            xaxis=dict(title="Stock Price (S)", gridcolor="rgba(148,163,184,0.12)", fixedrange=True),
            yaxis=dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="#334155", fixedrange=True)
        )
        return fg

    with gcol1:
        st.plotly_chart(make_greek_fig("Delta", summary["CallDelta"], "Delta (Δ = ∂V/∂S)", "#34D399", "rgba(52, 211, 153, 0.14)"),
                        use_container_width=True, theme=None, config=CHART_CONFIG_2D)
    with gcol2:
        st.plotly_chart(make_greek_fig("Gamma", summary["Gamma"], "Gamma (Γ = ∂²V/∂S²)", "#818CF8", "rgba(129, 140, 248, 0.15)"),
                        use_container_width=True, theme=None, config=CHART_CONFIG_2D)
    with gcol3:
        st.plotly_chart(make_greek_fig("Theta", summary["Theta"], "Daily Theta (Θ = ∂V/∂t)", "#FB7185", "rgba(251, 113, 133, 0.15)"),
                        use_container_width=True, theme=None, config=CHART_CONFIG_2D)

    g1, g2, g3, g4 = st.columns(4)
    with g1:
        st.markdown(f'<div class="greek-box"><b>📌 Delta:</b> A ₹100 rise in stock adds <b style="color:#34D399;">₹ {summary["CallDelta"]*100:.2f}</b> to Call (Put drops ₹ {abs(summary["PutDelta"])*100:.2f}).</div>', unsafe_allow_html=True)
    with g2:
        st.markdown(f'<div class="greek-box"><b>📌 Gamma:</b> Peaks near Strike <b>{strike:.0f}</b>. A ₹100 stock move shifts Delta by <b style="color:#818CF8;">{summary["Gamma"]*100:.3f}</b>.</div>', unsafe_allow_html=True)
    with g3:
        st.markdown(f'<div class="greek-box"><b>📌 Theta:</b> Time decay erodes <b style="color:#FB7185;">₹ {abs(summary["Theta"]):.2f}</b> per day from this Call if stock stays flat.</div>', unsafe_allow_html=True)
    with g4:
        st.markdown(f'<div class="greek-box"><b>📌 Vega &amp; Rho:</b> +1% Volatility adds <b style="color:#38BDF8;">₹ {exact["vega"]:.2f}</b>. +1% Rate adds <b>₹ {exact["rho_c"]:.2f}</b> (Call).</div>', unsafe_allow_html=True)

with tab3:
    col_t1, col_t2 = st.columns([1.45, 1.0])
    with col_t1:
        piv_anim = evo_z.pivot(index="TimeRemaining", columns="S", values="V").sort_index()
        t_orig = piv_anim.index.values.astype(float)
        s_vals = piv_anim.columns.values.astype(float)
        z_orig = piv_anim.values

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
            frames.append(go.Frame(data=[go.Scatter(x=s_vals, y=z_smooth[k, :])], traces=[1], name=fname))
            slider_steps.append(dict(
                method="animate",
                args=[[fname], dict(mode="immediate", frame=dict(duration=90, redraw=False), transition=dict(duration=70))],
                label=d_label
            ))

        fig3 = go.Figure(
            data=[
                go.Scatter(x=s_vals, y=z_smooth[0, :], name="Payoff at Expiry (0d)",
                           line=dict(color="#64748B", width=2, dash="dash")),
                go.Scatter(x=s_vals, y=z_smooth[-1, :], name="Evolving Value V(S, t)",
                           line=dict(color="#38BDF8", width=3.5),
                           fill="tonexty", fillcolor="rgba(56, 189, 248, 0.14)")
            ],
            frames=frames
        )
        fig3.add_vline(x=strike, line_dash="dot", line_color="#FB7185")
        fig3.update_layout(
            **COMMON_LAYOUT, height=530,
            title=dict(text="Smooth √t Backward PDE March (Click Chart to Expand)", y=0.96, font=dict(size=15, color="#F8FAFC")),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
            margin=dict(t=85, b=145),
            xaxis=dict(title="Stock Price (S)", gridcolor="rgba(148,163,184,0.12)", fixedrange=True),
            yaxis=dict(title="Call Option Value (₹)", gridcolor="rgba(148,163,184,0.12)", range=[-30, max_y * 1.06], fixedrange=True),
            updatemenus=[dict(
                type="buttons", direction="right", showactive=True,
                x=0.0, y=-0.16, xanchor="left", yanchor="top",
                bgcolor="#0F172A", bordercolor="#38BDF8", borderwidth=1,
                font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", size=12.5, color="#E0F2FE"),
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
                font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", size=11, color="#94A3B8"),
                currentvalue=dict(prefix="Time Remaining: ", visible=True, font=dict(size=13, color="#F8FAFC")),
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

        if days <= 2:
            mat_small.columns = [f"{c*365*24:.1f}h" for c in mat_small.columns]
        elif days < 15:
            mat_small.columns = [f"{c*365:.1f}d" for c in mat_small.columns]
        else:
            mat_small.columns = [f"{round(c*365)}d" for c in mat_small.columns]

        mat_small.index = [f"₹ {s:.2f}" if spot < 100 else f"₹ {s:.0f}" for s in mat_small.index]
        st.dataframe(mat_small.style.background_gradient(cmap="YlGnBu").format("₹ {:.1f}"), use_container_width=True, height=430)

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
        dS_grid = max(s_cols[1] - s_cols[0], 1e-6) if len(s_cols) >= 2 else 1.0
        x_vals, y_vals = s_cols[1:-1], t_days[1:]
        z_data = (piv.values[1:, 2:] - 2.0 * piv.values[1:, 1:-1] + piv.values[1:, :-2]) / (dS_grid ** 2)
        z_title, c_scale = "Gamma (Γ)", "Plasma"

    z_top = max(float(np.max(z_data) * 1.06), 1e-6)
    fig4 = go.Figure(data=[go.Surface(
        z=z_data, x=x_vals, y=y_vals,
        colorscale=c_scale, opacity=0.95,
        contours=dict(z=dict(show=True, usecolormap=True, project_z=True))
    )])
    fig4.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(10, 18, 36, 0.88)", font=dict(color="#E2E8F0"),
        title=dict(text=f"Interactive 3D {surf_mode} — Drag to Rotate, Click to Expand", font=dict(size=16, color="#F8FAFC")),
        scene=dict(
            aspectmode="cube",
            dragmode="turntable",
            xaxis=dict(title="Stock Price (S)", range=[float(x_vals.min()), float(x_vals.max())], backgroundcolor="#081022", gridcolor="#1E293B"),
            yaxis=dict(title="Days Left", range=[float(y_vals.min()), float(y_vals.max())], backgroundcolor="#081022", gridcolor="#1E293B"),
            zaxis=dict(title=z_title, range=[0, z_top], backgroundcolor="#081022", gridcolor="#1E293B"),
            camera=dict(eye=dict(x=1.95, y=-1.95, z=1.05))
        ),
        margin=dict(l=20, r=20, t=55, b=25),
        height=560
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

# Save Clean White Academic Report PNGs (+ ZIP download for Cloud)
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
