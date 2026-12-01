<div align="center">

# 📈 Black–Scholes PDE Option Pricing Studio

Built for my **Programming in C** course project—combining a pure **C99 Explicit Finite Difference numerical engine** with an interactive **Python + Streamlit + Plotly** visual studio (developed with AI assistance for the frontend and documentation).

[![Live App](https://img.shields.io/badge/Live_Demo-Launch_Studio-059669?style=for-the-badge&logo=streamlit&logoColor=white)](https://black-scholes-kffhsssc6ufsbriacw22gt.streamlit.app/)
[![Language](https://img.shields.io/badge/Engine-C99-00599C?style=for-the-badge&logo=c&logoColor=white)](#)
[![Frontend](https://img.shields.io/badge/Visuals-Python_%7C_Plotly-2563EB?style=for-the-badge&logo=python&logoColor=white)](#)
[![Accuracy](https://img.shields.io/badge/Accuracy-99.96%25-0D9488?style=for-the-badge)](#)

<br/>

Solves the continuous **Black–Scholes Partial Differential Equation** backward in time from expiration to today across a discretized price–time grid, computing **Call & Put premiums, Option Greeks ($\Delta, \Gamma, \Theta$), and 3D valuation surfaces** in **~0.02 seconds**.

</div>

---

## ✨ Key Features

* **Pure C99 Numerical Engine (`solver.c`):** Uses standard `stdio.h` and `math.h` with simple 1D arrays (`M = 300` spatial steps) and nested loops—zero pointers or dynamic heap complexity.
* **Dynamic CFL Stability Guard:** Automatically scales time steps $N \ge \max\big(5000,\; 2T(\sigma^2 M^2 + r) + 100\big)$ to maintain a $2\times$ safety margin ($\text{CFL} \le 0.5$) and prevent explicit grid blow-up at high volatilities.
* **Interactive Financial Studio (`app.py`):**
  * **Valuation & Net P&L:** Smooth Call/Put pricing curves vs. expiration payoff, shaded **Time Value**, OTM/ITM regions, and Breakeven lines.
  * **Option Greeks & Plain-English Advisor:** Central-difference **Delta ($\Delta$)**, **Gamma ($\Gamma$)**, and daily **Theta ($\Theta$)** alongside analytical **Vega & Rho**.
  * **Smooth $\sqrt{t}$ Time-Decay Animation:** Variable-speed playback ($0.5\times, 1\times, 2\times$) showing the sharp strike kink diffusing backward in time, paired with a price scenario matrix.
  * **Interactive 3D Surfaces:** Rotatable 3D **Call Surface**, **Put Surface**, and **3D Gamma Ridge** with floor contour projections.
  * **Analytical Referee & Diagnostics:** Real-time accuracy grading against closed-form Black–Scholes, CFL/grid-density health warnings, and a bisection **Implied Volatility (IV)** calculator.

---

## 🛠️ Mathematical & Technical Highlights

* **Explicit 3-Point Stencil:** Discretizes $\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + r S \frac{\partial V}{\partial S} - rV = 0$ into algebraic weights $A_i, B_i, C_i$ where $dS$ cancels cleanly:
  $$V_i^{\text{today}} = A_i V_{i-1}^{\text{tomorrow}} + B_i V_i^{\text{tomorrow}} + C_i V_{i+1}^{\text{tomorrow}}$$
* **Boundary Conditions & Parity:** Enforces $V(0, t) = 0$ at bankruptcy, $V(S_{\max}, t) = S_{\max} - K e^{-r\,t_{\text{rem}}}$ deep in-the-money, and derives European Put prices via **Put–Call Parity** ($P = C - S + K e^{-rT}$).
* **Off-Grid Spot Interpolation:** Linearly blends adjacent grid nodes so arbitrary user Spot prices resolve smoothly without staircase error.
* **Cross-Platform Execution:** Runs precompiled `solver.exe` on Windows and auto-compiles `solver.c` via `gcc` on Linux/Streamlit Cloud.

---

## 📊 Validation & Stress-Test Summary

Tested against the exact analytical Black–Scholes formula and the **Zerodha Black–Scholes Calculator** ($S = 8400$, $K = 8600$, $30\text{ days}$, $\sigma = 18\%$, $r = 7\%$):

| Metric / Regime | C Explicit FDM | Exact Black–Scholes | Accuracy / Note |
| :--- | :---: | :---: | :--- |
| **Call Premium (INR)** | `109.4238` | `109.3806` | **99.96%** (Excellent) |
| **Put Premium (INR)** | `260.0864` | `260.0433` | **99.98%** (Excellent) |
| **Call Delta ($\Delta$)** | `0.3750` | `0.3750` | **Exact** |
| **Option Gamma ($\Gamma$)** | `0.000874` | `0.000875` | **Excellent** |
| **Daily Theta ($\Theta$)** | `-3.3212` | `-3.3204` | **Excellent** |
| *Edge Case: 1-Day ATM* | `30.48` | `32.77` | `-6.99%` (coarse $dS$ near kink) |
| *Edge Case: 1% Vol / 7% Rate* | `38.52` | `48.97` | `-21.34%` (convection-dominated) |

---

## 🚀 Getting Started

### 🌐 Live Web App
Launch directly in your browser without installing anything:  
👉 **[https://black-scholes-kffhsssc6ufsbriacw22gt.streamlit.app/](https://black-scholes-kffhsssc6ufsbriacw22gt.streamlit.app/)**

---

### 💻 Run Locally (Windows / Linux / Mac)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Shivamaswal006/Black-Scholes.git
   cd Black-Scholes
   ```

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Compile the C solver (or run `Start_App.bat` on Windows):**
   ```bash
   gcc solver.c -O2 -o solver.exe -lm   # Windows (MinGW)
   gcc solver.c -O2 -o solver -lm       # Linux / macOS
   ```

4. **Launch the interactive studio:**
   ```bash
   streamlit run app.py
   ```
   *(On Windows, you can simply double-click `Start_App.bat`.)*

---

## 📂 Repository Structure

```text
├── solver.c               # Core C99 Black-Scholes Explicit FDM solver
├── app.py                 # Streamlit + Plotly interactive frontend & referee
├── Start_App.bat          # 1-click Windows launcher (Light Theme)
├── requirements.txt       # Python dependencies
├── packages.txt           # System GCC dependency for Streamlit Cloud
└── .streamlit/
    └── config.toml        # Clean light-mode UI theme configuration
```

---

## ⚠️ Known Limitations & Future Scope

- [ ] **Uniform Grid Resolution:** Very short expiries (`1 day`) smear the strike kink unless $M$ is increased or a non-uniform $\sinh$ grid is used.
- [ ] **Crank–Nicolson Implicit Solver:** Replace explicit stepping with a tridiagonal Thomas solver for $\mathcal{O}(dt^2 + dS^2)$ unconditional stability.
- [ ] **American Options & Dividends:** Add $(r - q)$ drift and early-exercise payoff clamping at each backward step.

---

<div align="center">
<sub>Built by <strong>Shivam Aswal</strong> (BTech Mathematics &amp; Computing, UPES) for the <em>Programming in C</em> course project.</sub>
<br/><br/>
<sub><strong>Disclaimer:</strong> This is an open-source educational project built for learning numerical PDE methods in C and quantitative finance modeling. Not intended as financial or trading advice.</sub>
</div>
