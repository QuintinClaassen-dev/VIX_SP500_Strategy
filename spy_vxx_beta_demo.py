
"""
SPY–VXX Hedge Ratio & Long–Long Portfolio Demo
-----------------------------------------------
What this does:
1) Downloads daily data for SPY (equity proxy) and VXX (volatility-futures ETN) from Yahoo Finance.
2) Computes daily log returns and estimates beta: r_VXX = alpha + beta * r_SPY + epsilon
3) Derives a futures-style hedge ratio for ES–VX using current ES and VX inputs.
4) Computes a 60-day rolling beta for adaptiveness.
5) Simulates long–long portfolios (mild and convex) and plots.
6) Exports key results to CSV in ./outputs/

Notes & caveats:
- VXX underwent ETN changes (VXX to VXXB then back to VXX). To avoid symbol-change issues,
  the default start date is 2019-01-01.
- VXX is NOT the VIX index; it holds and rolls VIX futures with carry/decay effects.
- This is an educational example; not investment advice.

Requirements:
pip install yfinance statsmodels matplotlib pandas numpy
"""

import os
import math
import numpy as np
import pandas as pd
import yfinance as yf
import statsmodels.api as sm
import matplotlib.pyplot as plt
from datetime import datetime

# ------------------------- User-configurable params ------------------------- #

START_DATE = "2019-01-01"   # Avoids VXX symbol-change era
END_DATE   = None           # None = today

# Futures-style parameters (only used to translate beta -> ES:VX contract ratio)
ES_MULT = 50        # ES multiplier ($ per index point)
VX_MULT = 1000      # VX multiplier ($ per VIX point)
ES_LEVEL = 5500.0   # <-- update to current ES price if desired
VX_PRICE = 15.0     # <-- update to current front-month VX price if desired

# Rolling window (trading days) for adaptive beta
ROLL_WINDOW = 60

# Portfolio overlays by $ weights (SPY/VXX). These are LONG–LONG overlays.
# Example: 0.90 SPY, 0.10 VXX = mild convex overlay; 0.70 / 0.30 = stronger convex overlay.
PORTFOLIOS = {
    "Mild (90% SPY, 10% VXX)": (0.90, 0.10),
    "Convex (70% SPY, 30% VXX)": (0.70, 0.30),
}

# Output directory
OUTDIR = "outputs"

# --------------------------- Helper / Utilities ---------------------------- #

def log_returns(series: pd.Series) -> pd.Series:
    return np.log(series / series.shift(1))

def download_prices(ticker: str, start: str, end: str | None) -> pd.Series:
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        raise RuntimeError(f"No data returned for {ticker}. Check ticker or internet connection.")
    px = df["Close"].rename(ticker)
    return px

def ols_beta(y: pd.Series, x: pd.Series) -> tuple[float, float, float]:
    """Return (alpha, beta, r2) from OLS of y on x, dropping NaNs."""
    tmp = pd.concat([y, x], axis=1).dropna()
    X = sm.add_constant(tmp.iloc[:,1])
    model = sm.OLS(tmp.iloc[:,0], X).fit()
    alpha = model.params.iloc[0]
    beta  = model.params.iloc[1]
    r2    = model.rsquared
    return alpha, beta, r2

def rolling_beta(y: pd.Series, x: pd.Series, window: int) -> pd.Series:
    return y.rolling(window).cov(x) / x.rolling(window).var()

def ensure_outdir(path: str):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

# ------------------------------- Main Logic -------------------------------- #

def main():
    ensure_outdir(OUTDIR)
    print("Downloading SPY and VXX...")
    spy = download_prices("SPY", START_DATE, END_DATE)
    vxx = download_prices("VXX", START_DATE, END_DATE)

    data = pd.concat([spy, vxx], axis=1).dropna()
    data.columns = ["SPY", "VXX"]

    # Compute log returns
    data["r_SPY"] = log_returns(data["SPY"])
    data["r_VXX"] = log_returns(data["VXX"])
    data = data.dropna()

    # OLS beta of VXX on SPY
    alpha, beta, r2 = ols_beta(data["r_VXX"], data["r_SPY"])

    # Correlation and vol stats
    corr = data["r_SPY"].corr(data["r_VXX"])
    sigma_S = data["r_SPY"].std()
    sigma_V = data["r_VXX"].std()
    beta_theoretical = corr * (sigma_V / sigma_S)

    # ES:VX hedge ratio (contracts per ES) using futures multipliers
    # h = - (ES_MULT * ES_LEVEL) / (VX_MULT * VX_PRICE * beta)
    # Note beta is typically negative; the minus sign yields a positive count.
    h = - (ES_MULT * ES_LEVEL) / (VX_MULT * VX_PRICE * beta)

    # Rolling (adaptive) beta
    data["beta_rolling"] = rolling_beta(data["r_VXX"], data["r_SPY"], ROLL_WINDOW)

    # Simulate long–long portfolios
    for name, (w_spy, w_vxx) in PORTFOLIOS.items():
        rp = w_spy * data["r_SPY"] + w_vxx * data["r_VXX"]
        data[f"ret_{name}"] = rp
        data[f"cum_{name}"] = (1.0 + rp).cumprod()

    # Export results
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = os.path.join(OUTDIR, f"spy_vxx_results_{ts}.csv")
    data.to_csv(out_csv, index=True)
    print(f"Saved timeseries + rolling beta + portfolios to {out_csv}")

    # ------------------------------ Plots ---------------------------------- #
    # 1) Price chart
    plt.figure()
    (data[["SPY","VXX"]]).plot()
    plt.title("SPY & VXX (Adj Close)")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"chart_prices_{ts}.png"))
    plt.close()

    # 2) Rolling beta chart
    plt.figure()
    data["beta_rolling"].plot()
    plt.title(f"Rolling {ROLL_WINDOW}-Day Beta: r_VXX on r_SPY")
    plt.xlabel("Date")
    plt.ylabel("Beta")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"chart_rolling_beta_{ts}.png"))
    plt.close()

    # 3) Cumulative portfolio charts (one per portfolio as separate plots)
    for name in PORTFOLIOS.keys():
        plt.figure()
        data[f"cum_{name}"].plot()
        plt.title(f"Cumulative Return: {name}")
        plt.xlabel("Date")
        plt.ylabel("Growth of $1")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTDIR, f"chart_cum_{name.replace(' ', '_').replace('%','pct')}_{ts}.png"))
        plt.close()

    # --------------------------- Console Summary --------------------------- #
    print("\n==== Summary (sample window) ====")
    print(f"Sample: {data.index.min().date()} → {data.index.max().date()}")
    print(f"Corr(SPY, VXX): {corr:.3f}")
    print(f"σ_SPY (daily):  {sigma_S:.4f}")
    print(f"σ_VXX (daily):  {sigma_V:.4f}")
    print(f"OLS beta (VXX on SPY): {beta:.2f}")
    print(f"Theoretical beta (ρ*σV/σS): {beta_theoretical:.2f}")
    print(f"R^2: {r2:.3f}")
    print("\n-- Futures-style Hedge Ratio (contracts per ES) --")
    print(f"Inputs: ES={ES_LEVEL}, VX={VX_PRICE}, ES_MULT={ES_MULT}, VX_MULT={VX_MULT}")
    print(f"Implied ES:VX ratio (for a *hedge*): {h:.2f} VX per 1 ES")
    print("\n-- Long–Long Portfolio Results (ending values) --")
    for name in PORTFOLIOS.keys():
        end_val = data[f"cum_{name}"].iloc[-1]
        print(f"{name}: {end_val:.3f}x since start")

    # Also save a small text summary
    summary_txt = os.path.join(OUTDIR, f"summary_{ts}.txt")
    with open(summary_txt, "w") as f:
        f.write("SPY–VXX Hedge Ratio & Long–Long Portfolio Demo\n")
        f.write("==============================================\n\n")
        f.write(f"Sample: {data.index.min().date()} → {data.index.max().date()}\n")
        f.write(f"Corr(SPY, VXX): {corr:.3f}\n")
        f.write(f"σ_SPY (daily):  {sigma_S:.4f}\n")
        f.write(f"σ_VXX (daily):  {sigma_V:.4f}\n")
        f.write(f"OLS beta (VXX on SPY): {beta:.2f}\n")
        f.write(f"Theoretical beta (ρ*σV/σS): {beta_theoretical:.2f}\n")
        f.write(f"R^2: {r2:.3f}\n\n")
        f.write("-- Futures-style Hedge Ratio (contracts per ES) --\n")
        f.write(f"Inputs: ES={ES_LEVEL}, VX={VX_PRICE}, ES_MULT={ES_MULT}, VX_MULT={VX_MULT}\n")
        f.write(f"Implied ES:VX ratio (for a hedge): {h:.2f} VX per 1 ES\n\n")
        for name in PORTFOLIOS.keys():
            end_val = data[f"cum_{name}"].iloc[-1]
            f.write(f"{name}: {end_val:.3f}x since start\n")
    print(f"Saved summary to {summary_txt}")

if __name__ == "__main__":
    main()
