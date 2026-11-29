import io
import json
from datetime import datetime
import numpy as np
import pandas as pd
import requests
import yfinance as yf

def get_nifty200_symbols():
    """Fetches official Nifty 200 constituents from NSE India, with fallback."""
    url = "https://nseindia.com"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        res = requests.get(url, headers=headers, timeout=15)
        if res.status_code == 200:
            df = pd.read_csv(io.StringIO(res.text))
            symbols = [f"{s.strip()}.NS" for s in df["Symbol"].dropna().unique()]
            if len(symbols) >= 150:
                print(f"Loaded {len(symbols)} Nifty 200 stocks from NSE.")
                return symbols
    except Exception as e:
        print(f"Fallback triggered for Nifty 200 list: {e}")

    # Reliable fallback list if NSE archive temporarily blocks request
    return [
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
        "BHARTIARTL.NS", "SBIN.NS", "LICI.NS", "ITC.NS", "HINDUNILVR.NS",
        "LT.NS", "BAJFINANCE.NS", "HCLTECH.NS", "MARUTI.NS", "SUNPHARMA.NS",
        "TATAMOTORS.NS", "ADANIENT.NS", "KOTAKBANK.NS", "TITAN.NS", "ONGC.NS",
        "NTPC.NS", "AXISBANK.NS", "ADANIPORTS.NS", "ULTRACEMCO.NS", "COALINDIA.NS",
        "BAJAJFINSV.NS", "M&M.NS", "POWERGRID.NS", "HAL.NS", "BEL.NS",
        "TRENT.NS", "ZOMATO.NS", "VBL.NS", "DLF.NS", "SIEMENS.NS",
        "ABB.NS", "INDIGO.NS", "PIDILITIND.NS", "DIVISLAB.NS", "CIPLA.NS",
        "DRREDDY.NS", "EICHERMOT.NS", "APOLLOHOSP.NS", "TATAPOWER.NS", "TVSMOTOR.NS",
        "CHOLAFIN.NS", "BANKBARODA.NS", "PNB.NS", "RECLTD.NS", "PFC.NS"
    ]

NSE_STOCKS = get_nifty200_symbols()


SECTORS = {
    "Nifty Auto": "^CNXAUTO",
    "Nifty IT": "^CNXIT",
    "Nifty Bank": "^NSEBANK",
    "Nifty PSU Bank": "^CNXPSUBANK",
    "Nifty Private Bank": "NIFTY_PVT_BANK.NS",
    "Nifty Financial Services": "NIFTY_FIN_SERVICE.NS",
    "Nifty Pharma": "^CNXPHARMA",
    "Nifty Healthcare": "NIFTY_HEALTHCARE.NS",
    "Nifty Metal": "^CNXMETAL",
    "Nifty FMCG": "^CNXFMCG",
    "Nifty Energy": "^CNXENERGY",
    "Nifty Realty": "^CNXREALTY",
    "Nifty Media": "^CNXMEDIA",
    "Nifty Infra": "^CNXINFRA",
    "Nifty Commodities": "^CNXCMDT",
    "Nifty Consumption": "^CNXCONSUM",
    "Nifty PSE": "^CNXPSE",
    "Nifty Midcap 100": "NIFTY_MIDCAP_100.NS",
    "Nifty Smallcap 100": "^CNXSC"
}

def run_screener():
    print("Downloading NSE data...")
    nifty = yf.download("^NSEI", period="1y", progress=False)
    if isinstance(nifty.columns, pd.MultiIndex):
        nifty.columns = nifty.columns.get_level_values(0)
    nifty_ret_3m = (nifty["Close"].iloc[-1] / nifty["Close"].iloc[-63] - 1) * 100

    data = yf.download(NSE_STOCKS, period="1y", group_by="ticker", progress=False)
    results = []
    above_20, above_50, above_200, valid_count = 0, 0, 0, 0

    for ticker in NSE_STOCKS:
        try:
            df = data[ticker].dropna()
            if len(df) < 200:
                continue
            valid_count += 1

            close = df["Close"].iloc[-1]
            prev_close = df["Close"].iloc[-2]
            pct_change = ((close - prev_close) / prev_close) * 100

            ema10 = df["Close"].ewm(span=10, adjust=False).mean().iloc[-1]
            ema20 = df["Close"].ewm(span=20, adjust=False).mean().iloc[-1]
            ema50 = df["Close"].ewm(span=50, adjust=False).mean().iloc[-1]
            sma200 = df["Close"].rolling(200).mean().iloc[-1]

            if close > ema20: above_20 += 1
            if close > ema50: above_50 += 1
            if close > sma200: above_200 += 1

            vol = df["Volume"].iloc[-1]
            avg_vol20 = df["Volume"].rolling(20).mean().iloc[-1]
            rel_vol = round(vol / avg_vol20, 2) if avg_vol20 > 0 else 0

            # Tightness (5-day range %) & 52-week high proximity
            high_52w = df["High"].rolling(252, min_periods=1).max().iloc[-1]
            dist_52w = round(((close - high_52w) / high_52w) * 100, 2)
            range_5d = ((df["High"].iloc[-5:].max() - df["Low"].iloc[-5:].min()) / close) * 100

            # Relative Strength vs Nifty (3-month)
            stock_ret_3m = (close / df["Close"].iloc[-63] - 1) * 100
            rs_score = round(stock_ret_3m - nifty_ret_3m, 2)

            setups = []
            if close > ema20 > ema50 > sma200:
                setups.append("Stage 2 Uptrend")
            if range_5d < 4.5 and close > ema20:
                setups.append("Tight Setup")
            if rel_vol > 1.8 and pct_change > 2.0:
                setups.append("Volume Breakout")
            if dist_52w > -5.0:
                setups.append("Near 52W High")

            results.append({
                "symbol": ticker.replace(".NS", ""),
                "close": round(float(close), 2),
                "change_pct": round(float(pct_change), 2),
                "ema10": round(float(ema10), 2),
                "ema20": round(float(ema20), 2),
                "ema50": round(float(ema50), 2),
                "sma200": round(float(sma200), 2),
                "rel_vol": float(rel_vol),
                "dist_52w_pct": float(dist_52w),
                "rs_vs_nifty": float(rs_score),
                "setups": setups
            })
        except Exception as e:
            print(f"Skipping {ticker}: {e}")

    breadth = {
        "total_scanned": valid_count,
        "above_20ema_pct": round((above_20 / valid_count) * 100, 1) if valid_count else 0,
        "above_50ema_pct": round((above_50 / valid_count) * 100, 1) if valid_count else 0,
        "above_200sma_pct": round((above_200 / valid_count) * 100, 1) if valid_count else 0,
    }

    # Sector Rotation metrics (RS-Ratio & Momentum approximation)
    # Sector Rotation metrics (JdK RS-Ratio & Momentum with 5-point trailing tails)
    sector_rrg = []
    for name, sym in SECTORS.items():
        try:
            sdf = yf.download(sym, period="1y", progress=False)
            if isinstance(sdf.columns, pd.MultiIndex):
                sdf.columns = sdf.columns.get_level_values(0)
            sdf = sdf.dropna()
            common_idx = sdf.index.intersection(nifty.index)
            sdf = sdf.loc[common_idx]
            ndf = nifty.loc[common_idx]
            if len(sdf) < 70:
                continue

            rs_line = (sdf["Close"] / ndf["Close"]) * 100
            rs_ratio_series = (rs_line / rs_line.rolling(50).mean()) * 100
            rs_mom_series = (rs_ratio_series / rs_ratio_series.shift(10)) * 100

            # Sample 5 points spaced 5 trading days apart for smooth trailing tails
            tail = []
            for offset in [-20, -15, -10, -5, -1]:
                r_val = float(rs_ratio_series.iloc[offset])
                m_val = float(rs_mom_series.iloc[offset])
                if not (np.isnan(r_val) or np.isnan(m_val)):
                    tail.append({
                        "x": round(r_val, 2),
                        "y": round(m_val, 2)
                    })

            if not tail:
                continue

            rs_ratio = tail[-1]["x"]
            rs_mom = tail[-1]["y"]
            quadrant = (
                "Leading" if rs_ratio >= 100 and rs_mom >= 100 else
                "Weakening" if rs_ratio >= 100 and rs_mom < 100 else
                "Lagging" if rs_ratio < 100 and rs_mom < 100 else
                "Improving"
            )
            sector_rrg.append({
                "sector": name.replace("Nifty ", ""),
                "rs_ratio": rs_ratio,
                "rs_momentum": rs_mom,
                "quadrant": quadrant,
                "tail": tail
            })
        except Exception as e:
            print(f"Skipping sector {name}: {e}")

if __name__ == "__main__":
    stocks, breadth, sectors = run_screener()
    ipos = fetch_ipos()

    output = {
        "last_updated": datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "market_breadth": breadth,
        "sector_rrg": sectors,
        "stocks": stocks,
        "ipos": ipos
    }

    with open("market_data.json", "w") as f:
        json.dump(output, f, indent=2)
    print("Saved market_data.json successfully!")
