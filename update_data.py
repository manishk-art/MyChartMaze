import io
import json
import os
from datetime import datetime
import numpy as np
import pandas as pd
import requests
import yfinance as yf


def get_nse_universe():
    """Dynamically fetches NSE index constituents from Wikipedia (never blocked) + custom_tickers.json."""
    symbols = set()

    # 1. Load user's custom tickers added from the website
    if os.path.exists("custom_tickers.json"):
        try:
            with open("custom_tickers.json", "r") as f:
                for s in json.load(f):
                    clean = str(s).strip().upper()
                    if clean:
                        symbols.add(clean if clean.endswith(".NS") else f"{clean}.NS")
        except Exception as e:
            print(f"Note reading custom_tickers.json: {e}")

    # 2. Fetch live Nifty 50 & Nifty Next 50 (Top 100 NSE bluechips) from Wikipedia
    wiki_base = "https://en.wikipedia.org/wiki/"
    wiki_urls = [
        wiki_base + "NIFTY_50",
        wiki_base + "NIFTY_Next_50"
    ]
    headers = {"User-Agent": "MyChartMazeBot/1.0"}
    for url in wiki_urls:
        try:
            res = requests.get(url, headers=headers, timeout=15)
            tables = pd.read_html(io.StringIO(res.text))
            for tbl in tables:
                cols = [str(c).lower() for c in tbl.columns]
                if "symbol" in cols:
                    sym_col = tbl.columns[cols.index("symbol")]
                    for s in tbl[sym_col].dropna():
                        clean = str(s).strip().upper().replace(".NS", "")
                        if clean.isalnum() or "-" in clean or "&" in clean:
                            symbols.add(f"{clean}.NS")
        except Exception as e:
            print(f"Wiki fetch note for {url}: {e}")

    print(f"Dynamically loaded {len(symbols)} stocks.")
    return sorted(list(symbols))


NSE_STOCKS = get_nse_universe()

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
    print(f"Downloading NSE data for {len(NSE_STOCKS)} stocks...")
    nifty = yf.download("^NSEI", period="2y", progress=False)
    if isinstance(nifty.columns, pd.MultiIndex):
        nifty.columns = nifty.columns.get_level_values(0)
    nifty = nifty.dropna()
    nifty_ret_3m = (nifty["Close"].iloc[-1] / nifty["Close"].iloc[-63] - 1) * 100

    data = yf.download(NSE_STOCKS, period="1y", group_by="ticker", progress=False)
    results = []
    above_20, above_50, above_200, valid_count = 0, 0, 0, 0

    for ticker in NSE_STOCKS:
        try:
            df = data[ticker].dropna()
            if len(df) < 65:
                continue
            valid_count += 1

            close = float(df["Close"].iloc[-1])
            prev_close = float(df["Close"].iloc[-2])
            pct_change = ((close - prev_close) / prev_close) * 100

            ema10 = float(df["Close"].ewm(span=10, adjust=False).mean().iloc[-1])
            ema20 = float(df["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
            ema50 = float(df["Close"].ewm(span=50, adjust=False).mean().iloc[-1])
            sma200 = float(df["Close"].rolling(200).mean().iloc[-1]) if len(df) >= 200 else ema50

            if close > ema20:
                above_20 += 1
            if close > ema50:
                above_50 += 1
            if close > sma200:
                above_200 += 1

            vol = float(df["Volume"].iloc[-1])
            avg_vol20 = float(df["Volume"].rolling(20).mean().iloc[-1])
            rel_vol = round(vol / avg_vol20, 2) if avg_vol20 > 0 else 0.0

            high_52w = float(df["High"].rolling(252, min_periods=1).max().iloc[-1])
            dist_52w = round(((close - high_52w) / high_52w) * 100, 2)
            range_5d = ((float(df["High"].iloc[-5:].max()) - float(df["Low"].iloc[-5:].min())) / close) * 100

            stock_ret_3m = (close / float(df["Close"].iloc[-63]) - 1) * 100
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
                "close": round(close, 2),
                "change_pct": round(pct_change, 2),
                "ema10": round(ema10, 2),
                "ema20": round(ema20, 2),
                "ema50": round(ema50, 2),
                "sma200": round(sma200, 2),
                "rel_vol": rel_vol,
                "dist_52w_pct": dist_52w,
                "rs_vs_nifty": rs_score,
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

    # Sector Rotation metrics (Weekly Double-Smoothed JdK RRG for smooth clockwise arcs)
    sector_rrg = []
    nifty_weekly = nifty["Close"].resample("W-FRI").last().dropna()

    for name, sym in SECTORS.items():
        try:
            sdf = yf.download(sym, period="2y", progress=False)
            if isinstance(sdf.columns, pd.MultiIndex):
                sdf.columns = sdf.columns.get_level_values(0)
            sdf = sdf.dropna()
            sec_weekly = sdf["Close"].resample("W-FRI").last().dropna()

            common_idx = sec_weekly.index.intersection(nifty_weekly.index)
            sec_w = sec_weekly.loc[common_idx]
            nif_w = nifty_weekly.loc[common_idx]
            if len(sec_w) < 30:
                continue

            # 1. Normalized Relative Strength Line
            rs_line = (sec_w / nif_w) * 100

            # 2. Double-smoothed RS-Ratio (Trend)
            rs_ratio_raw = (rs_line / rs_line.rolling(12).mean()) * 100
            rs_ratio_smooth = rs_ratio_raw.ewm(span=6, adjust=False).mean()

            # 3. Double-smoothed RS-Momentum (Rate of change of RS-Ratio)
            rs_mom_raw = (rs_ratio_smooth / rs_ratio_smooth.shift(4)) * 100
            rs_mom_smooth = rs_mom_raw.ewm(span=5, adjust=False).mean()

            # Sample last 6 weekly points for smooth, rounded rotation tails
            tail = []
            for offset in [-6, -5, -4, -3, -2, -1]:
                r_val = float(rs_ratio_smooth.iloc[offset])
                m_val = float(rs_mom_smooth.iloc[offset])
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

    return results, breadth, sector_rrg


def fetch_ipos():
    """Fetches live, upcoming, and recent Indian IPOs from cloud-friendly public sources."""
    print("Fetching Indian IPO data...")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "application/json, text/html, */*"
    }
    ipos = []

    # Source 1: InvestorGain Live IPO & GMP Report (HTML table)
    try:
        ig_url = "https://www.investorgain.com/report/ipo-gmp-live/331/"
        res = requests.get(ig_url, headers=headers, timeout=15)
        if res.status_code == 200:
            tables = pd.read_html(io.StringIO(res.text))
            for tbl in tables:
                cols = [str(c).lower() for c in tbl.columns]
                if any("ipo" in c or "name" in c for c in cols):
                    name_col = next(c for c in tbl.columns if "ipo" in str(c).lower() or "name" in str(c).lower())
                    price_col = next((c for c in tbl.columns if "price" in str(c).lower()), None)
                    gmp_col = next((c for c in tbl.columns if "gmp" in str(c).lower()), None)
                    open_col = next((c for c in tbl.columns if "open" in str(c).lower()), None)
                    close_col = next((c for c in tbl.columns if "close" in str(c).lower()), None)
                    sub_col = next((c for c in tbl.columns if "sub" in str(c).lower()), None)

                    for _, row in tbl.head(20).iterrows():
                        comp = str(row[name_col]).strip()
                        if not comp or comp.lower() == "nan":
                            continue
                        price = str(row[price_col]).strip() if price_col else "-"
                        gmp = str(row[gmp_col]).strip() if gmp_col else "-"
                        open_dt = str(row[open_col]).strip() if open_col else "-"
                        close_dt = str(row[close_col]).strip() if close_col else "-"
                        sub_val = str(row[sub_col]).strip() if sub_col else gmp

                        ipos.append({
                            "company": comp,
                            "symbol": "".join(ch for ch in comp.split().upper() if ch.isalnum())[:12],
                            "status": "Open / Upcoming",
                            "open_date": open_dt if open_dt != "nan" else "-",
                            "close_date": close_dt if close_dt != "nan" else "-",
                            "price_band": price if price != "nan" else "TBA",
                            "subscription_times": sub_val if sub_val != "nan" else "-"
                        })
                    if ipos:
                        print(f"Loaded {len(ipos)} Indian IPOs from InvestorGain.")
                        return ipos
    except Exception as e:
        print(f"IPO source 1 note: {e}")

    # Source 2: Chittorgarh WebNew JSON Feed
    try:
        cg_url = "https://chittorgarh.com"
        res = requests.get(cg_url, headers=headers, timeout=15)
        if res.status_code == 200:
            rows = res.json().get("reportTableData", [])
            for r in rows[:20]:
                comp = str(r.get("Company", "")).replace("<a ", "").split(">")[-1].replace("</a", "").strip()
                if not comp:
                    continue
                ipos.append({
                    "company": comp,
                    "symbol": "".join(ch for ch in comp.split().upper() if ch.isalnum())[:12],
                    "status": "Active / Recent",
                    "open_date": str(r.get("Opening Date", "-")),
                    "close_date": str(r.get("Closing Date", "-")),
                    "price_band": str(r.get("Issue Price (Rs.)", "TBA")),
                    "subscription_times": str(r.get("Issue Amount (Rs.cr.)", "-"))
                })
            if ipos:
                print(f"Loaded {len(ipos)} Indian IPOs from Chittorgarh API.")
                return ipos
    except Exception as e:
        print(f"IPO source 2 note: {e}")

    return ipos


def update_single_stock(symbol):
    """Fast-path: scans only 1 stock and merges it into existing market_data.json."""
    clean = symbol.strip().upper().replace(".NS", "")
    ticker = f"{clean}.NS"
    print(f"Fast single-stock scan for {ticker}...")

    nifty = yf.download("^NSEI", period="1y", progress=False)
    if isinstance(nifty.columns, pd.MultiIndex):
        nifty.columns = nifty.columns.get_level_values(0)
    nifty = nifty.dropna()
    nifty_ret_3m = (nifty["Close"].iloc[-1] / nifty["Close"].iloc[-63] - 1) * 100

    df = yf.download(ticker, period="1y", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    if len(df) < 65:
        print(f"Insufficient data for {ticker}")
        return

    close = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2])
    pct_change = ((close - prev_close) / prev_close) * 100
    ema10 = float(df["Close"].ewm(span=10, adjust=False).mean().iloc[-1])
    ema20 = float(df["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(df["Close"].ewm(span=50, adjust=False).mean().iloc[-1])
    sma200 = float(df["Close"].rolling(200).mean().iloc[-1]) if len(df) >= 200 else ema50

    vol = float(df["Volume"].iloc[-1])
    avg_vol20 = float(df["Volume"].rolling(20).mean().iloc[-1])
    rel_vol = round(vol / avg_vol20, 2) if avg_vol20 > 0 else 0.0

    high_52w = float(df["High"].rolling(252, min_periods=1).max().iloc[-1])
    dist_52w = round(((close - high_52w) / high_52w) * 100, 2)
    range_5d = ((float(df["High"].iloc[-5:].max()) - float(df["Low"].iloc[-5:].min())) / close) * 100
    stock_ret_3m = (close / float(df["Close"].iloc[-63]) - 1) * 100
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

    new_entry = {
        "symbol": clean,
        "close": round(close, 2),
        "change_pct": round(pct_change, 2),
        "ema10": round(ema10, 2),
        "ema20": round(ema20, 2),
        "ema50": round(ema50, 2),
        "sma200": round(sma200, 2),
        "rel_vol": rel_vol,
        "dist_52w_pct": dist_52w,
        "rs_vs_nifty": rs_score,
        "setups": setups
    }

    existing = {"market_breadth": {}, "sector_rrg": [], "stocks": [], "ipos": []}
    if os.path.exists("market_data.json"):
        with open("market_data.json", "r") as f:
            existing = json.load(f)

    stocks = [s for s in existing.get("stocks", []) if s.get("symbol") != clean]
    stocks.append(new_entry)
    stocks.sort(key=lambda x: x["symbol"])

    existing["stocks"] = stocks
    existing["last_updated"] = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    if "total_scanned" in existing.get("market_breadth", {}):
        existing["market_breadth"]["total_scanned"] = len(stocks)

    with open("market_data.json", "w") as f:
        json.dump(existing, f, indent=2)
    print(f"Merged {clean} into market_data.json in fast mode!")


if __name__ == "__main__":
    target = (os.environ.get("TARGET_TICKER") or "").strip()
    if target:
        update_single_stock(target)
    else:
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
        print(f"Saved market_data.json with {len(stocks)} stocks and {len(sectors)} sectors!")
