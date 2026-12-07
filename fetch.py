"""Public-data fetchers for the Sentinel dashboard. Every source is free and needs no key.

Each fetch is cached to sentinel/cache/<name>.parquet for MAX_AGE_H so reruns are fast and polite.
"""
import io
import os
import pathlib
import time

import pandas as pd
import requests
import yfinance as yf

CACHE = pathlib.Path(__file__).parent / "cache"
MAX_AGE_H = 12
HDR = {"User-Agent": "sentinel-dashboard/0.1"}


def _get(url, **kw):
    r = requests.get(url, headers=HDR, timeout=60, **kw)
    r.raise_for_status()
    return r


def cached(name, fn):
    CACHE.mkdir(exist_ok=True)
    p = CACHE / f"{name.replace('^', '_').replace('=', '_')}.parquet"
    if p.exists() and time.time() - p.stat().st_mtime < MAX_AGE_H * 3600:
        df = pd.read_parquet(p)
    else:
        df = pd.DataFrame(fn())
        df.columns = [str(c) for c in df.columns]
        df.to_parquet(p)
    return df.squeeze(axis=1) if df.shape[1] == 1 else df


def fred(sid):
    def f():
        if key := os.environ.get("FRED_API_KEY"):  # the keyless CSV endpoint hangs from cloud CI hosts
            obs = _get("https://api.stlouisfed.org/fred/series/observations",
                       params={"series_id": sid, "api_key": key, "file_type": "json"}).json()["observations"]
            s = pd.Series({pd.Timestamp(o["date"]): o["value"] for o in obs})
            return pd.to_numeric(s, errors="coerce").dropna().rename(sid)
        df = pd.read_csv(io.StringIO(_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}").text),
                         index_col=0, parse_dates=True, na_values=".")
        return df.iloc[:, 0].dropna().rename(sid)
    return cached(f"fred_{sid}", f)


def yahoo(tickers):
    """Daily closes, adjusted, from 1985 (or each ticker's first day)."""
    def f():
        # threads=False: parallel downloads collide on yfinance's sqlite tz cache ("database is locked")
        # and come back as silently empty columns
        get = lambda t: yf.download(t, start="1985-01-01", auto_adjust=True, progress=False, threads=False)["Close"]
        d = get(tickers)
        for t in [t for t in tickers if d[t].isna().all()]:  # one retry; still empty = a failed gauge
            d[t] = get(t).squeeze()
        return d.dropna(how="all")
    return cached("yahoo_" + "_".join(tickers), f)


def ebp():
    """Gilchrist-Zakrajsek excess bond premium, monthly, Federal Reserve Board."""
    def f():
        df = pd.read_csv(io.StringIO(_get("https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv").text),
                         index_col="date", parse_dates=True)
        return df["ebp"]
    return cached("ebp", f)


def ofr(mnemonic):
    """OFR Short-term Funding Monitor series."""
    def f():
        rows = _get("https://data.financialresearch.gov/v1/series/timeseries", params={"mnemonic": mnemonic}).json()
        s = pd.Series({pd.Timestamp(d): v for d, v in rows}, name=mnemonic, dtype=float)
        return s.dropna()
    return cached(f"ofr_{mnemonic}", f)


def srf():
    """NY Fed repo operations (Standing Repo Facility): total accepted per day, $bn."""
    def f():
        end = pd.Timestamp.today().strftime("%Y-%m-%d")
        ops = _get("https://markets.newyorkfed.org/api/rp/results/search.json",
                   params={"startDate": "2021-07-28", "endDate": end}).json()["repo"]["operations"]
        ops = [o for o in ops if o["operationType"] == "Repo"]  # drop reverse repo ops
        s = pd.Series([o.get("totalAmtAccepted", 0) / 1e9 for o in ops],
                      index=pd.to_datetime([o["operationDate"] for o in ops]), name="srf")
        return s.groupby(level=0).sum().sort_index()
    return cached("srf", f)


def cot_asset_mgr(code):
    """CFTC Traders in Financial Futures: asset-manager net long as % of open interest, weekly."""
    def f():
        rows = _get("https://publicreporting.cftc.gov/resource/gpe5-46if.json", params={
            "$select": "report_date_as_yyyy_mm_dd,asset_mgr_positions_long,asset_mgr_positions_short,open_interest_all",
            "$where": f"cftc_contract_market_code='{code}'", "$order": "report_date_as_yyyy_mm_dd", "$limit": 50000}).json()
        df = pd.DataFrame(rows)
        df.index = pd.to_datetime(df.pop("report_date_as_yyyy_mm_dd"))
        df = df.astype(float)
        return (100 * (df.asset_mgr_positions_long - df.asset_mgr_positions_short) / df.open_interest_all).rename(code)
    return cached(f"cot_{code}", f)


def kalshi_recession():
    """Latest Kalshi 'US recession' market (crowd-implied probability). Not cached: a point-in-time quote."""
    mk = _get("https://api.elections.kalshi.com/trade-api/v2/markets",
              params={"series_ticker": "KXRECSSNBER", "status": "open"}).json()["markets"]
    # the soonest market still >90 days from close: the current-year one is nearly resolved by Q4
    soon = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=90)).isoformat()
    m = sorted((m for m in mk if m["close_time"] > soon), key=lambda m: m["close_time"])[0]
    bid, ask = float(m.get("yes_bid_dollars") or 0), float(m.get("yes_ask_dollars") or 0)
    p = (bid + ask) / 2 if bid and ask else float(m["last_price_dollars"])
    return {"p": p, "title": m.get("title") or m["event_ticker"], "close": m["close_time"][:10]}
