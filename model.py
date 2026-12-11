"""Walk-forward logistic model: P(index closes >= X% below today's close at some point in the next H months).

Features are month-end values, each a trailing 10-year z-score (min 3 years). At month t the model is fit
only on rows whose label was fully known by t (row s needs prices up to s+H), so every reported
probability is out-of-sample. The last row is "now".
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from . import fetch as f

# interleaved S&P / Nasdaq so the page's two-column figure grid puts one index per column
# Nasdaq thresholds are scaled by its volatility relative to the S&P (26% vs 18% a year since 1985), so both
# indices are asked about an equally rare fall: 7/14/28% vs 5/10/20%. Fixed constant, set 2026-12-07.
NDX_VOL_SCALE = 1.4
TARGETS = [(idx, name, h, round(thr * s, 2)) for h, thr in [(1, 0.05), (3, 0.10), (12, 0.20)]
           for idx, name, s in [("^GSPC", "S&P 500", 1.0), ("^NDX", "Nasdaq-100", NDX_VOL_SCALE)]]
OOS_START = "2003-01-31"
FEATURE_NAMES = {"curve_10y3m": "10Y−3M curve", "curve_10y2y": "10Y−2Y curve", "dgs2_12m": "2Y yield, 1-yr change",
                 "baa_spread": "Baa−10Y spread", "ebp": "Excess bond premium", "nfci": "Chicago Fed NFCI",
                 "claims_6m": "Jobless claims, 6-mo change", "sahm": "Sahm rule", "vix": "VIX",
                 "trend": "Index vs 200-day avg", "rvol": "Index 3-mo realized vol",
                 "real_ffr": "Real fed funds rate", "fed_path": "Priced Fed path (2Y − fed funds)"}


def inputs():
    d = {k: f.fred(k) for k in ["T10Y3M", "T10Y2Y", "DGS2", "BAA10Y", "NFCI", "ICSA", "SAHMREALTIME",
                                    "DFF", "CPILFESL"]}
    d["ebp"] = f.ebp()
    d["px"] = f.yahoo(["^GSPC", "^NDX", "^VIX"])
    empty = [t for t in d["px"] if d["px"][t].dropna().empty]
    if empty:
        raise RuntimeError(f"no price data for {empty}; the model cannot run")
    return d


def z10(s):
    r = s.rolling(120, min_periods=36)
    return (s - r.mean()) / r.std()


def features(inp, idx, asof=None):
    cut = (lambda s: s[:asof]) if asof is not None else (lambda s: s)
    m = lambda s: cut(s).dropna().resample("ME").last()
    lag1 = lambda s: m(s).shift(1, freq="ME")  # monthly releases land early the next month
    c = cut(inp["px"][idx]).dropna()
    cpi = lag1(inp["CPILFESL"]).pct_change(12, fill_method=None) * 100
    X = pd.DataFrame({
        "curve_10y3m": m(inp["T10Y3M"]),
        "curve_10y2y": m(inp["T10Y2Y"]),
        "dgs2_12m": m(inp["DGS2"]).diff(12),
        "baa_spread": m(inp["BAA10Y"]),
        "ebp": lag1(inp["ebp"]),
        "nfci": m(inp["NFCI"]),
        "claims_6m": np.log(m(inp["ICSA"].rolling(4).mean())).diff(6),
        "sahm": lag1(inp["SAHMREALTIME"]),
        "vix": m(inp["px"]["^VIX"]),
        "trend": (c / c.rolling(200).mean() - 1).resample("ME").last(),
        "rvol": (np.log(c).diff().rolling(63).std() * np.sqrt(252)).resample("ME").last(),
        "real_ffr": m(inp["DFF"]) - cpi,  # policy stance; core CPI alone lowered Brier skill, so it enters only here
        "fed_path": m(inp["DGS2"]) - m(inp["DFF"]),  # forward guidance as priced daily; the dot plot starts 2012
    })
    X = X[X.index >= "1986-01-31"].ffill(limit=2)
    return X.apply(z10)


def target(c, h, thr):
    c = c.dropna()
    out = {}
    for d in c.resample("ME").last().index:
        end = d + pd.offsets.MonthEnd(h)
        if end > c.index[-1]:
            out[d] = np.nan
            continue
        p0 = c[:d].iloc[-1]
        out[d] = float(c[(c.index > d) & (c.index <= end)].min() / p0 - 1 <= -thr)
    return pd.Series(out)


def check_no_lookahead(inp, idx):
    full = features(inp, idx)
    for d in ["2008-06-30", "2019-12-31", "2022-03-31"]:
        part = features(inp, idx, asof=d)
        assert np.allclose(full.loc[d], part.loc[d], equal_nan=True), f"feature look-ahead at {d}"


def walk(X, y, h):
    p, base = {}, {}
    for t in X.index[X.index >= OOS_START]:
        if X.loc[t].isna().any():
            continue
        tr = (X.index <= t - pd.offsets.MonthEnd(h)) & y.reindex(X.index).notna().values & X.notna().all(axis=1).values
        assert X.index[tr].max() + pd.offsets.MonthEnd(h) <= t
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(X[tr], y.reindex(X.index)[tr])
        p[t] = lr.predict_proba(X.loc[[t]])[0, 1]
        base[t] = y.reindex(X.index)[tr].mean()
    drivers = pd.Series(lr.coef_[0] * X.loc[t].values, index=X.columns).sort_values()
    return pd.Series(p), pd.Series(base), drivers


def run():
    inp = inputs()
    out = []
    for idx, name, h, thr in TARGETS:
        check_no_lookahead(inp, idx)
        X, y = features(inp, idx), target(inp["px"][idx], h, thr)
        p, base, drivers = walk(X, y, h)
        known = y.reindex(p.index).notna()
        yk, pk, bk = y.reindex(p.index)[known], p[known], base[known]
        brier, brier0 = ((pk - yk) ** 2).mean(), ((bk - yk) ** 2).mean()
        out.append(dict(idx=idx, name=name, h=h, thr=thr, p_now=p.iloc[-1], base_now=base.iloc[-1], asof=p.index[-1],
                        auc=roc_auc_score(yk, pk), brier=brier, bss=1 - brier / brier0, n=int(known.sum()),
                        p=p, base=base, y=y, drivers=drivers))
    return out


if __name__ == "__main__":
    for r in run():
        print(f"{r['name']} >= {r['thr']:.0%} in {r['h']}m: now {r['p_now']:.1%} (base {r['base_now']:.1%}) | "
              f"OOS AUC {r['auc']:.2f}, Brier skill {r['bss']:+.2f}, n={r['n']}")
        print("   before 2007-10, 2008-08, 2020-01, 2021-12:",
              ", ".join(f"{r['p'].get(pd.Timestamp(d), np.nan):.0%}" for d in ["2007-10-31", "2008-08-31", "2020-01-31", "2021-12-31"]))
