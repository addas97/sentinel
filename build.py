"""Build the Sentinel dashboard: python3 -m sentinel.build  ->  sentinel/out/index.html"""
import html
import json
import pathlib

import numpy as np
import pandas as pd

from . import fetch as f
from . import model

HERE = pathlib.Path(__file__).parent
MIN_SKILL = 0.03  # Brier skill a model needs to be called useful; just above 0 is noise
Y = ["^GSPC", "^NDX", "^VIX", "^VIX3M", "^VVIX", "^SKEW", "^MOVE", "HYG", "IEF", "KRE", "SPY", "RSP", "HG=F", "GC=F", "DX-Y.NYB"]


def align(a, b):
    return b.reindex(a.index, method="ffill")


def pct_chg(s, n=12):
    return s.pct_change(n) * 100


def yr_change(s):
    return (s - s.reindex(s.index - pd.Timedelta(days=365), method="ffill").values).dropna()


def dot_next_year():
    """Median dot for the end of next year, dated at the latest projection release (FEDTARMD is indexed by target year)."""
    s = f.fred("FEDTARMD")
    return pd.Series([s[s.index.year == pd.Timestamp.today().year + 1].iloc[0]], index=[f.fred("FEDTARMDLR").index[-1]])


# (group, label, series fn, decimals, unit, stress direction: +1 high is bad, -1 low is bad, 0 context only, note)
def gauges(y):
    F = f.fred
    iorb = F("IORB")
    sofr = F("SOFR")
    walcl = F("WALCL")
    gcf = f.ofr("REPO-GCF_AR_OO-P")
    L, R, C, G, M, P = "Funding & liquidity", "Rates & curve", "Credit", "Labor, inflation & growth", "Market internals", "Positioning"
    return [
        (L, "SOFR − IORB", lambda: ((sofr - align(sofr, iorb)) * 100).dropna(), 0, " bp", 1, "Repo pressure; spiked Sept 2019"),
        (L, "GCF repo − IORB", lambda: ((gcf - align(gcf, iorb)) * 100).dropna(), 0, " bp", 1, "OFR general-collateral repo"),
        (L, "Standing repo facility take-up", lambda: f.srf().round(1), 1, " $bn", 1, "NY Fed; banks borrowing from the Fed"),
        (L, "Bank reserves", lambda: F("WRESBAL") / 1e6, 2, " $tn", -1, "Scarce reserves → repo stress"),
        (L, "Net liquidity", lambda: (walcl / 1e6 - align(walcl, F("WTREGEN")) / 1e6 - align(walcl, F("RRPONTSYD")) / 1e3).dropna(), 2, " $tn", -1, "Fed assets − Treasury cash − reverse repo"),
        (L, "Overnight reverse repo", lambda: F("RRPONTSYD"), 0, " $bn", 0, "Cash buffer, now mostly drained"),
        (R, "Fed funds rate", lambda: F("DFF"), 2, "%", 0, "Effective rate"),
        (R, "Priced Fed path", lambda: (F("DGS2") - align(F("DGS2"), F("DFF"))).dropna(), 2, " pp", 0, "2Y − fed funds; below 0 = cuts priced"),
        (R, "FOMC median dot, next year-end", dot_next_year, 2, "%", 0, "Dot plot; FRED keeps only the latest one"),
        (R, "FOMC median dot, longer run", lambda: F("FEDTARMDLR"), 2, "%", 0, "The Fed's neutral-rate estimate"),
        (R, "2-year Treasury", lambda: F("DGS2"), 2, "%", 0, "Tracks the expected Fed path"),
        (R, "2-year, 1-year change", lambda: yr_change(F("DGS2")), 2, " pp", 1, "Fast hikes preceded 2000, 2007, 2022"),
        (R, "10Y − 3M curve", lambda: F("T10Y3M"), 2, " pp", -1, "Inversion, then re-steepening, marks late cycle"),
        (R, "10Y − 2Y curve", lambda: F("T10Y2Y"), 2, " pp", -1, ""),
        (R, "Real 10-year yield", lambda: F("DFII10"), 2, "%", 1, "Discount-rate pressure on equity multiples"),
        (R, "10-year term premium", lambda: F("THREEFYTP10"), 2, " pp", 1, "Kim-Wright model"),
        (R, "MOVE bond volatility", lambda: y["^MOVE"].dropna(), 0, "", 1, ""),
        (C, "High-yield spread (OAS)", lambda: F("BAMLH0A0HYM2"), 2, " pp", 1, "FRED keeps only ~3 yrs"),
        (C, "CCC spread (OAS)", lambda: F("BAMLH0A3HYC"), 2, " pp", 1, "FRED keeps only ~3 yrs"),
        (C, "Investment-grade spread (OAS)", lambda: F("BAMLC0A0CM"), 2, " pp", 1, "FRED keeps only ~3 yrs"),
        (C, "Baa − 10Y spread", lambda: F("BAA10Y"), 2, " pp", 1, "Long-history credit proxy, in the model"),
        (C, "Excess bond premium", lambda: f.ebp(), 2, "", 1, "Gilchrist-Zakrajšek; credit risk appetite"),
        (C, "Chicago Fed NFCI", lambda: F("NFCI"), 2, "", 1, "Above 0 = tighter than average"),
        (C, "St. Louis Fed stress index", lambda: F("STLFSI4"), 2, "", 1, ""),
        (C, "Banks tightening C&I loans", lambda: F("DRTSCILM"), 1, "%", 1, "Senior loan officer survey, net %"),
        (C, "HYG / IEF", lambda: (y["HYG"] / y["IEF"]).dropna(), 3, "", -1, "Junk bonds vs Treasuries, daily"),
        (C, "Regional banks vs S&P (KRE/SPY)", lambda: (y["KRE"] / y["SPY"]).dropna(), 3, "", -1, "Collapsed in March 2023"),
        (G, "Initial claims, 4-wk avg", lambda: F("ICSA").rolling(4).mean().dropna() / 1e3, 0, "k", 1, ""),
        (G, "Continuing claims", lambda: F("CCSA") / 1e6, 2, "m", 1, "Rising = harder to find work"),
        (G, "Sahm rule", lambda: F("SAHMREALTIME"), 2, " pp", 1, "0.50+ has marked every recession since 1970"),
        (G, "Unemployment rate", lambda: F("UNRATE"), 1, "%", 1, ""),
        (G, "Payrolls, 3-mo avg change", lambda: F("PAYEMS").diff().rolling(3).mean().dropna(), 0, "k", -1, ""),
        (G, "Temp-help jobs, 6-mo change", lambda: pct_chg(F("TEMPHELPS"), 6).dropna(), 1, "%", -1, "Firms cut temps first"),
        (G, "Job openings", lambda: F("JTSJOL") / 1e3, 1, "m", -1, "JOLTS"),
        (G, "Quits rate", lambda: F("JTSQUR"), 1, "%", -1, "Worker confidence"),
        (G, "Core CPI, y/y", lambda: pct_chg(F("CPILFESL")).dropna(), 1, "%", 1, "Sticky inflation limits Fed easing"),
        (G, "Core PCE, y/y", lambda: pct_chg(F("PCEPILFE")).dropna(), 1, "%", 1, "The Fed's target measure"),
        (G, "5y5y forward inflation", lambda: F("T5YIFR"), 2, "%", 0, "Long-run expectations"),
        (G, "Chicago Fed activity, 3-mo", lambda: F("CFNAIMA3"), 2, "", -1, "Below −0.70 signals recession"),
        (G, "GDPNow", lambda: F("GDPNOW"), 1, "%", -1, "Atlanta Fed nowcast"),
        (G, "Recession probability", lambda: F("RECPROUSM156N"), 1, "%", 1, "Chauvet-Piger smoothed"),
        (M, "VIX", lambda: y["^VIX"].dropna(), 1, "", 1, ""),
        (M, "VIX / VIX3M", lambda: (y["^VIX"] / y["^VIX3M"]).dropna(), 2, "", 1, "Above 1 = near-term panic"),
        (M, "VVIX", lambda: y["^VVIX"].dropna(), 0, "", 1, "Volatility of VIX"),
        (M, "SKEW", lambda: y["^SKEW"].dropna(), 0, "", 0, "Tail-hedge demand; noisy"),
        (M, "S&P 500 vs 200-day avg", lambda: (lambda c: (c / c.rolling(200).mean() - 1) * 100)(y["^GSPC"].dropna()).dropna(), 1, "%", -1, ""),
        (M, "Nasdaq-100 vs 200-day avg", lambda: (lambda c: (c / c.rolling(200).mean() - 1) * 100)(y["^NDX"].dropna()).dropna(), 1, "%", -1, ""),
        (M, "S&P 500 3-mo realized vol", lambda: (np.log(y["^GSPC"].dropna()).diff().rolling(63).std() * np.sqrt(252) * 100).dropna(), 1, "%", 1, ""),
        (M, "Equal vs cap weight (RSP/SPY)", lambda: (y["RSP"] / y["SPY"]).dropna(), 3, "", -1, "Falling = narrow market"),
        (M, "Copper / gold", lambda: (y["HG=F"] / y["GC=F"] * 1000).dropna(), 2, "", -1, "Growth vs fear"),
        (M, "Dollar index", lambda: y["DX-Y.NYB"].dropna(), 1, "", 1, "Strong dollar tightens global conditions"),
        (M, "Nasdaq-100 / S&P 500", lambda: (y["^NDX"] / y["^GSPC"]).dropna(), 2, "", 0, "Tech leadership"),
        (P, "Asset managers net long S&P futures", lambda: f.cot_asset_mgr("13874A"), 1, "% OI", 1, "CFTC, weekly; crowding"),
        (P, "Asset managers net long Nasdaq futures", lambda: f.cot_asset_mgr("209742"), 1, "% OI", 1, "CFTC, weekly; crowding"),
    ]


def esc(x):
    return html.escape(str(x), quote=True)


def spark(s):
    s = s[s.index >= s.index[-1] - pd.Timedelta(days=3 * 365)]
    s = s.resample("W").last().dropna() if len(s) > 160 else s
    lo, hi = s.min(), s.max()
    if hi == lo or len(s) < 2:
        return ""
    pts = " ".join(f"{100 * i / (len(s) - 1):.1f},{22 - 20 * (v - lo) / (hi - lo):.1f}" for i, v in enumerate(s))
    return f'<svg viewBox="0 0 100 24" preserveAspectRatio="none" aria-hidden="true"><polyline points="{pts}"/></svg>'


def gauge_row(label, s, dec, unit, d, note):
    s = s.astype(float).dropna()
    last, when = s.iloc[-1], s.index[-1]
    prev = s[s.index <= when - pd.Timedelta(days=30)]
    chg = last - prev.iloc[-1] if len(prev) else np.nan
    pct = 100 * ((s < last).mean() + 0.5 * (s == last).mean())
    stress = None if d == 0 else (pct if d > 0 else 100 - pct)
    cls = "" if stress is None else "hot" if stress >= 80 else "warm" if stress >= 60 else ""
    meter = ('<span class="na">Context only</span>' if stress is None else
             f'<span class="m {cls}"><i style="width:{stress:.0f}%"></i></span><b class="pv">{stress:.0f}</b>')
    fmt = lambda v: f"{v:,.{dec}f}"
    ch = "" if np.isnan(chg) else ("+" if chg > 0 else "") + fmt(chg)
    return stress, (f'<tr><td><span class="nm">{esc(label)}</span><small>{esc(note)}</small></td>'
                    f'<td class="n"><span class="nw">{esc(fmt(last) + unit)}</span></td><td class="n">{esc(ch)}</td>'
                    f'<td class="n"><span class="nw">{esc(when.strftime("%b %-d, %Y"))}</span></td>'
                    f'<td class="mt">{meter}</td><td class="sp">{spark(s)}</td></tr>')


def main():
    res = model.run()
    y = f.yahoo(Y)
    groups, failed = {}, []
    for g, label, fn, dec, unit, d, note in gauges(y):
        try:
            groups.setdefault(g, []).append(gauge_row(label, fn(), dec, unit, d, note))
        except Exception as e:  # one dead source must not blank the page; it is listed in the footer
            failed.append(f"{label}: {type(e).__name__}")
            print("FAILED", label, repr(e))
    try:
        k = f.kalshi_recession()
    except Exception as e:
        k = None
        failed.append(f"Kalshi: {type(e).__name__}")

    stress_by_group = {g: np.mean([s for s, _ in rows if s is not None]) for g, rows in groups.items()}
    overall = np.mean([s for rows in groups.values() for s, _ in rows if s is not None])

    # only models that beat the base rate out of sample are shown; if none do, show all rather than a blank page
    shown = [r for r in res if r["bss"] >= MIN_SKILL] or res
    hidden = [f'{r["name"]} {r["h"]}-month' for r in res if r not in shown]
    main_t = next((r for r in shown if r["idx"] == "^GSPC" and r["h"] == 12), shown[0])
    rel = "below" if main_t["p_now"] < main_t["base_now"] else "above"
    span = "a year" if main_t["h"] == 12 else f'{main_t["h"]} month{"s" if main_t["h"] > 1 else ""}'
    title = (f"{main_t['p_now']:.0%} chance of a {main_t['thr']:.0%} {main_t['name']} fall within {span}, "
             f"{rel} the {main_t['base_now']:.0%} base rate")

    figs = "".join(
        f'<div class="fg{"" if r["bss"] >= MIN_SKILL else " weak"}"><div class="fl">{esc(r["name"])} falls {r["thr"]:.0%}+ within {r["h"]} month{"s" if r["h"] > 1 else ""}</div>'
        f'<div class="fv">{r["p_now"]:.0%}</div><div class="fs">Base rate {r["base_now"]:.0%} · AUC {r["auc"]:.2f} · Brier skill {r["bss"]:+.3f}</div>'
        f'<div class="fs v">{"Beats the base rate out of sample" if r["bss"] >= MIN_SKILL else "No out-of-sample skill: treat as noise"}</div></div>'
        for r in shown)
    dmax = main_t["drivers"].abs().max()
    drivers = "".join(
        f'<div class="dr"><span>{esc(model.FEATURE_NAMES[n])}</span><span class="db"><i class="{"up" if v > 0 else "dn"}" '
        f'style="width:{50 * abs(v) / dmax:.1f}%"></i></span><b>{v:+.2f}</b></div>'
        for n, v in main_t["drivers"].iloc[::-1].items())
    stress_row = "".join(f'<div class="gs"><span>{esc(g)}</span><b>{v:.0f}</b></div>' for g, v in stress_by_group.items())
    kal = "" if k is None else f'<div class="gs k"><span>Kalshi: {esc(k["title"])}</span><b>{k["p"]:.0%}</b></div>'
    tables = "".join(
        f'<section class="band grp"><h2>{esc(g)} <span>Average stress {stress_by_group[g]:.0f}</span></h2><div class="scroll"><table class="stack">'
        '<thead><tr><th>Indicator</th><th class="n">Latest</th><th class="n">1-mo change</th><th class="n">As of</th>'
        '<th>Stress percentile</th><th>3 years</th></tr></thead><tbody>' + "".join(r for _, r in rows) + "</tbody></table></div></section>"
        for g, rows in groups.items())
    data = {"default": next(i for i, r in enumerate(shown) if r is main_t), "targets": [
        {"label": f'{r["name"]} −{r["thr"]:.0%} in {r["h"]} mo', "d": [t.strftime("%Y-%m") for t in r["p"].index],
         "p": [round(v, 4) for v in r["p"]], "b": [round(v, 4) for v in r["base"]],
         "y": [None if pd.isna(v) else int(v) for v in r["y"].reindex(r["p"].index)]} for r in shown]}
    good = [f'{r["name"]} {r["h"]}-month' for r in res if r["bss"] >= MIN_SKILL]
    skill = (f"Of the {len(res)} models tested, <b>{len(good)} beat{'s' if len(good) == 1 else ''} a naive base rate out of sample"
             f"{': ' + esc(', '.join(good)) if good else ''}</b>."
             + (f" Hidden because they did no better than guessing: {esc(', '.join(hidden))}." if hidden else ""))
    page = (HERE / "template.html").read_text()
    for key, val in {"TITLE": esc(title), "OVERALL": f"{overall:.0f}", "FIGS": figs, "DRIVERS": drivers,
                     "STRESS": stress_row + kal, "SKILL": skill, "TABLES": tables,
                     "UPDATED": esc(pd.Timestamp.now(tz="UTC").strftime("%b %-d, %Y %H:%M UTC")),
                     "FAILED": esc("; ".join(failed) or "none"),
                     "DATA": json.dumps(data).replace("</", "<\\/")}.items():
        page = page.replace("{{" + key + "}}", val)
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    (out / "index.html").write_text(page)
    print(title, f"| overall stress {overall:.0f} | failed: {failed or 'none'}")


if __name__ == "__main__":
    main()
