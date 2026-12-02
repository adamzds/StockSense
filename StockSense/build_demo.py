import json, re, pathlib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

HERE = pathlib.Path(__file__).resolve().parent
FEATS = ["revenue_growth", "net_margin", "op_margin", "gross_margin", "debt_to_assets", "roe", "eps_growth", "earnings_yield", "momentum_6m"]
CHIPS = ["AAPL", "MSFT", "GOOGL", "META", "TSLA", "JPM", "KO", "INTC", "NFLX", "WMT"]
EXCLUDE = {"NVDA", "AMZN"}
OVERRIDE = {"WMT": "Consumer Staples", "COST": "Consumer Staples"}
PRETTY = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "AMZN": "Amazon", "TSLA": "Tesla", "GOOGL": "Alphabet", "META": "Meta",
          "JPM": "JPMorgan Chase", "KO": "Coca-Cola", "INTC": "Intel", "ORCL": "Oracle", "CSCO": "Cisco", "IBM": "IBM", "ADBE": "Adobe",
          "CRM": "Salesforce", "QCOM": "Qualcomm", "AMD": "AMD", "NFLX": "Netflix", "WMT": "Walmart", "COST": "Costco", "HD": "Home Depot",
          "NKE": "Nike", "MCD": "McDonald's", "SBUX": "Starbucks", "PEP": "PepsiCo", "PG": "Procter & Gamble", "JNJ": "Johnson & Johnson",
          "PFE": "Pfizer", "MRK": "Merck", "UNH": "UnitedHealth", "XOM": "Exxon Mobil", "CVX": "Chevron", "BA": "Boeing"}


def sector_of(t, sic):
    if t in OVERRIDE:
        return OVERRIDE[t]
    s = int(sic.get(t, {}).get("sic") or 0)
    if 1300 <= s <= 1399 or 2900 <= s <= 2999: return "Energy"
    if 2830 <= s <= 2836 or 3840 <= s <= 3851 or 8000 <= s <= 8099 or s == 6324: return "Health Care"
    if 3570 <= s <= 3579 or 3600 <= s <= 3699 or 7370 <= s <= 7379 or 3820 <= s <= 3829: return "Technology"
    if 4800 <= s <= 4899 or 2700 <= s <= 2799 or 7800 <= s <= 7849: return "Communication"
    if 4900 <= s <= 4999: return "Utilities"
    if 6500 <= s <= 6599 or s == 6798: return "Real Estate"
    if 6000 <= s <= 6799: return "Financials"
    if 2000 <= s <= 2199 or 2840 <= s <= 2844 or 5400 <= s <= 5499 or 5140 <= s <= 5149 or 5910 <= s <= 5912: return "Consumer Staples"
    if 3711 <= s <= 3716 or 5000 <= s <= 5999 or 7000 <= s <= 7299 or 2300 <= s <= 2399 or s == 3021: return "Consumer Discretionary"
    if 1000 <= s <= 1499 or 2600 <= s <= 2699 or 2800 <= s <= 2899 or 3300 <= s <= 3399: return "Materials"
    if 3400 <= s <= 3599 or 3720 <= s <= 3769 or 3810 <= s <= 3812 or 4000 <= s <= 4799 or 7380 <= s <= 7389 or 8700 <= s <= 8799: return "Industrials"
    return "Other"


def reasons_of(text):
    out = []
    for part in str(text).split(" | "):
        m = re.search(r"\[([\d,\s]*)\]\s*$", part)
        cite = [int(x) for x in re.findall(r"\d+", m.group(1))] if m else []
        out.append({"text": re.sub(r"\s*\[[\d,\s]*\]\s*$", "", part).strip(), "cite": cite})
    return [r for r in out if r["text"]]


def since(px, filed):
    s = px.dropna()
    a = s[s.index >= filed]
    return (float(s.iloc[-1] / a.iloc[0] - 1), int((s.index[-1] - a.index[0]).days)) if len(a) else (None, None)


ratios = pd.read_csv(HERE / "stocksense_ratios_big.csv", parse_dates=["filed", "fiscal_end"])
train = pd.read_csv(HERE / "stocksense_train_big.csv", parse_dates=["filed", "fiscal_end"])
labels = pd.read_csv(HERE / "stocksense_eval_labels_big.csv", parse_dates=["filed"])
full = pd.read_csv(HERE / "stocksense_full_system_big.csv")
results = pd.read_csv(HERE / "stocksense_results_big.csv", index_col=0)
passages = json.loads((HERE / "stocksense_passages_big.json").read_text())
sic = json.loads((HERE / "sic_codes.json").read_text())
prices = pd.read_csv(HERE / "prices_today.csv", index_col=0, parse_dates=True)

model = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42)
model.fit(train[FEATS], train.beat_market)
ratios["xgb_prob"] = model.predict_proba(ratios[FEATS])[:, 1]
saved = HERE / "stocksense_xgb_probs_big.csv"
if saved.exists():
    sv = pd.read_csv(saved).rename(columns={"xgb_prob": "saved_prob"})
    ratios = ratios.merge(sv, on=["ticker", "fiscal_year"], how="left")
    print(f"XGBoost scores: {ratios.saved_prob.notna().sum()} from the saved run, {ratios.saved_prob.isna().sum()} recomputed")
    ratios["xgb_prob"] = ratios.saved_prob.fillna(ratios.xgb_prob)
fs = pd.read_csv(HERE / "stocksense_full_system_big.csv")
for i, r in ratios.iterrows():
    if "saved_prob" in ratios and pd.isna(r.get("saved_prob")):
        txt = fs[(fs.ticker == r.ticker) & (fs.fiscal_year == r.fiscal_year)].reasons.astype(str).str.cat()
        m = re.search(r"(\d+)% probab|probability \((\d+)%\)|probability of (\d+)%", txt)
        if m:
            ratios.at[i, "xgb_prob"] = int(next(g for g in m.groups() if g)) / 100

df = ratios.merge(labels[["ticker", "fiscal_year", "cik", "sp500_12m"]], on=["ticker", "fiscal_year"]).merge(full[["ticker", "fiscal_year", "rating", "reasons"]], on=["ticker", "fiscal_year"])
as_of = prices.index.max()

companies = {}
for t, g in df.sort_values("fiscal_year").groupby("ticker", sort=False):
    cik = int(g.cik.iloc[0])
    name = json.loads((HERE / "facts" / f"{cik}.json").read_text())["entityName"].replace("\xa0", " ")
    years = []
    for r in g.itertuples():
        s_now, days = since(prices[t], r.filed) if t in prices else (None, None)
        m_now, _ = since(prices["SPY"], r.filed)
        years.append({"fiscal_year": int(r.fiscal_year), "filed": str(r.filed.date()), "rating": r.rating, "xgb_prob": round(float(r.xgb_prob), 3),
                      "reasons": reasons_of(r.reasons), "passages": passages.get(f"{t}_{r.fiscal_year}", []),
                      "stock_ret": round(float(r.stock_12m), 4), "sp500_ret": round(float(r.sp500_12m), 4), "horizon_days": 365,
                      "beat_market": bool(r.beat_market),
                      "now": None if s_now is None else {"stock": round(s_now, 4), "sp500": round(m_now, 4), "days": days},
                      "ratios": {f: (None if pd.isna(getattr(r, f)) else round(float(getattr(r, f)), 4)) for f in FEATS}})
    companies[t] = {"ticker": t, "name": PRETTY.get(t, name), "legal": name, "sector": sector_of(t, sic),
                    "industry": sic.get(t, {}).get("desc", "").title(), "years": years}

companies = {t: companies[t] for t in CHIPS + sorted(set(companies) - set(CHIPS)) if t in companies and t not in EXCLUDE}
acc = lambda n: float(results.loc[n, "accuracy on calls"])
meta = {"as_of": str(as_of.date()), "model": "gemini-3.5-flash-lite", "chips": [t for t in CHIPS if t in companies],
        "score": {"stocksense": acc("StockSense (full)"), "baseline": acc("Always Attractive"), "xgb": acc("XGBoost alone"),
                  "gemini": acc("Gemini alone"), "ablation": acc("Ablation: no 10-K passages"), "cases": len(df)}}
data = json.dumps({"meta": meta, "companies": companies})
(HERE / "demo_data.json").write_text(data)
html = (HERE / "demo_template.html").read_text().replace("__DATA__", data)
(HERE / "StockSense_Demo.html").write_text(html)
print(f"StockSense_Demo.html written: {len(companies)} companies, {len(df)} 10-Ks, prices up to {meta['as_of']}")
