StockSense - final version (big dataset)
Abderrahmane Benmira & Adam Zaida - ESIN UIR

Notebook: AI_PROJECT_NOTEBOOK_big.ipynb (OFFLINE = True)
Test set: 99 cases = 34 companies x FY2020-2022. Training: 457 rows, FY2015-2018.

Results (accuracy on calls, Neutral = abstain)
  Always Attractive (baseline)   49.5%  (99 calls)
  XGBoost alone                  51.6%  (93)
  Gemini alone                   43.8%  (73)
  StockSense full                54.7%  (75)
  Ablation (no 10-K passages)    51.4%  (70)
  Attractive picks vs S&P 500: +8.3 pts avg | must-abstain cases: 4/4 | invalid citations: 0

Everything is saved here, so the notebook runs with no Yahoo or EDGAR download:
  facts/          EDGAR company facts (130 companies)
  tenk/           10-K text files (98 of 99; PG 2020 failed at SEC)
  prices_*.csv    Yahoo prices
  stocksense_*_big.csv / .json   ratios, labels, training rows, passages, results
  .gemini_cache/  every Gemini answer (re-running gives the same answers, no API cost)
  docs/           project brief, charter, overview, handover guide

To run: open the notebook in VS Code, Run All. Paste the Gemini key when asked (answers come from the cache).

Demo (live)
  In the VS Code terminal, inside this folder:  python stocksense_demo_server.py
  Paste the Gemini key, the browser opens at http://127.0.0.1:8765
  Gemini is called live (25 s budget); if it fails, the saved answer from the backtest is shown and labelled as such.
Demo (backup, no internet): double-click StockSense_Demo.html

Files
  stocksense_demo_server.py   live demo server (Python standard library + google-genai)
  demo_prompts.json           the exact Gemini prompt and saved answer for each 10-K
  build_demo.py               rebuilds StockSense_Demo.html from the saved results
  demo_template.html          page design; demo_data.json the data it shows
  prices_today.csv            prices up to 2026-12-01 for the "since then" line
  stocksense_xgb_probs_big.csv   XGBoost scores from the saved run
