[README.md](https://github.com/user-attachments/files/35770223/README.md)
# StockSense

**Rate a US stock from its annual report (10-K), and prove every reason with a quote from the filing.**

> AI course project at ESIN, UIR by **Abderrahmane Benmira** and **Adam Zaida**.
> Educational project, **not investment advice**.

<p align="center">
  <img src="screenshots/2_nvda_fy2022_result.jpg" alt="StockSense demo page" width="780">
</p>

| 54.7% | 49.5% | 99 | 0 |
|:---:|:---:|:---:|:---:|
| StockSense accuracy on the calls it makes | Baseline: always say "Attractive" | 10-Ks tested (FY2020-2022) | Citations pointing to passages that do not exist |

---

## Table of contents

1. [The problem and the idea](#1-the-problem-and-the-idea)
2. [How it works: the 5-step pipeline](#2-how-it-works-the-5-step-pipeline)
3. [No cheating with the future](#3-no-cheating-with-the-future)
4. [The steps in detail](#4-the-steps-in-detail)
5. [How we test it](#5-how-we-test-it)
6. [Results](#6-results)
7. [What we learned](#7-what-we-learned)
8. [The live demo](#8-the-live-demo)
9. [Repository map](#9-repository-map)
10. [Run it yourself](#10-run-it-yourself)
11. [Limitations and next steps](#11-limitations-and-next-steps)

---

## 1. The problem and the idea

Before investing, many people rely on social media or chatbots that sound confident but cite nothing. The real evidence is in the company's **10-K**, the annual report filed with the US market regulator (the SEC). It runs about 100 pages and almost nobody reads it.

**StockSense reads the 10-K and gives one of three ratings:**

| Rating | Meaning |
|---|---|
| **Attractive** | We expect the stock to beat the S&P 500 over the next 12 months |
| **Risky** | We expect it to do worse than the S&P 500 |
| **Neutral** | Not enough evidence, so the system **abstains** instead of guessing |

Every reason behind a rating **cites the 10-K passage it comes from**, so a reader can check it. And we do not just claim it works: we **backtest** it on 99 real reports.

---

## 2. How it works: the 5-step pipeline

Only **one** step calls a language model. The other four are classic, testable code. Each step reads a file and writes a file, so every step can be checked on its own and the whole notebook can re-run offline.

```mermaid
flowchart LR
    A[("SEC EDGAR<br/>financial data<br/>+ 10-K text")] --> S1
    P[("Yahoo Finance<br/>prices + SPY")] --> S1

    S1["<b>1. Ratios</b><br/>pandas<br/>9 numbers per report"]
    S2["<b>2. Score</b><br/>XGBoost<br/>P(beats S&P 500)"]
    S3["<b>3. Evidence</b><br/>BM25 + embeddings<br/>5 passages from the 10-K"]
    S4["<b>4. Rating</b><br/>Gemini (the only LLM)<br/>rating + cited reasons"]
    S5["<b>5. Check</b><br/>backtest vs S&P 500<br/>right or wrong?"]

    S1 --> S2 --> S4
    A --> S3 --> S4
    S4 --> S5

    S4 --> R{{"Attractive<br/>Neutral<br/>Risky"}}

    classDef llm fill:#fde68a,stroke:#b45309,color:#000;
    classDef ml fill:#dbeafe,stroke:#1d4ed8,color:#000;
    classDef plain fill:#f3f4f6,stroke:#6b7280,color:#000;
    class S4 llm
    class S2,S3 ml
    class S1,S5 plain
```

| # | Step | Tool | Input | Output |
|---|---|---|---|---|
| 1 | **Ratios** | pandas, SEC EDGAR | 10-K financial data | 9 comparable numbers |
| 2 | **Score** | XGBoost | the 9 ratios | probability of beating the S&P 500 |
| 3 | **Evidence** | BM25 + sentence embeddings | 10-K text | 5 relevant passages (3 risks, 2 outlook) |
| 4 | **Rating** | Gemini (`gemini-3.5-flash-lite`) | ratios + score + passages | rating + 2-3 reasons with citations |
| 5 | **Check** | yfinance, SPY | rating + filing date | did the stock really beat the market? |

> The original charter also planned a news-sentiment step (FinBERT). It was **not built**, and the report says so openly.

---

## 3. No cheating with the future

A backtest is only honest if the system cannot see what happened after the report. We enforce this in four ways:

```mermaid
timeline
    title What the system may see, for one 10-K
    section Training period
        FY2015 to FY2018 : XGBoost learns from 457 company-years (117 companies)
    section Test period
        FY2020 to FY2022 : 99 reports, never seen during training
    section For each test report
        Filing day : Only data filed on or before this day is used
        Next 12 months : Hidden. Used only at the end to check the rating
```

1. **As-of-filing data.** Ratios use only numbers filed on or before the report's date, so later corrections cannot leak in.
2. **Train before test.** Training stops at FY2018, so no training outcome overlaps the test years.
3. **Anonymised text.** The company name is removed from the passages and the prompt, because Gemini may remember what happened later. We **measure** this leak instead of ignoring it: Gemini recognised the hidden company in 10 of 99 cases.
4. **Test set fixed first.** Companies and years were chosen before building the system.

---

## 4. The steps in detail

### Step 1: Ratios

Nine numbers that make companies comparable:

| Ratio | In plain words |
|---|---|
| Revenue growth | Sales this year vs last year |
| Gross / operating / net margin | Profit left from each $1 of sales |
| Liabilities / assets | How indebted the company is |
| Return on equity (ROE) | Profit compared with shareholders' money |
| EPS growth | Profit per share, this year vs last |
| Earnings yield | Profit per share / share price (high means "cheap") |
| Momentum 6m | Share-price move over the previous 6 months |

Fixes we made along the way: annual figures only (periods over 300 days), gross profit = revenue minus cost of revenue when missing, earnings yield instead of P/E (P/E breaks on losses), and EPS rescaled for stock splits.

### Step 2: XGBoost score

XGBoost builds **200 small decision trees one after another**, each correcting the mistakes of the previous ones (gradient boosting). Together they output a probability, for example "62% chance of beating the S&P 500".

```mermaid
flowchart LR
    X["9 ratios"] --> M["XGBoost<br/>200 trees, depth 3<br/>learning rate 0.05"]
    M --> Pr["probability p"]
    Pr -->|"55% or more"| Att["Attractive"]
    Pr -->|"between 45% and 55%"| Neu["Neutral<br/>(abstain)"]
    Pr -->|"45% or less"| Ris["Risky"]
```

Settings against overfitting: depth 3, learning rate 0.05, each tree sees 80% of rows and features, `random_state=42`.

### Step 3: Evidence retrieval (hybrid search)

```mermaid
flowchart TD
    K["10-K filing"] --> C["Cut out Item 1A Risk Factors<br/>and Item 7 MD&A<br/>(regular expressions)"]
    C --> CH["Split into 200-word chunks<br/>40-word overlap"]
    CH --> B["BM25<br/>keyword ranking"]
    CH --> E["all-MiniLM-L6-v2<br/>meaning ranking"]
    B --> F["Reciprocal rank fusion<br/>score = sum of 1 / (k + rank)"]
    E --> F
    F --> BP["Boilerplate penalty<br/>generic legal text loses points"]
    BP --> T["Keep 3 risk + 2 outlook passages<br/>remove the company name"]
```

### Step 4: Gemini rating, with proof

Gemini (`gemini-3.5-flash-lite`, temperature 0, JSON output forced) gets one prompt:

> *Rate an anonymous company using ONLY the evidence below*, followed by the ratios, the XGBoost probability and the 5 numbered passages.

It must answer with a rating and 2-3 reasons, **each citing passage numbers** like `[2]`.

```mermaid
sequenceDiagram
    participant P as Pipeline
    participant C as Disk cache
    participant G as Gemini
    participant V as Citation checker
    P->>C: look up sha256(model + prompt)
    alt already answered
        C-->>P: saved answer (free, identical every run)
    else new prompt
        P->>G: ratios + XGBoost score + 5 passages
        G-->>P: JSON: rating + reasons with [n] citations
        P->>C: save answer
    end
    P->>V: does every [n] point to a real passage?
    V-->>P: 0 invalid out of 283 reasons
```

- **Citations are verified in code**: 0 invalid out of 283 reasons.
- **Abstention test**: in 4 cases we removed the evidence on purpose. Gemini answered *Neutral* 4 out of 4 times.
- **No fine-tuning** in this project: XGBoost is trained from scratch and Gemini is only prompted.

### Step 5: The check

For each report we pretend to be on filing day, make a rating, then look at what really happened:

```
excess = stock 12-month return  -  S&P 500 (SPY) 12-month return
beat the market  =  excess > 0
```

Half of the 99 cases beat the market, so "always say Attractive" scores 49.5%. That is the bar to beat.

---

## 5. How we test it

```mermaid
flowchart TD
    T["99 test 10-Ks<br/>33 US companies x FY2020, 2021, 2022"] --> B1["Baseline<br/>always Attractive"]
    T --> B2["Gemini alone<br/>ratios only"]
    T --> B3["XGBoost alone<br/>no LLM"]
    T --> AB["Ablation<br/>full system without 10-K passages"]
    T --> FS["StockSense (full)<br/>ratios + score + passages"]
    T --> MA["4 must-abstain cases<br/>evidence removed on purpose"]
    B1 & B2 & B3 & AB & FS --> M["Metrics:<br/>accuracy on calls, calls made,<br/>losers rated Attractive,<br/>avg excess return of picks"]
    MA --> N["Correct answer = Neutral"]
```

- **Accuracy on calls**: Neutral is an abstention, so it is not counted as right or wrong, but the **number of calls** is always reported next to the accuracy.
- **Ablation**: remove one part (the 10-K passages) and measure again to see which part does the work.

---

## 6. Results

<p align="center">
  <img src="stocksense_results_big.png" alt="Accuracy of each configuration" width="720">
</p>

| Configuration | What Gemini sees | Calls | Accuracy | Losers rated Attractive |
|---|---|:---:|:---:|:---:|
| Always "Attractive" (baseline) | nothing | 99 | 49.5% | 50 |
| Gemini alone | ratios | 73 | 43.8% | 18 |
| XGBoost alone | no LLM | 93 | 51.6% | 26 |
| Ablation: no passages | ratios + score | 70 | 51.4% | 20 |
| **StockSense (full)** | **ratios + score + passages** | **75** | **54.7%** | **20** |

**Each layer adds accuracy:**

```mermaid
flowchart LR
    G["Gemini alone<br/><b>43.8%</b>"] -->|"+ XGBoost score"| X["<b>51.4%</b>"] -->|"+ 10-K passages"| F["<b>54.7%</b>"]
    BL["baseline: 49.5%"] -.-> F
```

- Buying everything includes all **50 losers**. StockSense rates only **20** of them Attractive.
- Its Attractive picks beat the S&P 500 by **+8.3 points on average** (median +3.2).
- The passages add about 3 points, a small gain (one call is worth roughly 1.3 points). Their main value is **traceability**: every reason points to real text.
- Wrong calls exist: Netflix FY2020 (Attractive, lagged the market by 47 points) and Coca-Cola FY2022 (Attractive, -21 points) are two of them.

<details>
<summary><b>More charts: ground truth and feature importance</b></summary>

<p align="center">
  <img src="stocksense_ground_truth_big.png" alt="Ground truth: which stocks beat the S&P 500" width="720">
  <br>
  <img src="stocksense_feature_importance_big.png" alt="XGBoost feature importance" width="720">
</p>

</details>

---

## 7. What we learned

1. **The market changed between periods.** Revenue growth went from a +0.13 rank correlation with beating the market (2015-18) to -0.22 (2020-22). EPS growth went from +0.04 to -0.32. The post-COVID period and the 2022 rate shock flipped what "good" looks like.

   | Ratio | Train FY2015-18 | Test FY2020-22 |
   |---|:---:|:---:|
   | revenue_growth | +0.129 | **-0.221** |
   | eps_growth | +0.042 | **-0.319** |
   | roe | +0.002 | -0.168 |
   | op_margin | -0.079 | +0.133 |
   | earnings_yield | -0.125 | -0.018 |

2. **Gemini alone is a poor judge** (43.8%). It behaves like a value investor and needs the XGBoost score and the evidence.
3. **More test cases matter.** With 30 cases one case weighs about 4 points; with 99 it weighs about 1. The first 30-case run scored below the baseline, and analysing why led to the boilerplate penalty and the bigger set.
4. **Data sources fail.** Yahoo Finance blocked some networks and the SEC returned 502 errors, so we download one item at a time, retry, and cache everything.
5. **Retest on 2024-25** (separate notebook, monthly retraining): 56.5% vs 45.4% in FY2025 (partial year), but 43.6% vs 53.8% in FY2024, when almost every stock rose.
6. **The gain is uneven**: 69.6% on the 10 original companies, but 48.1% on the companies added later, close to their baseline.

---

## 8. The live demo

A small Python server serves a web page. Steps 1-3 load from the saved run; step 4 sends the exact backtest prompt to Gemini **live** with a 25-second budget. If the call fails, the saved answer is shown and clearly labelled.

```mermaid
sequenceDiagram
    actor U as User
    participant W as Web page
    participant S as stocksense_demo_server.py
    participant G as Gemini
    U->>W: pick a company and a fiscal year
    W->>S: request rating
    S->>S: load ratios, XGBoost score, passages (saved run)
    S->>G: same prompt as the backtest
    alt answer within 25 s
        G-->>S: rating + cited reasons
        S-->>W: live answer
    else timeout or error
        S-->>W: saved answer, labelled as such
    end
    W-->>U: rating, outcome vs S&P 500, clickable 10-K passages
```

| 1. Home | 2. Rating and outcome | 3. A citation opened |
|:---:|:---:|:---:|
| <img src="screenshots/1_home.jpg" width="260"> | <img src="screenshots/2_nvda_fy2022_result.jpg" width="260"> | <img src="screenshots/3_nvda_fy2022_citation_open.jpg" width="260"> |

**Offline backup:** double-click `StockSense_Demo.html`. It needs no internet.

---

## 9. Repository map

```
StockSense/
├── AI_PROJECT_NOTEBOOK_big.ipynb      Main notebook: the whole pipeline, top to bottom
├── stocksense_demo_server.py          Live demo server (standard library + google-genai)
├── build_demo.py                      Rebuilds StockSense_Demo.html from saved results
├── StockSense_Demo.html               Offline demo page
├── demo_template.html                 Page design
├── demo_data.json / demo_prompts.json Data shown in the demo + exact Gemini prompts and saved answers
├── requirements.txt                   Python packages
│
├── facts/                             SEC EDGAR company facts (130 companies, JSON)
├── tenk/                              10-K text files (98 of 99; PG 2020 failed at the SEC)
├── prices_*.csv                       Yahoo Finance prices (train, eval, today)
├── stocksense_*_big.csv / .json       Ratios, labels, training rows, passages, results
├── .gemini_cache/                     Every Gemini answer, so re-runs are identical and free
│
├── screenshots/                       Demo screenshots
├── docs/                              Project brief, charter, overview, report, handover guide
├── StockSense_Briefing.pdf            10-minute briefing
└── backup_design/                     Earlier demo designs
```

---

## 10. Run it yourself

**Install**

```bash
git clone https://github.com/adamzds/StockSense.git
cd StockSense
pip install -r requirements.txt
```

**Re-run the whole pipeline (offline).** Open `AI_PROJECT_NOTEBOOK_big.ipynb` in VS Code or Jupyter, keep `OFFLINE = True`, and *Run All*. Nothing is downloaded: data, prices and Gemini answers all come from the saved files. When asked for a Gemini key you can skip it, since the answers come from the cache.

**Run the live demo**

```bash
export GEMINI_API_KEY="your-key"     # optional; press Enter at the prompt to use saved answers only
python stocksense_demo_server.py     # opens http://127.0.0.1:8765
```

Never commit your API key. `.env` is already in `.gitignore`.

---

## 11. Limitations and next steps

**Be careful with these claims:**

| Status | Items |
|---|---|
| **Measured** | All accuracies and call counts above, 0 invalid citations, 4/4 abstentions, 10/99 hidden companies recognised by Gemini, rank correlations, the 2024-25 retest |
| **Estimated** | "One call is about 1.3 points": gaps between configurations are small and could change with a few cases |
| **Unverified** | Whether the gain holds beyond 33 large US companies, whether Gemini's memory of past prices influenced the 10 recognised cases |

**Known issues**

- The stock-split adjustment failed for **NVIDIA and Amazon** (5 of 99 cases), which inflates their earnings yield. It was not re-measured.
- Large US companies only, three fiscal years, a 12-month horizon, no transaction costs, English filings only.
- The news-sentiment step (FinBERT) from the charter was not built.

**Next steps**

1. Fix the split adjustment and re-measure.
2. Add the news step (FinBERT).
3. Bring walk-forward retraining into the main protocol.
4. Test more companies and sectors where the ratios fit poorly (banks, energy).
5. Try a Casablanca Stock Exchange version (reports are French PDFs with no API, so it needs a different data step).

---

## Data sources

| Data | Source |
|---|---|
| Financial numbers | SEC EDGAR "companyfacts" API |
| 10-K text | SEC EDGAR Archives |
| Prices and benchmark | Yahoo Finance via `yfinance`, S&P 500 = `SPY` |

## Authors

**Abderrahmane Benmira** and **Adam Zaida**, ESIN, Universite Internationale de Rabat (UIR).

*This project is for education. Ratings are experimental and must not be used as financial advice.*
