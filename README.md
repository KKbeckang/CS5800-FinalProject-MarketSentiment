# Be Fearful When Others Are Greedy?

**Why options-driven WallStreetBets Gain and Loss posts echo equity markets without forecasting them**

CISC 5800 Machine Learning · Fordham University · Rongda Kang

## Deliverables & Key Findings

- **Final Report (IEEE format):** [reports/main.pdf](reports/main.pdf) · LaTeX source: [reports/main.tex](reports/main.tex) (5 publication figures in `results/figures/` and 9 generated tables in `reports/tables/`)
- **Presentation & Talk Script:** [reports/presentation.pptx](reports/presentation.pptx) · [reports/talk_script.md](reports/talk_script.md)
- **Project Proposal:** [docs/proposal/CISC5800_Project_Proposal.pdf](docs/proposal/CISC5800_Project_Proposal.pdf)

**Summary of findings:** Across **329,015** NYSE-aligned WSB Gain and Loss posts (Jan 2020–Oct 2026), extracting position direction from brokerage screenshots and text rules (**90.8%** blind precision) resolves the "Gain ≠ greed" confound (during the April 3–4, 2025 tariff sell-off, 117 of 128 decided Gain posts were bearish bets paying off). Yet every forecasting test across returns, 20-day drawdowns and rebounds, realized volatility, and trading volume yields a tight null:

1. **Return Echo & Single-Use Held-Out Test Year:** Direction-aware greed and fear echo prior SPY and 8-stock returns (peaking at $k=-1$: $+0.30$ / $-0.39$; reverse Holm $p=0.016$, forward $p=1.00$). Walk-forward linear $\Delta$ROC-AUC upper bounds stay $\le +0.003$ on SPY and $\le +0.004$ on the panel before the test year, and all 8 held-out test-year SPY contrasts (evaluated once) span zero.
2. **OCR Failure Taxonomy, ML Information Ceiling & Causal Denoising:** Over 71% of readable screenshots omit explicit positions (25.8% overall and 40.4% on SPY are account P&L line charts), causing five OCR ML families to drop from `0.820` stripped CV to `0.680` clean holdout (`0.553` on SPY, `0.513` on P&L charts). A domain-aware rule upgrade (Parser V2) recovers `+7,530` net labels at **96.4%** clean precision (`86.8%` multi-line equity grids, `13.2%` steady option formats at `95.7%` precision). Cutting binomial counting noise from ~60% to 18–22% via bit-exact causal empirical-Bayes, heteroskedastic Kalman filtering ($R_t=v_0/n_t$), and $9.5\times$ cross-WSB pooling sharpens return echoes while leaving 13/13 SPY series, 8/8 clipped panel stocks, and 48/48 walk-forward contrasts strictly null (and whale/dollar-weighted indices echo equally strongly).
3. **Volatility, Volume & Disagreement Control Collapse:** On the 48-stock daily panel (exact common sample $N=65{,}546$), naive `log_posts` volatility ($t=+11.71$) and volume ($t=+7.09$) signals collapse under modern Garman–Klass HAR-RV and HAR-volume controls ($t=+1.16$, $p_{\text{shift}}=0.249$). Zero of **1,707** out-of-sample volatility contrasts beat HAR (76.1% degrade accuracy), strictly symmetric lag-1 reverse partial-$R^2$ exceeds forward partial-$R^2$ by **59×–148×** for volatility and **26×–66×** for volume, unbiased disagreement $D_{\text{unb}}$ removes severe count-proxy traps (including a spurious Laplace $+0.5$ artifact), matching contemporaneous volume collapses an apparent $+47.5\%$ post-surge volume jump to $+2.5\%$ ($t=0.71$), and 0/96 weekly 48-stock return tests survive multiplicity control.
4. **Behavioral Mechanisms & Archive Forensics:** Options comprise **93.6%** of decided market posts; put-option bragging inverts classic single-stock self-enhancement ($2.89\times$ rally bias) on SPY ($p=0.016$), zero-day (0DTE) options surged from **25.2% to 63.3%** (corroborated by a 14× text `"0DTE"` surge and the May 2022 CBOE daily SPY launch), sub-daily timestamps show 56.1% pre-open posts echoing $r_{t-1}$ and 43.9% intraday posts tracking $r_t$ ($r_{t+1}=+0.006$), and Loss posts arrive later than Gain posts ($t=+3.61$). Across the July–August 2023 Pushshift-to-live archive break, unremoved `i.redd.it` 404s double (19.1% → 39.2%) and Loss screenshots vanish **+3.72 pp** more often than Gains ($t=+6.89$, exact date + pure text-only ticker FE, positive 6/6 years) against `0.00 pp` `imgur` and `-5.39 pp` moderator-removed placebos, with 0/48 ex-post return look-ahead tests and unchanged echo verdicts across all removal filters. Across all **7,242** pre-test hypotheses, zero genuine forward-prediction improvements survive.

## Idea

On r/wallstreetbets (WSB), investors post screenshots of their trading results with a **Gain** or **Loss** flair. Around the April 2025 tariff sell-off, Gain posts *spiked on crash days* because bearish bets (puts, VIX calls, inverse ETFs) were paying off. So "Gain" does not mean greed: the direction of the position matters.

We combine the flair (gain or loss) with the direction of the position (bullish or bearish) into four classes:

| | Gain | Loss |
|---|---|---|
| **Bullish** (calls, long shares) | greed / euphoria | bull capitulation |
| **Bearish** (puts, shorts, inverse ETFs) | fearful winners | squeezed bears |

and aggregate them into a daily greed–fear index for each stock and for the market.

## Research Questions

- **H1 (greed):** abnormally high bullish-gain posting predicts a higher probability of a large drawdown within 20 trading days.
- **H2 (fear):** abnormally high bullish-loss and bearish-gain posting predicts a higher probability of a large rebound (with bullish losses and bearish gains also tested separately without an assumed sign).
- **Incremental value:** does the direction-aware index improve on price-only, generic text sentiment (VADER, FinBERT), and a direction-blind gain-share baseline?
- **Leading signal or lagging echo:** two-way circular-shift Granger tests check predictive precedence against past returns, volatility, and VIX, while causal denoising, HAR-RV volatility/volume controls, behavioral audits, and archive forensics test *why* WSB behaves as an echo.

## Pipeline and Status

| Step | What | Code | Status |
|---|---|---|---|
| 1 | Collect WSB Gain/Loss posts, 2020-01 to 2026-10 (Arctic Shift API) | `src/collect_posts.py`, `src/merge_heavy_weeks.py` | Done: 329,020 raw posts (329,015 aligned) |
| 2 | Extract tickers, align posts to NYSE closes, fix pre-test stock universe | `src/extract_tickers.py` | Done: frozen 100-post audit 93% exact match, 0 false positives |
| 3 | Download daily OHLCV prices (SPY, QQQ, VIX, 48 of 50 universe stocks) | `src/download_prices.py` | Done: BBBY (delisted/reissued) and APHA (merged) lack histories |
| 4 | Label direction: OCR + keyword rules, blind 50-post hand audit | `src/label_direction.py`, `src/ocr_posts.py`, `src/parse_screenshots.py`, `src/make_gold_sample.py`, `src/score_label_check.py` | Done: 16.4% overall (60.1% SPY), 91.4% cross-source agreement, 90.8% blind weighted precision |
| 5 | Build greed–fear index and text sentiment baselines (VADER, FinBERT) | `src/build_index.py`, `src/text_sentiment.py` | Done: SPY + 8-stock daily panel + 48-stock daily/weekly panels |
| 6 | Two-way circular-shift lead–lag tests and walk-forward models (20d embargo, 1× test year) | `src/lead_lag.py`, `src/train_models.py`, `src/summarize_robustness.py`, `src/ablation.py`, `src/lasso_path.py`, `src/hmm_regimes.py` | Done: pure echo on SPY and 8-stock panel; linear pre-test upper bounds ≤ +0.003/+0.004; all 8 test-year SPY contrasts span zero |
| 7 | Deep exploration: OCR ceiling/Parser V2, causal denoising, HAR-RV volatility collapse, options/0DTE behavior, archive forensics | `src/ocr_audit_and_denoising.py`, `src/volatility_and_microstructure.py`, `src/behavioral_and_archive.py` | Done: 15 canonical CSVs in `results/deep_exploration/`, 7,242-hypothesis multiplicity ledger (0 genuine forward gains) |
| 8 | Final IEEE report, figures, tables, presentation, and offline tests | `reports/main.tex`, `src/make_figures.py`, `src/report_tables.py`, `tests/` | Complete: 5 publication figures, 9 LaTeX tables, 293 offline unit tests; contrarian backtest omitted given null signal |

Detailed engineering logs and design decisions are documented in [HANDOFF.md](HANDOFF.md).

## Repository Layout

```
CS5800-FinalProject-MarketSentiment/
├── HANDOFF.md           handoff notes: status, decisions, how to run
├── src/                 Python code
│   ├── collect_posts.py                step 1: Reddit post collector
│   ├── merge_heavy_weeks.py            step 1: merge heavy meme-stock weeks
│   ├── extract_tickers.py              step 2: tickers, NYSE trading days, stock universe
│   ├── download_prices.py              step 3: daily OHLCV prices
│   ├── ocr_sample.py                   step 4: OCR sample check
│   ├── ocr_posts.py                    step 4: local RapidOCR extraction (text only)
│   ├── parse_screenshots.py            step 4: positions and dates from OCR text
│   ├── label_direction.py              step 4: bullish or bearish rules (OCR + text)
│   ├── make_gold_sample.py             step 4: blind hand-check sampling
│   ├── score_label_check.py            step 4: blind precision scoring
│   ├── train_direction.py              step 4: optional supervised classifier scaffold
│   ├── text_sentiment.py               step 5: VADER and FinBERT baselines
│   ├── build_index.py                  step 5: daily greed and fear index
│   ├── lead_lag.py                     step 6: circular-shift two-way lead–lag tests
│   ├── train_models.py                 step 6: walk-forward models with 20-day embargo
│   ├── summarize_robustness.py         step 6: market & panel robustness summaries
│   ├── ablation.py                     step 6: six-model feature ablation
│   ├── extend_direction.py             step 6: text classifier check on screenshot labels
│   ├── feedback_loop.py                step 6: next-day panel feedback-loop tests
│   ├── lasso_path.py                   step 6: LASSO path with one-SE rule
│   ├── hmm_regimes.py                  step 6: two-state HMM stress regimes
│   ├── text_model_errors.py            step 6: title-model subgroup error analysis
│   ├── text_model_variants.py          step 6: char n-gram and FinBERT/Qwen comparisons
│   ├── ocr_audit_and_denoising.py      step 7: OCR taxonomy, ML ceiling, Parser V2, causal EB/Kalman denoising, dollar stakes
│   ├── volatility_and_microstructure.py step 7: HAR-RV control collapse, unbiased D_unb, symmetric echo/lead, Match A/B, PCA/GMM
│   ├── behavioral_and_archive.py       step 7: options transmission inversion, 0DTE clock, reporting delay, archive forensics, global ledger
│   ├── make_figures.py                 step 8: publication figures (fig1–fig5) and deck plots
│   └── report_tables.py                step 8: programmatic LaTeX tables from committed results
├── tests/               293 offline automated tests (including test_deep_exploration.py & test_report_tables.py)
├── data/                local data, not committed (see data/README.md)
├── notebooks/           exploration
├── results/             committed aggregated outputs, figures, and tables
│   ├── deep_exploration/ 15 canonical Stage-2 aggregated CSVs (zero raw text/usernames)
│   ├── pilot/            April 2025 pilot counts
│   ├── direction/        50-post blind check precision outputs
│   ├── robustness/       market and panel robustness checks
│   ├── lasso/, hmm/, feedback/, ablation/  auxiliary pre-test diagnostics
│   └── figures/          5 main IEEE report figures (fig1–fig5) + deck figures
├── reports/             final IEEE report (main.tex + 9 tables in tables/), deck/ & talk scripts
└── docs/proposal/       project proposal (PDF and LaTeX)
```

## Setup

Python 3.11 or newer (tested on 3.14).

```bash
pip install -r requirements.txt
```

## Step 1: Collect the Posts

Quick test first (one month, a few minutes). Keep it in its own folder so week boundaries do not double-count posts:

```bash
python src/collect_posts.py --start 2025-04-01 --end 2025-05-01 --out data/raw/posts_trial
```

Full collection (safe to interrupt and resume with Ctrl+C):

```bash
python src/collect_posts.py
```

Three heavy early-2021 meme-stock weeks were pulled day by day and merged using the commands in `src/merge_heavy_weeks.py`. Usernames are never stored.

## Step 2 & 3: Tickers, Trading Days, and Prices

```bash
python src/extract_tickers.py
python src/download_prices.py
```

`extract_tickers.py` extracts tickers, maps exact UTC timestamps to the next NYSE close, and fixes the 50-stock universe strictly from pre-test posts. `download_prices.py` downloads daily OHLCV histories into `data/raw/prices/` and logs missing or reissued symbols.

## Reproducing Figures, Report Tables, and Tests (No Raw Data Required)

Because raw posts and screenshots remain local for privacy and archive size, all aggregated outputs in `results/` and `results/deep_exploration/` are committed so all 5 report figures, all 9 LaTeX tables, and the full offline test suite reproduce directly:

```bash
python src/make_figures.py       # regenerates all figures in results/figures/ from committed results
python src/report_tables.py      # regenerates all LaTeX tables in reports/tables/ from committed results
python -m pytest -q tests        # runs the full 293-test offline suite (zero network or raw data required)
```

## Data and Responsible Use

- Posts are used for non-commercial research only. Raw data stays on the local machine; the repository contains only code, documentation, and aggregated outputs.
- Usernames are never stored, raw post text is never quoted, and screenshots are processed locally and never redistributed.
- Arctic Shift is a free community service; the collector pauses between requests and respects server back-off headers.

## Schedule (Planned vs. Delivered)

| Week | Dates | Planned Milestones | Outcome |
|---|---|---|---|
| 1 | Nov 2–8 | Collection script; posts and prices; prototype on Kaggle data | Done (Arctic Shift full collection: 329,020 posts; PoC pipeline verified) |
| 2 | Nov 9–15 | Tickers, timing alignment, OCR; begin gold-set labeling | Done (ticker rules audited at 93/100; RapidOCR on 180,372 image posts) |
| 3 | Nov 16–22 | Direction classifier; greed–fear index | Done (2-layer rules + OCR + 50-post blind check at 90.8%; OCR taxonomy, 5-family ML ceiling & Parser V2 at 96.4% precision) |
| 4 | Nov 23–29 | Targets, baselines, walk-forward models | Done (VADER, FinBERT, circular-shift lead–lag tests, 20-day embargo walk-forward models, single-use held-out test year) |
| 5 | Nov 30–Dec 6 | Robustness, backtest, figures; extensions | Done (causal EB/Kalman denoising, 48-stock HAR-RV collapse, unbiased disagreement, options/0DTE & archive forensics; backtest omitted given null signal) |
| 6 | Dec 7–14 | Presentation (last lecture); final report due Dec 14 | Done (presentation & scripts complete; redesigned IEEE final report, 5 figures, 9 tables & 293 offline tests complete) |

## AI assistance

**Author's work:** The author conceived the research idea and hypotheses, set the project direction, study plan, and scope decisions, designed the evaluation protocol and leakage safeguards, performed the 50-post blind hand check, directed all modeling diagnostics and revisions, ran and reviewed all code and results, and takes full responsibility for the analysis and conclusions.

**AI use disclosure:** In accordance with course policy, AI assistants—Claude (Anthropic) during data collection, modeling, testing, and presentation development, and Gemini/Antigravity during final report drafting, LaTeX table generation, and literature cross-checking—were used as execution tools under the author's direction to assist with literature search, text drafting, and implementing code, automated tests, figures, and tables.
