# Be Fearful When Others Are Greedy?

**Predicting stock drawdowns and rebounds from retail investors' Gain and Loss posts on r/wallstreetbets**

CISC 5800 Machine Learning · Fordham University · Rongda Kang

> Picking this up? Start with [HANDOFF.md](HANDOFF.md): current status, decisions, how to run, and next steps.

## Idea

On r/wallstreetbets (WSB), investors post screenshots of their trading results with a **Gain** or **Loss** flair. A pilot around the April 2025 tariff sell-off showed that Gain posts *spiked on crash days*, and most of them were bearish bets paying off (puts, VIX calls, inverse ETFs). So "Gain" does not mean greed: the direction of the position matters.

We combine the flair (gain or loss) with the direction of the position (bullish or bearish) into four classes:

| | Gain | Loss |
|---|---|---|
| **Bullish** (calls, long shares) | greed / euphoria | bull capitulation |
| **Bearish** (puts, shorts, inverse ETFs) | fearful winners | squeezed bears |

and aggregate them into a daily greed–fear index for each stock and for the market.

## Research questions

- **H1 (greed):** abnormally high bullish-gain posting about a stock predicts a higher probability of a large drawdown within 20 trading days.
- **H2 (fear):** abnormally high bullish-loss and bearish-gain posting predicts a higher probability of a large rebound. Counting a winning put as fear is our assumption: it may instead mean the bears were right, or only that the market fell. So the two parts of fear are also tested separately, as a secondary family, with no assumed sign.
- **Incremental value:** does the index beat (i) a price-only baseline, (ii) generic text sentiment (VADER, FinBERT), and (iii) a naive gain-share index that ignores direction? The main test is nested: does direction add to price, FinBERT, and the naive index together?
- **Leading signal or lagging echo:** posts often follow the move they celebrate. Two-way Granger-style tests check whether the index predicts future returns once past returns, volatility, and VIX are held constant, and whether past returns predict the index. This shows predictive precedence, not causation, and an echo would be a valid result.
- **If nothing predicts:** the possible readings (echo, noise, or too little data to tell) and the fallback directions were written down before any full-sample result. See [HANDOFF.md](HANDOFF.md), section 2.

## Pipeline and status

| Step | What | Code | Status |
|---|---|---|---|
| 1 | Collect WSB Gain/Loss posts, 2020-01 to 2026-10 (Arctic Shift API) | `src/collect_posts.py`, `src/merge_heavy_weeks.py` | done: 329,020 posts |
| 2 | Extract tickers, align posts to trading days, choose the stock universe | `src/extract_tickers.py` | run on all posts; lists checked and the rules audited on random pre-test posts (93% of 100 fully right in the final round) |
| 3 | Download daily prices (SPY, QQQ, VIX, most-discussed tickers) | `src/download_prices.py` | done: 48 of the 50 universe stocks plus SPY, QQQ, VIX; BBBY (symbol reissued) and APHA (merged) have no history |
| 4 | Label direction: keyword rules, screenshot OCR, and a hand check of the labels | `src/label_direction.py`, `src/ocr_posts.py`, `src/parse_screenshots.py`, `src/make_gold_sample.py`, `src/score_label_check.py` | rules and OCR run on all posts: direction known for 16.4% (60.1% of market posts); text and screenshot agree on 91.4% of posts where both decide; a 50-post blind hand check puts weighted precision at 90.8% (95% interval 79.6–95.9%; 69.7% if "unclear" counts as wrong), above the 80% line set in advance. The planned 300–500-post gold set and the classifier trained on it (`src/train_direction.py`) were cut for time |
| 5 | Build the greed–fear index and the text sentiment baselines (VADER, FinBERT) | `src/build_index.py`, `src/text_sentiment.py` | done for the market and 48 stocks; FinBERT reads 84.7% of posts as neutral; only 8 stocks have posts on at least 40% of pre-test days |
| 6 | Test whether the index leads prices or echoes them | `src/lead_lag.py` | run on all pre-test data (market and 8-stock panel): greed and fear follow past returns (echo) and do not predict future returns after controls. Test year run once: same directions, but 250 days cannot reach a Holm-adjusted p below 0.061 across 8 columns, so the formal verdict there is none |
| 7 | Models and evaluation (walk-forward CV with an embargo, held-out final year) | `src/train_models.py` | run on all pre-test data: adding direction to price, FinBERT, and the naive gain share changes ROC-AUC by about 0 (linear models: at most +0.003 within the 95% interval). Test year run once: all eight market intervals include 0. Robustness (pre-test, market): dropping Jan–Feb 2021, text-only or screenshot-only labels, and volatility-scaled events leave greed and fear as echo, and 30 of 32 intervals include 0. An exploratory ablation over six models (adding random forest and gradient boosting) finds that all Reddit features together never raise ROC-AUC over price alone, and Reddit features alone do worse than price. Deeper exploratory checks (pre-test): the same four robustness checks on the 8-stock panel (echo every time, 32 of 32 intervals include 0), dropping stale or keeping only fresh screenshots (echo, 8 of 8 include 0), a text model to extend the direction labels (bearish precision at most 65%, below the 80% line, so no posts added; an error analysis shows it mostly learns which stocks are usually held long, not the position itself, and character n-grams or frozen FinBERT and Qwen embeddings raise ROC-AUC by at most 0.02), and a first look at a feedback loop (today's index predicts neither next-day volume, bullish posts nor returns on 8 stocks: 0 of 12 tests). Two course methods (exploratory, pre-test): a LASSO path with the one-SE rule keeps no input for drawdowns and only price inputs for rebounds, and a hidden Markov model of calm and stressed regimes finds fear and post volume rise only after a stress spell starts, not before |
| 8 | Extension: crypto subreddits (stretch goal) | – | planned |

Before the full run, the whole pipeline was proved on one window (2024-10 to 2025-10, the market and 9 stocks, with and without OCR). That checks the pipeline and supports no conclusions. See [HANDOFF.md](HANDOFF.md).

## Repository layout

```
CS5800-FinalProject-MarketSentiment/
├── HANDOFF.md           handoff notes: status, decisions, how to run, next steps
├── src/                 Python code
│   ├── collect_posts.py     step 1: Reddit post collector
│   ├── merge_heavy_weeks.py step 1: merge weeks collected one day at a time
│   ├── extract_tickers.py   step 2: tickers, trading days, stock universe
│   ├── download_prices.py   step 3: daily prices
│   ├── ocr_sample.py        step 4: test OCR on a sample of screenshots
│   ├── ocr_posts.py         step 4: read screenshots, keeping only the text
│   ├── parse_screenshots.py step 4: positions and dates from OCR text
│   ├── label_direction.py   step 4: bullish or bearish, from screenshots and text
│   ├── make_gold_sample.py  step 4: draw posts and build the hand-labeling page
│   ├── score_label_check.py step 4: precision of the rules' direction on the hand check
│   ├── train_direction.py   step 4: classifier trained on hand labels (not used: gold set cut)
│   ├── text_sentiment.py    step 5: generic text sentiment baselines (VADER, FinBERT)
│   ├── build_index.py       step 5: daily greed and fear index
│   ├── lead_lag.py          step 6: does the index lead prices or echo them?
│   ├── train_models.py      step 7: walk-forward comparison of feature groups
│   ├── summarize_robustness.py step 7: one table across the robustness checks
│   ├── ablation.py          step 7: price vs Reddit features, six models (exploratory)
│   ├── extend_direction.py  step 7: text model trained on screenshot labels (exploratory)
│   ├── feedback_loop.py     step 7: does today's index predict next-day volume, posts, returns? (exploratory)
│   ├── lasso_path.py        step 7: LASSO path with the one-SE rule, which inputs survive? (exploratory)
│   ├── hmm_regimes.py       step 7: HMM market regimes and the index around stress onsets (exploratory)
│   ├── text_model_errors.py step 7: why the text model fails, by subgroup (exploratory)
│   ├── text_model_variants.py step 7: character n-grams and frozen FinBERT/Qwen embeddings vs TF-IDF (exploratory)
│   ├── make_figures.py      figures for the presentation and the report
│   └── report_tables.py     the report's appendix tables, written as LaTeX from saved results
├── tests/               automated tests (no network; mock API, fake prices, simulated series)
├── data/                local data, not committed (see data/README.md)
├── notebooks/           exploration
├── results/             figures and tables
│   ├── pilot/             daily Gain/Loss counts around the April 2025 sell-off
│   ├── direction/         precision of the direction labels on the 50-post hand check
│   ├── robustness/        pre-test robustness checks and their summary tables (panel/ for the 8 stocks)
│   ├── lasso/             LASSO cross-validation, paths and entry order (exploratory)
│   ├── hmm/               HMM regimes, event study and onset prediction (exploratory)
│   ├── feedback/          pre-test feedback-loop tests on the 8-stock panel (exploratory)
│   ├── ablation/          pre-test ablation of the feature groups
│   └── figures/           figures drawn by make_figures.py from the saved results
├── reports/             final report (IEEE format, main.tex with tables/ written by report_tables.py), the presentation
│                        (presentation.pptx, built from deck/), and the talk scripts (talk_script.md, talk_script_zh.md)
└── docs/proposal/       project proposal (PDF and LaTeX)
```

## Setup

Python 3.11 or newer (tested on 3.14).

```bash
pip install -r requirements.txt
```

## Step 1: collect the posts

Quick test first (one month, a few minutes). Keep it in its own folder: its weeks start on a different day than the full run's, so sharing a folder would double-count posts.

```bash
python src/collect_posts.py --start 2025-04-01 --end 2025-05-01 --out data/raw/posts_trial
```

Full collection (under a day; early 2021 is the slow part). It is safe to stop with Ctrl+C; running the same command again continues where it stopped:

```bash
python src/collect_posts.py
```

Three GameStop weeks kept timing out even after splitting, so they were collected one day at a time and merged. The commands are at the top of `src/merge_heavy_weeks.py`.

Output: one JSON Lines file per flair and week in `data/raw/posts/<flair>/`, plus `data/raw/posts/progress.json`. Each line holds the post id, time, title, text, flair, link, image URLs, score, and comment count. Usernames are never stored.

## Step 2: tickers and trading days

```bash
python src/extract_tickers.py
```

Finds the tickers in each post and assigns the post to the first NYSE session that closes after it, so posts made after the close, on weekends, or on holidays count toward the next session. It also chooses the stock universe: the 50 most-mentioned stocks in posts before the held-out test year, so the test year cannot influence the choice. Writes `data/interim/posts_aligned.parquet` and `results/tickers/ticker_counts.csv`, plus a random sample of pre-test posts for checking by hand.

## Step 3: prices

```bash
python src/download_prices.py
```

Saves a daily CSV per ticker in `data/raw/prices/`. Tickers with no usable history, or a history that starts long after their first mention (a sign of a reissued symbol), are listed in `results/tickers/missing_prices.csv`.

## Tests

```bash
python -m pytest -q tests
```

The tests need no network. They run the collector against a local mock of the API and check that every post is collected exactly once (including many posts sharing one timestamp), that slow windows are split, that rate limits are respected, that no author fields are saved, and that interrupted runs resume. They also check the ticker and direction rules, trading-day edge cases (the close, holidays, early closes, daylight saving), that the universe ignores the test year, and how prices are saved and flagged. The lead-lag tests run on simulated series with a known answer, including pure echoes of past prices that look predictive until past returns are held constant. The model tests check the embargo and that no feature sees the future.

## Data and responsible use

- Posts are used for non-commercial research only. Raw data stays on the local machine and is not committed; the repository will only contain code, documentation, and aggregated daily counts.
- Usernames are never stored, and screenshots are processed locally and never redistributed.
- Arctic Shift is a free community service; the collector pauses between requests and backs off when the server asks it to.

## Schedule

| Week | Dates | Milestones |
|---|---|---|
| 1 | Nov 2–8 | Collection script; posts and prices; prototype on Kaggle data |
| 2 | Nov 9–15 | Tickers, timing alignment, OCR; begin gold-set labeling |
| 3 | Nov 16–22 | Direction classifier; greed–fear index |
| 4 | Nov 23–29 | Targets, baselines, walk-forward models |
| 5 | Nov 30–Dec 6 | Robustness, backtest, figures; crypto extension if time permits |
| 6 | Dec 7–14 | Presentation (last lecture); final report due Dec 14 |

## AI assistance

In line with the course policy, parts of this project, including the literature search, proposal drafting, and code such as the data pipeline, statistical tests, models, and their automated tests, were developed with help from an AI assistant (Claude). The author reviews and runs all code and is responsible for the analysis and conclusions.
