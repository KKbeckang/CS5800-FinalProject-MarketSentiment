# Data

Nothing in `raw/`, `interim/`, or `processed/` is committed to Git. Every file can be recreated with the scripts in `src/`.

## Sources

| Data | Source | How to get it | Where it goes |
|---|---|---|---|
| WSB posts flaired Gain or Loss, 2020-01 to 2026-10 | [Arctic Shift API](https://github.com/ArthurHeitmann/arctic_shift) | `python src/collect_posts.py` | `raw/posts/<flair>/<week>.jsonl` |
| Daily prices (SPY, QQQ, VIX, most-discussed tickers) | Yahoo Finance, through yfinance | `python src/download_prices.py` | `raw/prices/<ticker>.csv` |
| Listed symbols | [Nasdaq Trader symbol directory](https://www.nasdaqtrader.com/trader.aspx?id=symboldirdefs) | downloaded by `src/extract_tickers.py` | `raw/symbols/` |
| Sample screenshots for the OCR test | image links in the posts | `python src/ocr_sample.py` | `raw/images_sample/` |
| 2021 WSB posts (prototyping only) | Kaggle, "Reddit WallStreetBets Posts" by G. Preda | download from Kaggle | `raw/kaggle/reddit_wsb.csv` |

## Post fields

`id`, `created_utc` (Unix seconds, UTC), `title`, `selftext`, `link_flair_text`, `url`, `domain`, `post_hint`, `is_gallery`, `is_video`, `image_urls`, `score`, `num_comments`, `upvote_ratio`, `removed_by_category`, `crosspost_parent`.

Notes:
- `score` and `num_comments` are as of the time Arctic Shift archived the post, often shortly after it was made.
- `removed_by_category` is set when moderators, Reddit, or the author removed the post. This was 36.9% of posts in April 2025. The title and flair remain, but the text is often `[removed]` and the image is often gone.
- No author fields are stored.
- The symbol directory lists only today's symbols, so `src/extract_tickers.py` adds a hand-written list of delisted and renamed ones.
