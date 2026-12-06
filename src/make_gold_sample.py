#!/usr/bin/env python3
"""Draw posts for hand labeling and build the labeling page.

Half of the sample is purely random, which gives an honest estimate of how well the
rules work. The other half is spread evenly across year, flair, and what the rules
predicted, so that rare kinds of post are there for the classifier to learn from.

The page shows neither the rules' prediction nor the extracted tickers, so they
cannot steer the hand labels. Posts from the test year are left out, so that the
classifier never learns from the period it will be judged on.

With --check-per-class, the sample is instead a short check of the labels the index
uses: that many posts the rules called bullish and as many they called bearish, in
random order. It measures how often a decided direction is right (precision), not
how many posts the rules miss. src/score_label_check.py scores it.

Example
-------
    python src/make_gold_sample.py --n 500
    python src/make_gold_sample.py --check-per-class 25

Output
------
    data/interim/gold_labeler.html   open this in a browser (holds post text: local only)
    data/interim/gold_sample.csv     which posts were drawn, and why (local only)
    data/interim/gold_check.html and gold_check_sample.csv, for the short check
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TEMPLATE = Path(__file__).with_name("gold_labeler_template.html")
GOLD_PAGE, CHECK_PAGE = Path("data/interim/gold_labeler.html"), Path("data/interim/gold_check.html")
DECIDED = ("bull", "bear")
PLACEHOLDER = "__SAMPLE_JSON__"
REMOVED_BODIES = ("[removed]", "[deleted]")
MAX_BODY_CHARS = 1500
MAX_IMAGES = 3


def log(msg: str) -> None:
    print(msg, flush=True)


def draw_sample(posts: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Half at random, half spread across strata, in an order that hides which is which."""
    n_random = min(n // 2, len(posts))
    random_part = posts.sample(n_random, random_state=seed).assign(part="random")
    rest = posts.drop(random_part.index)

    strata = [rest["trade_date"].dt.year, rest["flair"], rest["direction"]]
    n_groups = rest.groupby(strata).ngroups
    wanted = n - n_random
    per_group = int(np.ceil(wanted / max(n_groups, 1)))
    picked = rest.groupby(strata, group_keys=False).apply(
        lambda group: group.sample(min(per_group, len(group)), random_state=seed), include_groups=False)
    spread = rest.loc[picked.index].sample(min(wanted, len(picked)), random_state=seed)
    # Small strata can leave the sample short; the remainder comes from everything else.
    left = rest.drop(spread.index)
    extra = left.sample(min(wanted - len(spread), len(left)), random_state=seed)
    spread = pd.concat([spread, extra]).assign(part="spread")
    return pd.concat([random_part, spread]).sample(frac=1, random_state=seed)


def draw_check(posts: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """The same number of posts from each direction the rules decided, shuffled together."""
    parts = [posts[posts["direction"] == d].pipe(lambda g: g.sample(min(per_class, len(g)), random_state=seed))
             for d in DECIDED]
    return pd.concat(parts).assign(part="check").sample(frac=1, random_state=seed)


def page_rows(sample: pd.DataFrame) -> list[dict]:
    """Only what a labeler should see. Predictions and extracted tickers stay out."""
    rows = []
    for post in sample.itertuples():
        body = "" if post.selftext in REMOVED_BODIES else (post.selftext or "")[:MAX_BODY_CHARS]
        rows.append({"id": post.id, "title": post.title, "body": body, "flair": post.flair,
                     "date": f"{post.trade_date:%Y-%m-%d}", "images": list(post.image_urls)[:MAX_IMAGES]})
    return rows


def render_page(rows: list[dict], sample_key: str, export_name: str = "gold_labels.csv", ask_tickers: bool = True) -> str:
    settings = {"key": sample_key, "file": export_name, "tickers": ask_tickers, "rows": rows}
    payload = json.dumps(settings, ensure_ascii=False).replace("</", "<\\/")
    return TEMPLATE.read_text(encoding="utf-8").replace(PLACEHOLDER, payload)


def run(args: argparse.Namespace) -> int:
    posts = pd.read_parquet(args.posts)
    posts = posts[posts["trade_date"] < pd.Timestamp(args.end)]
    check = bool(args.check_per_class)
    out = Path(args.out or (CHECK_PAGE if check else GOLD_PAGE))
    out.parent.mkdir(parents=True, exist_ok=True)
    if check:
        # The index only counts decided posts, so the check is about them. Tickers are already audited.
        sample = draw_check(posts, args.check_per_class, args.seed)
        page = render_page(page_rows(sample), f"check{args.check_per_class}-seed{args.seed}",
                           export_name="gold_check_labels.csv", ask_tickers=False)
        columns = ["id", "part", "flair", "direction", "direction_source", "is_market"]
        sample_file = out.with_name("gold_check_sample.csv")
    else:
        sample = draw_sample(posts, args.n, args.seed)
        page = render_page(page_rows(sample), f"n{args.n}-seed{args.seed}")
        columns = ["id", "part", "flair", "direction"]
        sample_file = out.with_name("gold_sample.csv")
    out.write_text(page, encoding="utf-8")
    sample[[c for c in columns if c in sample.columns]].to_csv(sample_file, index=False)
    log(f"{len(sample)} posts ({sample['part'].value_counts().to_dict()}). Open {out}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Draw posts for hand labeling and build the labeling page.")
    p.add_argument("--posts", default="data/interim/posts_labeled.parquet")
    p.add_argument("--out", help=f"page to write (default {GOLD_PAGE}, or {CHECK_PAGE} for the check)")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--check-per-class", type=int, help="draw this many bullish and this many bearish posts the rules decided")
    p.add_argument("--end", default="2025-11-01", help="only posts before this date; the default leaves out the test year")
    p.add_argument("--seed", type=int, default=5800)
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
