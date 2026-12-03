"""Tests for src/make_gold_sample.py: what gets drawn, and what the labeler is allowed to see.

Run from the repository root:
    python -m pytest -q tests
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import make_gold_sample as mg  # noqa: E402


def _posts(n: int = 2000) -> pd.DataFrame:
    # A rare class (bear posts in 2021) that a purely random sample would mostly miss.
    direction = ["unknown"] * n
    for i in range(0, n, 100):
        direction[i] = "bear"
    return pd.DataFrame({
        "id": [f"p{i}" for i in range(n)],
        "trade_date": pd.date_range("2021-01-04", periods=n, freq="D"),
        "flair": ["Gain" if i % 3 else "Loss" for i in range(n)],
        "direction": direction,
        "tickers": [["TSLA"]] * n,
        "title": [f"title {i}" for i in range(n)],
        "selftext": ["[removed]" if i % 2 else f"body {i}" for i in range(n)],
        "image_urls": [[f"https://i.redd.it/{i}{k}.png" for k in range(5)] for i in range(n)],
    })


def test_sample_has_both_parts_no_repeats_and_is_reproducible():
    posts = _posts()
    sample = mg.draw_sample(posts, 200, seed=1)
    assert len(sample) == 200 and sample["id"].is_unique
    assert (sample["part"] == "random").sum() == 100 and (sample["part"] == "spread").sum() == 100
    assert sample["id"].tolist() == mg.draw_sample(posts, 200, seed=1)["id"].tolist()


def test_spread_part_lifts_rare_classes_and_random_part_stays_honest():
    sample = mg.draw_sample(_posts(), 200, seed=1)
    spread = sample[sample["part"] == "spread"]
    random_part = sample[sample["part"] == "random"]
    assert (spread["direction"] == "bear").mean() > 3 * max((random_part["direction"] == "bear").mean(), 0.01)


def test_order_hides_which_part_a_post_came_from():
    parts = mg.draw_sample(_posts(), 200, seed=1)["part"].tolist()
    assert parts != sorted(parts) and parts != sorted(parts, reverse=True)


def test_sample_smaller_than_requested_when_posts_run_out():
    assert len(mg.draw_sample(_posts(30), 200, seed=1)) == 30


def test_page_rows_hide_predictions_and_drop_removed_text():
    sample = mg.draw_sample(_posts(), 50, seed=1)
    rows = mg.page_rows(sample)
    assert set(rows[0]) == {"id", "title", "body", "flair", "date", "images"}
    assert all(row["body"] != "[removed]" for row in rows)
    assert all(len(row["images"]) == mg.MAX_IMAGES for row in rows)


def test_page_embeds_the_sample_safely():
    rows = [{"id": "x", "title": "bad </script><script>alert(1)</script>", "body": "", "flair": "Gain",
             "date": "2025-01-02", "images": []}]
    page = mg.render_page(rows, "key")
    assert mg.PLACEHOLDER not in page
    embedded = re.search(r'<script id="sample" type="application/json">(.*?)</script>', page, re.S).group(1)
    assert "</script" not in embedded, "post text must not be able to close the data block"
    assert json.loads(embedded)["rows"][0]["title"].startswith("bad </script>")
    assert "bear" not in embedded and "direction" not in embedded


def _decided_posts() -> pd.DataFrame:
    posts = _posts()
    posts.loc[posts.index % 7 == 0, "direction"] = "bull"
    return posts


def test_check_draws_as_many_bullish_as_bearish_posts_and_hides_the_answer():
    check = mg.draw_check(_decided_posts(), 10, seed=1)
    assert check["direction"].value_counts().to_dict() == {"bull": 10, "bear": 10}
    assert check["id"].is_unique and (check["part"] == "check").all()
    assert check["id"].tolist() == mg.draw_check(_decided_posts(), 10, seed=1)["id"].tolist()
    order = check["direction"].tolist()
    assert order != sorted(order) and order != sorted(order, reverse=True)

    page = mg.render_page(mg.page_rows(check), "check", export_name="gold_check_labels.csv", ask_tickers=False)
    embedded = re.search(r'<script id="sample" type="application/json">(.*?)</script>', page, re.S).group(1)
    settings = json.loads(embedded)
    assert settings["file"] == "gold_check_labels.csv" and settings["tickers"] is False
    assert "bear" not in embedded and "bull" not in embedded and "direction" not in embedded


def test_command_line_check_writes_its_own_files_and_skips_the_test_year(tmp_path):
    posts = _decided_posts().assign(direction_source="title", is_market=False)
    path = tmp_path / "posts.parquet"
    posts.to_parquet(path, index=False)
    out = tmp_path / "gold_check.html"
    assert mg.run(mg.build_parser().parse_args(["--posts", str(path), "--out", str(out), "--check-per-class", "5"])) == 0
    sample = pd.read_csv(tmp_path / "gold_check_sample.csv")
    assert len(sample) == 10 and {"direction", "direction_source", "is_market"} <= set(sample.columns)
    dates = posts.set_index("id").loc[sample["id"], "trade_date"]
    assert (dates < pd.Timestamp("2025-11-01")).all()
    assert out.exists() and not (tmp_path / "gold_sample.csv").exists()
