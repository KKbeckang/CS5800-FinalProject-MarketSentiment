"""Tests for src/ocr_posts.py, using a fake image server and a fake OCR reader.

Run from the repository root:
    python -m pytest -q tests
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ocr_posts as op  # noqa: E402


class FakeResponse:
    def __init__(self, status: int, kind: str = "image/png", content: bytes = b"") -> None:
        self.status_code, self.headers, self.content = status, {"Content-Type": kind}, content


class FakeSession:
    """Serves a response for each URL and counts the requests."""

    def __init__(self, responses: dict[str, object]) -> None:
        self.responses, self.requests = responses, []

    def get(self, url, timeout=None):
        self.requests.append(url)
        answer = self.responses[url]
        if isinstance(answer, Exception):
            raise answer
        return answer


def _read(image: bytes) -> str:
    if image == b"corrupt":
        raise ValueError("cannot decode")
    return image.decode()


def _posts(rows: dict[str, list[str]]) -> pd.DataFrame:
    return pd.DataFrame({"id": list(rows), "image_urls": list(rows.values())})


def _results(path: Path) -> dict[str, dict]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {r["id"]: r for r in records}


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(op, "_sleep", lambda s: None)


def _process(posts, out, session, max_images=3):
    return op.process(posts, out, session, _read, workers=2, rate=1000, batch=2, max_images=max_images)


def test_gone_images_are_recorded_and_network_trouble_is_retried(tmp_path):
    out = tmp_path / "ocr.jsonl"
    session = FakeSession({
        "a": FakeResponse(200, content=b"NVDA $110 Call"), "b": FakeResponse(404), "c": FakeResponse(500),
        "d": requests.ConnectionError("down"), "e": FakeResponse(200, kind="application/xml"),
        "f": FakeResponse(429), "g": FakeResponse(200, content=b"corrupt"),
    })
    posts = _posts({"ok": ["a"], "gone": ["b"], "server": ["c"], "net": ["d"], "notimage": ["e"], "limit": ["f"], "bad": ["g"]})
    counts = _process(posts, out, session)

    found = _results(out)
    assert found["ok"] == {"id": "ok", "n_urls": 1, "n_read": 1, "text": "NVDA $110 Call"}
    assert found["gone"]["n_read"] == 0 and found["gone"]["text"] == ""
    assert found["notimage"]["n_read"] == 0
    assert found["bad"]["n_read"] == 0  # an unreadable file does not stop the run
    assert set(found) == {"ok", "gone", "notimage", "bad"}
    assert counts["retry_later"] == 3


def test_a_second_run_only_retries_what_was_not_recorded(tmp_path):
    out = tmp_path / "ocr.jsonl"
    session = FakeSession({"a": FakeResponse(200, content=b"x"), "b": FakeResponse(404), "c": FakeResponse(500)})
    posts = _posts({"p1": ["a"], "p2": ["b"], "p3": ["c"]})
    _process(posts, out, session)

    session.requests.clear()
    session.responses["c"] = FakeResponse(200, content=b"back")
    _process(posts, out, session)
    assert session.requests == ["c"], "finished posts must not be fetched again"
    assert _results(out)["p3"]["text"] == "back"


def test_a_post_with_one_failed_image_is_retried_whole(tmp_path):
    out = tmp_path / "ocr.jsonl"
    session = FakeSession({"a": FakeResponse(200, content=b"x"), "b": FakeResponse(503)})
    _process(_posts({"p": ["a", "b"]}), out, session)
    assert _results(out) == {}


def test_gallery_images_are_joined_and_capped(tmp_path):
    out = tmp_path / "ocr.jsonl"
    session = FakeSession({u: FakeResponse(200, content=u.encode()) for u in "abcd"})
    _process(_posts({"p": list("abcd")}), out, session, max_images=3)
    assert session.requests == list("abc")
    assert _results(out)["p"] == {"id": "p", "n_urls": 3, "n_read": 3, "text": "a\n\nb\n\nc"}


def test_no_image_is_written_to_disk(tmp_path):
    out = tmp_path / "ocr.jsonl"
    _process(_posts({"p": ["a"]}), out, FakeSession({"a": FakeResponse(200, content=b"x")}))
    assert [f.name for f in tmp_path.iterdir()] == ["ocr.jsonl"]


def test_rate_limit_makes_the_run_wait(tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(op, "_sleep", waits.append)
    _process(_posts({"p": ["a"]}), tmp_path / "ocr.jsonl", FakeSession({"a": FakeResponse(429)}))
    assert op.RATE_LIMIT_WAIT_SECONDS in waits


def test_only_posts_in_the_window_with_images_are_selected(tmp_path):
    path = tmp_path / "posts.parquet"
    pd.DataFrame({"id": ["in", "early", "noimage"], "trade_date": pd.to_datetime(["2025-01-02", "2020-01-02", "2025-01-03"]),
                  "image_urls": [["u"], ["u"], []]}).to_parquet(path)
    chosen = op.posts_with_images(str(path), "2024-10-01", "2025-11-01")
    assert chosen["id"].tolist() == ["in"]
    assert isinstance(chosen["image_urls"].iloc[0], (list, np.ndarray))
