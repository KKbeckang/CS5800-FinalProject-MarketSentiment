"""Tests for the position-type rules in src/ocr_sample.py, on text OCR really produced.

Run from the repository root:
    python -m pytest -q tests
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ocr_sample = pytest.importorskip("ocr_sample")


@pytest.mark.parametrize("text, expected", [
    ("NVDA $110 Call 4/25", "call"),
    ("SPY $470 Put 4/9", "put"),
    ("15 JAN 21 20\nC 100", "call"),
    ("SPY250417P00500000", "put"),
    ("$1.68 avg x 9948 shares", "shares"),
    ("MSFT $185 Call\n$187.33 share price", "call"),          # option screen, no shares held
    ("1 shares,CALL NDXP 04/09/25 18100.000 CALL", "call"),   # a broker's way of writing one contract
    ("+3,114.73\nP&L Components", "none"),
    ("AMD $60 Call\n70 shares (-)", "call+shares"),
    ("Portfolio value $12,850.63", "none"),
])
def test_read_direction(text, expected):
    assert ocr_sample.read_direction(text) == expected
