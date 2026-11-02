"""A tiny stand-in for the Arctic Shift posts search API, used only in tests.

It serves synthetic posts and imitates the behaviors the collector must handle:
pagination with `after`/`before`/`limit`, many posts sharing one timestamp,
rate limiting (HTTP 429), and query timeouts on heavy windows (HTTP 422).
"""
from __future__ import annotations

import json
import random
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse


def _b36(n: int) -> str:
    chars = "0123456789abcdefghijklmnopqrstuvwxyz"
    s = ""
    while True:
        n, r = divmod(n, 36)
        s = chars[r] + s
        if n == 0:
            return s


def _ts(s: str) -> int:
    return int(datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def make_posts(start: str, end: str, counts: dict[str, int], seed: int = 7) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    lo, hi = _ts(start), _ts(end)
    posts: dict[str, list[dict]] = {}
    next_id = 10_000_000
    for flair, n in counts.items():
        stamps = sorted(rng.randrange(lo - 3 * 86400, hi + 3 * 86400) for _ in range(n))
        # a burst of 150 posts in the same second, to stress page boundaries
        burst = _ts("2021-01-27") + 3600
        stamps += [burst] * 150
        stamps.sort()
        items = []
        for k, ts in enumerate(stamps):
            next_id += 1
            post = {
                "id": _b36(next_id), "created_utc": ts, "title": f"{flair} post {k}",
                "author": f"user{k}", "author_fullname": f"t2_{k}", "author_flair_text": "x",
                "subreddit": "wallstreetbets", "link_flair_text": flair, "selftext": "",
                "score": rng.randrange(1, 500), "num_comments": rng.randrange(0, 80),
                "url": f"https://i.redd.it/{_b36(next_id)}.png", "post_hint": "image",
            }
            if k % 5 == 0:  # some gallery posts with HTML-escaped image URLs
                post["url"] = f"https://www.reddit.com/gallery/{post['id']}"
                post["is_gallery"] = True
                post["gallery_data"] = {"items": [{"media_id": "b"}, {"media_id": "a"}]}
                post["media_metadata"] = {
                    "a": {"s": {"u": "https://preview.redd.it/a.png?width=1&amp;format=png"}},
                    "b": {"s": {"u": "https://preview.redd.it/b.png?width=1&amp;format=png"}},
                }
            items.append(post)
        posts[flair] = items
    return posts


class MockArcticShift:
    def __init__(self, posts: dict[str, list[dict]], after_inclusive: bool,
                 rate_limit_every: int = 37):
        self.posts = posts
        self.after_inclusive = after_inclusive
        self.rate_limit_every = rate_limit_every
        self.requests = 0
        self.timeouts_served = 0
        self.rate_limits_served = 0
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None

    # A window is "too heavy" if it is longer than 4 days and touches late January 2021.
    def _too_heavy(self, after: int, before: int) -> bool:
        busy_lo, busy_hi = _ts("2021-01-25"), _ts("2021-02-05")
        return (before - after) > 4 * 86400 and after < busy_hi and before > busy_lo

    def handle(self, query: dict[str, list[str]]) -> tuple[int, dict, dict]:
        with self._lock:
            self.requests += 1
            n = self.requests
        if self.rate_limit_every and n % self.rate_limit_every == 0:
            self.rate_limits_served += 1
            return 429, {"X-RateLimit-Reset": "1"}, {"error": "rate limited"}
        flair = query["link_flair_text"][0]
        after = int(query["after"][0])
        before = int(query["before"][0])
        limit = min(100, int(query.get("limit", ["25"])[0]))
        if self._too_heavy(after, before):
            self.timeouts_served += 1
            return 422, {}, {"data": None, "error": "Timeout. Maybe slow down a bit"}
        if self.after_inclusive:
            rows = [p for p in self.posts.get(flair, []) if after <= p["created_utc"] < before]
        else:
            rows = [p for p in self.posts.get(flair, []) if after < p["created_utc"] < before]
        if query.get("sort", ["asc"])[0] == "desc":
            rows = rows[::-1]
        return 200, {}, {"data": rows[:limit]}

    def start(self) -> str:
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                status, headers, body = mock.handle(parse_qs(urlparse(self.path).query))
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
