"""Collect RAWG game records (NEW script, mirrors the collection step of analysis_original.R).

Usage:  RAWG_API_KEY=... python3 pipeline/collect_rawg.py raw_games.jsonl [pages]
The key is read from the environment only and is never written to disk or logged.
Not executed against the real API in this repository (api.rawg.io was unreachable
from the build environment); HTTP is mocked in tests.
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request

BASE = "https://api.rawg.io/api/games"
FIELDS = ("id", "name", "released", "rating", "ratings_count", "added", "playtime", "metacritic", "genres")


def fetch_page(page, key, opener=urllib.request.urlopen, page_size=40, timeout=30):
    qs = urllib.parse.urlencode({"key": key, "page": page, "page_size": page_size})
    try:
        with opener(f"{BASE}?{qs}", timeout=timeout) as r:
            if getattr(r, "status", 200) != 200:
                return None
            return json.load(r).get("results", [])
    except Exception as exc:  # network/HTTP error -> skip page (as the original script)
        # never print the URL: it contains the key
        print(f"page {page}: {type(exc).__name__}", file=sys.stderr)
        return None


def collect(out_path, pages=500, key=None, opener=urllib.request.urlopen, delay=0.2):
    key = key or os.environ.get("RAWG_API_KEY")
    if not key:
        raise SystemExit("RAWG_API_KEY is not set")
    n = 0
    seen = set()
    with open(out_path, "w", encoding="utf-8") as f:
        for p in range(1, pages + 1):
            for g in fetch_page(p, key, opener) or []:
                if g.get("id") in seen:
                    continue
                seen.add(g.get("id"))
                f.write(json.dumps({k: g.get(k) for k in FIELDS}, ensure_ascii=False) + "\n")
                n += 1
            time.sleep(delay)
    return n


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "raw_games.jsonl"
    pg = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    print(f"wrote {collect(out, pg)} records to {out}")
