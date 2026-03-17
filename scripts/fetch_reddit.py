from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests
import yaml
from dotenv import load_dotenv


TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
SEARCH_URL_TEMPLATE = "https://oauth.reddit.com/r/{subreddit}/search"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch recent Reddit submissions for Uber/Lyft distracted-driving research."
    )
    parser.add_argument(
        "--config",
        default="config/queries.yaml",
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--output",
        default="output/raw_posts.csv",
        help="CSV file where raw Reddit submissions will be written.",
    )
    return parser.parse_args()


def load_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def build_session() -> requests.Session:
    load_dotenv()

    client_id = require_env("REDDIT_CLIENT_ID")
    client_secret = require_env("REDDIT_CLIENT_SECRET")
    user_agent = require_env("REDDIT_USER_AGENT")

    auth = requests.auth.HTTPBasicAuth(client_id, client_secret)
    data = {"grant_type": "client_credentials"}
    headers = {"User-Agent": user_agent}

    response = requests.post(
        TOKEN_URL,
        auth=auth,
        data=data,
        headers=headers,
        timeout=30,
    )
    response.raise_for_status()

    token = response.json()["access_token"]

    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"bearer {token}",
            "User-Agent": user_agent,
        }
    )
    return session


def isoformat_utc(timestamp: float | int) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def build_cutoff(months_back: int) -> datetime:
    # Approximate month windows are fine for this research use case.
    return datetime.now(timezone.utc) - timedelta(days=30 * months_back)


def search_subreddit(
    session: requests.Session,
    *,
    subreddit: str,
    query: str,
    cutoff_ts: float,
    limit_per_request: int,
    max_pages: int,
    time_filter: str,
    sleep_seconds: float,
) -> list[dict[str, Any]]:
    posts: list[dict[str, Any]] = []
    after_token: str | None = None

    for _ in range(max_pages):
        params: dict[str, Any] = {
            "q": query,
            "sort": "new",
            "limit": limit_per_request,
            "type": "link",
            "t": time_filter,
        }

        if subreddit != "all":
            params["restrict_sr"] = 1

        if after_token:
            params["after"] = after_token

        response = session.get(
            SEARCH_URL_TEMPLATE.format(subreddit=subreddit),
            params=params,
            timeout=30,
        )
        response.raise_for_status()

        payload = response.json()
        children = payload.get("data", {}).get("children", [])
        if not children:
            break

        saw_older_post = False
        for child in children:
            data = child.get("data", {})
            created_utc = data.get("created_utc")
            if not created_utc:
                continue

            if created_utc < cutoff_ts:
                saw_older_post = True
                continue

            posts.append(data)

        after_token = payload.get("data", {}).get("after")
        if not after_token or saw_older_post:
            break

        time.sleep(sleep_seconds)

    return posts


def normalize_post(post: dict[str, Any], brand: str, subreddit: str, query: str) -> dict[str, Any]:
    permalink = post.get("permalink", "")
    return {
        "id": post.get("id", ""),
        "fullname": post.get("name", ""),
        "brand": brand,
        "search_subreddit": subreddit,
        "search_query": query,
        "title": post.get("title", ""),
        "selftext": post.get("selftext", ""),
        "author": post.get("author", ""),
        "subreddit": post.get("subreddit", ""),
        "created_utc": int(post.get("created_utc", 0)),
        "created_iso": isoformat_utc(post.get("created_utc", 0)),
        "score": post.get("score", 0),
        "num_comments": post.get("num_comments", 0),
        "permalink": f"https://www.reddit.com{permalink}" if permalink else "",
        "url": post.get("url", ""),
    }


def write_csv(path: str, rows: list[dict[str, Any]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "id",
        "fullname",
        "brand",
        "search_subreddit",
        "search_query",
        "title",
        "selftext",
        "author",
        "subreddit",
        "created_utc",
        "created_iso",
        "score",
        "num_comments",
        "permalink",
        "url",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    months_back = int(config["months_back"])
    cutoff = build_cutoff(months_back)
    cutoff_ts = cutoff.timestamp()
    time_filter = "year" if months_back <= 12 else "all"

    limit_per_request = int(config.get("limit_per_request", 100))
    max_pages = int(config.get("max_pages_per_query", 10))
    sleep_seconds = float(config.get("request_sleep_seconds", 1.0))

    session = build_session()

    deduped: dict[str, dict[str, Any]] = {}

    for brand, brand_config in config["brands"].items():
        queries = brand_config["queries"]
        for subreddit in config["subreddits"]:
            for query in queries:
                print(f"Searching brand={brand} subreddit={subreddit} query={query}")
                try:
                    results = search_subreddit(
                        session,
                        subreddit=subreddit,
                        query=query,
                        cutoff_ts=cutoff_ts,
                        limit_per_request=limit_per_request,
                        max_pages=max_pages,
                        time_filter=time_filter,
                        sleep_seconds=sleep_seconds,
                    )
                except requests.HTTPError as exc:
                    print(f"Skipping failed query: {exc}", file=sys.stderr)
                    continue

                for post in results:
                    normalized = normalize_post(post, brand, subreddit, query)
                    if normalized["id"]:
                        deduped.setdefault(normalized["id"], normalized)

    rows = sorted(deduped.values(), key=lambda row: row["created_utc"], reverse=True)
    write_csv(args.output, rows)

    print(f"Wrote {len(rows)} unique submissions to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
