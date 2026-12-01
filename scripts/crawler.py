
import json
import time
import os
from pathlib import Path
from collections import deque
from urllib.parse import urljoin, urlparse, urldefrag
from urllib.robotparser import RobotFileParser

import requests
import trafilatura
from bs4 import BeautifulSoup

BASE_URL = "https://ais.gov.bd"

START_URLS = [
    "https://ais.gov.bd/views/ekrishi",
    "https://ais.gov.bd/views/krishi-kotha",
]

# Number of pages to attempt per execution.
# Set None to crawl until the queue is empty.
MAX_PAGES = 500

DELAY = 2

OUTPUT_FILE = Path("data/ais_data.json")
STATE_FILE = Path("data/crawl_state.json")

HEADERS = {
    "User-Agent": "AISResearchCrawler/1.0"
}

session = requests.Session()
session.headers.update(HEADERS)

# Temporary workaround for your existing SSL issue.
# Use proper certificate verification in production.
session.verify = False

robots = RobotFileParser()
robots.set_url(f"{BASE_URL}/robots.txt")

response = session.get(
    f"{BASE_URL}/robots.txt",
    timeout=20
)

if response.status_code == 404:
    print("robots.txt not found. Continuing crawl.")
    robots.parse([])
else:
    response.raise_for_status()
    robots.parse(response.text.splitlines())


def is_valid_url(url):
    parsed = urlparse(url)

    return (
        parsed.scheme == "https"
        and parsed.hostname == "ais.gov.bd"
        and parsed.path.startswith(("/pages/", "/views/"))
    )


def normalize_url(url):
    url, _ = urldefrag(url)
    return url


def load_json(path, default):
    if not path.exists():
        return default

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    # Write to a temporary file before replacing
    # the previous version.
    temp_path = path.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    os.replace(temp_path, path)


def crawl():

    # Load previously saved articles.
    existing_data = load_json(OUTPUT_FILE, [])

    # Dictionary prevents duplicate article URLs.
    articles = {
        item["url"]: item
        for item in existing_data
    }

    # Load previous crawl progress.
    state = load_json(STATE_FILE, {})

    visited = set(state.get("visited", []))

    queue = deque(dict.fromkeys(
        state.get("queue", START_URLS)
    ))

    # Retry failed URLs on the next execution.
    previous_failed = state.get("failed", [])

    for url in previous_failed:
        if url not in visited and url not in queue:
            queue.append(url)

    queued = set(queue)
    failed = set()

    processed = 0

    print(f"Existing articles: {len(articles)}")
    print(f"Already visited: {len(visited)}")
    print(f"Pending URLs: {len(queue)}")

    def save_progress():
        save_json(
            OUTPUT_FILE,
            list(articles.values())
        )

        save_json(
            STATE_FILE,
            {
                "visited": sorted(visited),
                "queue": list(queue),
                "failed": sorted(failed)
            }
        )

    try:
        while queue and (
            MAX_PAGES is None or processed < MAX_PAGES
        ):

            url = normalize_url(queue.popleft())
            queued.discard(url)

            if url in visited or not is_valid_url(url):
                continue

            if not robots.can_fetch(
                HEADERS["User-Agent"], url
            ):
                print(f"Blocked by robots.txt: {url}")
                visited.add(url)
                continue

            print(f"Crawling: {url}")

            processed += 1

            try:
                response = session.get(url, timeout=20)
                response.raise_for_status()

                if "text/html" in response.headers.get(
                    "Content-Type", ""
                ):
                    soup = BeautifulSoup(
                        response.content,
                        "html.parser"
                    )

                    title = (
                        soup.title.get_text(" ", strip=True)
                        if soup.title else ""
                    )

                    content = trafilatura.extract(
                        response.text,
                        include_tables=True,
                        favor_recall=True
                    )

                    # Save article pages only.
                    if (
                        urlparse(url).path.startswith("/pages/")
                        and content
                    ):
                        is_new = url not in articles

                        articles[url] = {
                            "url": url,
                            "title": title,
                            "content": content
                        }

                        if is_new:
                            print(f"New article: {title}")
                        else:
                            print(f"Updated article: {title}")

                    # Discover more URLs, including pagination.
                    for link in soup.find_all("a", href=True):

                        next_url = normalize_url(
                            urljoin(url, link["href"])
                        )

                        if (
                            is_valid_url(next_url)
                            and next_url not in visited
                            and next_url not in queued
                        ):
                            queue.append(next_url)
                            queued.add(next_url)

                # Mark visited only after successful processing.
                visited.add(url)

            except requests.RequestException as e:
                print(f"Error: {url} -> {e}")
                failed.add(url)

            # Save periodically.
            if processed % 10 == 0:
                save_progress()
                print(
                    f"Progress saved: "
                    f"{len(articles)} articles, "
                    f"{len(queue)} pending URLs"
                )

            time.sleep(DELAY)

    finally:
        # Preserve progress even on interruption.
        save_progress()

    print("\nCrawl finished!")
    print(f"Total saved articles: {len(articles)}")
    print(f"Total visited URLs: {len(visited)}")
    print(f"Pending URLs: {len(queue)}")
    print(f"Failed URLs: {len(failed)}")
    print(f"Output: {OUTPUT_FILE}")
    print(f"State: {STATE_FILE}")


if __name__ == "__main__":
    crawl()
