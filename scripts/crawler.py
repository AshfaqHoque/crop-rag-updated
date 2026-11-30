
import json
import time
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

MAX_PAGES = 50
DELAY = 2
OUTPUT_FILE = "data/ais_data.json"

HEADERS = {
    "User-Agent": "AISResearchCrawler/1.0"
}

session = requests.Session()
session.headers.update(HEADERS)
session.verify = False

robots = RobotFileParser()
robots.set_url(f"{BASE_URL}/robots.txt")

response = session.get(f"{BASE_URL}/robots.txt", timeout=20)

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


def crawl():
    queue = deque(START_URLS)
    visited = set()
    data = []

    while queue and len(visited) < MAX_PAGES:
        url = queue.popleft()
        url, _ = urldefrag(url)

        if url in visited or not is_valid_url(url):
            continue

        visited.add(url)

        if not robots.can_fetch(HEADERS["User-Agent"], url):
            print(f"Blocked by robots.txt: {url}")
            continue

        print(f"Crawling: {url}")

        try:
            response = session.get(url, timeout=20)
            response.raise_for_status()

            if "text/html" not in response.headers.get(
                "Content-Type", ""
            ):
                continue

            soup = BeautifulSoup(response.content, "html.parser")

            title = (
                soup.title.get_text(" ", strip=True)
                if soup.title else ""
            )

            content = trafilatura.extract(
                response.text,
                include_tables=True,
                favor_recall=True
            )

            if urlparse(url).path.startswith("/pages/") and content:
                data.append({
                    "url": url,
                    "title": title,
                    "content": content
                })
                print(f"Saved: {title}")

            # Discover internal links
            for link in soup.find_all("a", href=True):
                next_url = urljoin(url, link["href"])
                next_url, _ = urldefrag(next_url)

                if is_valid_url(next_url) and next_url not in visited:
                    if next_url not in queue:
                        queue.append(next_url)

        except requests.RequestException as e:
            print(f"Error: {url} -> {e}")

        time.sleep(DELAY)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"\nCompleted! Saved {len(data)} articles.")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    crawl()
