"""Rate-limited discovery and extraction from the public Logituit website."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile
from time import monotonic, sleep
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser
from xml.etree import ElementTree

from bs4 import BeautifulSoup
import requests

from rag import ROOT

HOST = "logituit.com"
ORIGIN = f"https://{HOST}"
AGENT = "LogituitInterviewResearchBot"
MAX_BYTES = 2_000_000
MAX_SITEMAPS = 32
SITEMAPS = ("/wp-sitemap.xml", "/sitemap_index.xml", "/sitemap.xml")
EXCLUDED_PATHS = {"/wp-admin", "/wp-json", "/wp-login.php", "/xmlrpc.php", "/feed", "/author",
                  "/wp-content", "/wp-includes", "/tag", "/cdn-cgi"}
CONTENT_TAGS = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "dt", "dd", "blockquote", "td"]
BOILERPLATE = (
    "header, footer, nav, aside, script, style, noscript, form, dialog, svg, template, "
    "[role=navigation], [role=dialog], [aria-hidden=true], [hidden], "
    ".elementor-location-header, .elementor-location-footer, .wpforms-container, "
    ".elementor-popup-modal, .cmplz-cookiebanner, .cookie-banner, .post-navigation, .related-posts"
)


def site_url(raw: str, base: str = ORIGIN, kind: str = "page") -> str | None:
    try:
        parts = urlsplit(urljoin(base, raw))
    except ValueError:
        return None
    if parts.scheme not in {"http", "https"} or parts.netloc.lower() not in {HOST, f"www.{HOST}"}:
        return None
    path = re.sub(r"/{2,}", "/", parts.path) or "/"
    if kind == "page":
        lower = path.lower().rstrip("/")
        if any(lower == prefix or lower.startswith(prefix + "/") for prefix in EXCLUDED_PATHS):
            return None
        if re.search(r"\.[a-z0-9]{2,5}/?$", lower) and not lower.endswith((".html", ".htm")):
            return None
        if not Path(path).suffix:
            path = path.rstrip("/") + "/"
    query = urlencode(sorted(
        (name, value) for name, value in parse_qsl(parts.query)
        if name in {"page", "paged"} and value.isdigit()
    ))
    return urlunsplit(("https", HOST, path, query, ""))


def clean(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def extract_html(body: str, url: str) -> tuple[dict, list[str]]:
    soup = BeautifulSoup(body, "html.parser")
    links = list(dict.fromkeys(
        candidate for anchor in soup.find_all("a", href=True)
        if (candidate := site_url(anchor["href"], url))
    ))
    canonical = soup.select_one('link[rel="canonical"][href]')
    canonical_url = site_url(canonical["href"], url) if canonical else None
    if urlsplit(url).query:
        canonical_url = url
    title = clean(soup.title.get_text(" ", strip=True)) if soup.title else url
    for element in soup.select(BOILERPLATE):
        element.decompose()
    content = soup.select_one("main, [role=main], #content, .site-content") or soup.body or soup
    sections: list[dict] = []
    paragraph_buffer = []
    heading = "Overview"
    seen = set()

    def flush():
        if paragraph_buffer:
            sections.append({"heading": heading, "text": "\n".join(paragraph_buffer)})
            paragraph_buffer.clear()

    for element in content.find_all(CONTENT_TAGS):
        if element.find_parent(CONTENT_TAGS):
            continue
        text = clean(element.get_text(" ", strip=True))
        if not text or len(text) > 20000:
            continue
        if element.name.startswith("h"):
            flush()
            heading = text
        elif len(text) >= 15 and text.casefold() not in seen and not text.startswith("All rights reserved"):
            paragraph_buffer.append(text)
            seen.add(text.casefold())
    flush()
    return {"url": canonical_url or url, "title": title, "sections": sections}, links


class Crawler:
    def __init__(self, delay: float):
        self.delay = max(delay, 0.5)
        self.last_request = 0.0
        self.session = requests.Session()
        self.session.headers["User-Agent"] = AGENT
        self.robots = RobotFileParser()
        self.events: dict[str, str] = {}

    def fetch(self, url: str, kind: str) -> tuple[str, bytes, str, int]:
        for _ in range(6):
            if kind != "robots" and not self.robots.can_fetch(AGENT, url):
                raise ValueError("disallowed_by_robots")
            sleep(max(0, self.delay - (monotonic() - self.last_request)))
            self.last_request = monotonic()
            with self.session.get(url, timeout=(6, 18), allow_redirects=False, stream=True) as response:
                if response.is_redirect:
                    candidate = site_url(response.headers.get("Location", ""), url, kind)
                    if not candidate or candidate == url:
                        raise ValueError("unsupported_redirect")
                    url = candidate
                    continue
                if kind == "robots" and response.status_code == 404:
                    return url, b"", "text/plain", 404
                if not response.ok:
                    raise ValueError(f"http_{response.status_code}")
                data = bytearray()
                for chunk in response.iter_content(64 * 1024):
                    data.extend(chunk)
                    if len(data) > MAX_BYTES:
                        raise ValueError("body_limit")
                return url, bytes(data), response.headers.get("Content-Type", ""), response.status_code
        raise ValueError("redirect_limit")

    def discover(self, seeds: list[str], allow_sitemaps: bool) -> list[str]:
        _, robots, _, status = self.fetch(f"{ORIGIN}/robots.txt", "robots")
        self.events[f"{ORIGIN}/robots.txt"] = f"http_{status}"
        self.robots.parse(robots.decode("utf-8-sig", errors="replace").splitlines())
        crawl_delay = self.robots.crawl_delay(AGENT) or self.robots.crawl_delay("*") or 0
        request_rate = self.robots.request_rate(AGENT) or self.robots.request_rate("*")
        rate_delay = request_rate.seconds / request_rate.requests if request_rate and request_rate.requests else 0
        self.delay = max(self.delay, crawl_delay, rate_delay)
        if not allow_sitemaps:
            return seeds
        sitemap_queue = deque(
            candidate for raw in [*(self.robots.site_maps() or []), *SITEMAPS]
            if (candidate := site_url(raw, kind="sitemap"))
        )
        visited = set()
        while sitemap_queue and len(visited) < MAX_SITEMAPS:
            sitemap = sitemap_queue.popleft()
            if sitemap in visited:
                continue
            visited.add(sitemap)
            try:
                final, data, _, _ = self.fetch(sitemap, "sitemap")
                # Sitemap XML needs neither entities nor a document type.
                if re.search(rb"<!DOCTYPE|<!ENTITY", data, re.IGNORECASE):
                    raise ValueError("unsupported_sitemap_xml")
                tree = ElementTree.fromstring(data)
                tag = tree.tag.rsplit("}", 1)[-1]
                if tag not in {"urlset", "sitemapindex"}:
                    raise ValueError("unsupported_sitemap_xml")
                kind = "sitemap" if tag == "sitemapindex" else "page"
                self.events[sitemap] = tag
                for node in tree.findall(".//{*}loc"):
                    candidate = site_url((node.text or "").strip(), final, kind)
                    if candidate:
                        (sitemap_queue if kind == "sitemap" else seeds).append(candidate)
            except (ValueError, ElementTree.ParseError, requests.RequestException) as error:
                self.events[sitemap] = error_code(error)
        if any(url not in visited for url in sitemap_queue):
            self.events["sitemap_discovery_budget"] = "limit_reached"
        return list(dict.fromkeys(seeds))

    def crawl(self, seeds: list[str], page_limit: int, allow_sitemaps: bool) -> dict:
        queue = deque(self.discover(seeds, allow_sitemaps))
        scheduled = set(queue)
        visited, known_urls, fingerprints = set(), set(), set()
        pages = []
        while queue and len(visited) < page_limit:
            url = queue.popleft()
            if url in visited:
                continue
            visited.add(url)
            try:
                final, body, media_type, _ = self.fetch(url, "page")
                if "text/html" not in media_type.lower() and "application/xhtml+xml" not in media_type.lower():
                    self.events[url] = "unsupported_content_type"
                    continue
                parsed, links = extract_html(BeautifulSoup(body, "html.parser").decode(), final)
                for discovered in links:
                    if discovered not in scheduled:
                        scheduled.add(discovered)
                        queue.append(discovered)
                text = "\n".join(part["text"] for part in parsed["sections"])
                digest = sha256(text.casefold().encode()).hexdigest()
                if len(text) < 60:
                    self.events[url] = "thin_content"
                elif parsed["url"] in known_urls or digest in fingerprints:
                    self.events[url] = "duplicate_content"
                else:
                    known_urls.add(parsed["url"])
                    fingerprints.add(digest)
                    pages.append(parsed)
                    self.events[url] = "indexed"
            except (ValueError, requests.RequestException) as error:
                self.events[url] = error_code(error)
                if self.events[url] == "http_429":
                    sleep(max(self.delay, 5.0))
        return {
            "source_type": "live_html_crawl",
            "collected_on": date.today().isoformat(),
            "coverage": {"page_attempts": len(visited), "discovered_pages": len(scheduled),
                         "remaining_pages": len(queue), "outcomes": dict(Counter(self.events.values())),
                         "requests": self.events},
            "pages": pages,
        }


def error_code(error: Exception) -> str:
    if isinstance(error, requests.RequestException):
        return type(error).__name__
    if isinstance(error, ElementTree.ParseError):
        return "invalid_xml"
    return str(error)


def write_corpus(path: Path, corpus: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary_path = Path(file.name)
        json.dump(corpus, file, indent=2, ensure_ascii=False)
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-pages", type=int, default=350, help="Maximum HTML page attempts")
    parser.add_argument("--delay", type=float, default=0.85, help="Minimum seconds between requests")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "crawl.json")
    parser.add_argument("--skip-sitemaps", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.max_pages <= 2000:
        parser.error("--max-pages must be between 1 and 2000")
    if args.out.resolve() == (ROOT / "data" / "snapshot.json").resolve():
        parser.error("Choose a different output path to preserve the reference snapshot.")
    snapshot = json.loads((ROOT / "data" / "snapshot.json").read_text(encoding="utf-8"))
    seeds = list(dict.fromkeys([ORIGIN + "/", *(
        candidate for page in snapshot["pages"]
        if (candidate := site_url(page.get("related_url", page["url"])))
    )]))
    try:
        data = Crawler(args.delay).crawl(seeds, args.max_pages, not args.skip_sitemaps)
    except (ValueError, requests.RequestException) as error:
        parser.exit(2, f"Unable to read robots.txt safely ({error_code(error)}). The corpus was preserved.\n")
    if not data["pages"]:
        parser.exit(2, "The crawl produced no indexable pages. The corpus was preserved.\n")
    write_corpus(args.out, data)
    print(json.dumps({"indexed": len(data["pages"]), "output": str(args.out), **{
        key: value for key, value in data["coverage"].items() if key != "requests"
    }}, indent=2))


if __name__ == "__main__":
    main()
