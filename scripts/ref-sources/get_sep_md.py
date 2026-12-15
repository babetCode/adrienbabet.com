#!/usr/bin/env python3

"""
Download Stanford Encyclopedia of Philosophy articles and convert them to Markdown.

The articles are the Stanford Encyclopedia entries cited in refs.bib: every url = {...}
that points into plato.stanford.edu/archives/. Those are dated archive URLs, so they do not
change when SEP publishes a new edition. To add an article, cite it in refs.bib and rerun.

    static/data/ref-sources/sep/
        html-source-cache/    raw pages as downloaded; a cached page is not fetched again
        md-files/             one Markdown file per article, plus index.md
        download-report.json  which articles worked

Usage:
    uv run scripts/ref-sources/get_sep_md.py             # download what is not cached, convert all
    uv run scripts/ref-sources/get_sep_md.py --refresh   # download everything again

Exits with status 1 if any article failed.
"""

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse

import pypandoc
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REPO = Path(__file__).resolve().parents[2]  # scripts/ref-sources/ -> scripts/ -> repo root
ROOT = REPO / "static" / "data" / "ref-sources" / "sep"
REFS_FILE = REPO / "refs.bib"
CACHE_DIR = ROOT / "html-source-cache"
MD_DIR = ROOT / "md-files"
REPORT_FILE = ROOT / "download-report.json"

REQUEST_DELAY = 1.5  # seconds between downloads, to be polite to the SEP server

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SEPMarkdownDownloader/2.0)"}

# A url field of refs.bib that points into SEP's dated archive.
BIB_URL = re.compile(r"\burl\s*=\s*\{(https://plato\.stanford\.edu/archives/[^}\s]+)\}")

# Matches a link to another SEP entry, in the current or an archived edition.
ENTRY_LINK = re.compile(
    r"^https://plato\.stanford\.edu/(?:archives/[^/]+/)?entries/([^/]+)/?$"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def read_urls():
    """The archived SEP URLs cited in refs.bib, in order, without repeats."""
    urls = list(dict.fromkeys(BIB_URL.findall(REFS_FILE.read_text(encoding="utf-8"))))
    if not urls:
        raise SystemExit(f"No plato.stanford.edu/archives URLs in {REFS_FILE}")
    return urls


def get_slug(url):
    """Get the article slug from its URL."""
    return urlparse(url).path.rstrip("/").split("/")[-1]


def make_session():
    """A session that retries transient failures with backoff."""
    session = requests.Session()
    session.headers.update(HEADERS)
    retry = Retry(
        total=4,
        backoff_factor=2,
        status_forcelist=(429, 500, 502, 503, 504),
        respect_retry_after_header=True,
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def fetch_html(url, session, refresh):
    """Return the page's HTML, from the cache if it is there. Second value: was it downloaded?"""
    cache_file = CACHE_DIR / f"{get_slug(url)}.html"
    if cache_file.exists() and not refresh:
        return cache_file.read_text(encoding="utf-8"), False

    response = session.get(url, timeout=45)
    response.raise_for_status()
    response.encoding = "utf-8"
    cache_file.write_text(response.text, encoding="utf-8")
    return response.text, True


def rewrite_links(article, page_url, slugs):
    """Keep in-page anchors, point links between our articles at their .md files, make the rest absolute."""
    for element in article.find_all(["a", "img"]):
        attribute = "href" if element.name == "a" else "src"
        value = element.get(attribute)
        if not value:
            continue

        # An anchor within the article stays one.
        if value.startswith("#"):
            continue

        absolute = urljoin(page_url, value)

        if element.name == "a":
            target, fragment = urldefrag(absolute)
            match = ENTRY_LINK.match(target)
            if match and match.group(1) in slugs:
                absolute = f"{match.group(1)}.md" + (f"#{fragment}" if fragment else "")

        element[attribute] = absolute


def make_markdown(html, url, slugs):
    """Convert an SEP article's HTML to Markdown."""
    soup = BeautifulSoup(html, "html.parser")

    title_tag = soup.find("meta", attrs={"name": "citation_title"})
    title = title_tag.get("content") if title_tag else None
    if not title:
        h1 = soup.select_one("#aueditable h1")
        title = h1.get_text(" ", strip=True) if h1 else get_slug(url)

    modified_tag = soup.find("meta", attrs={"name": "DCTERMS.modified"})
    modified = modified_tag.get("content") if modified_tag else None

    article = soup.select_one("#aueditable")
    if article is None:
        raise ValueError("Could not find the #aueditable article container.")

    for element in article.select("script, style, noscript"):
        element.decompose()

    rewrite_links(article, url, slugs)

    # Wrapper divs and anchorless spans only add noise; spans with an id are link targets.
    for element in article.find_all("div"):
        element.unwrap()
    for element in article.find_all("span"):
        if not element.get("id"):
            element.unwrap()

    html_fragment = article.decode_contents()

    content = pypandoc.convert_text(
        html_fragment,
        "gfm-tex_math_gfm+tex_math_dollars",  # math as $...$ and $$...$$, as MyST reads it
        format="html+tex_math_single_backslash",  # SEP writes math as \\(...\\) and \\[...\\]
        extra_args=["--wrap=none"],
    )
    content = re.sub(r"\n{3,}", "\n\n", content).strip()

    frontmatter = [
        "---",
        f"title: {json.dumps(title, ensure_ascii=False)}",
        f"source: {url}",
    ]
    if modified:
        frontmatter.append(f"last_modified: {modified}")
    frontmatter.append("---")

    return "\n".join(frontmatter) + "\n\n" + content + "\n", title


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="download every page again, ignoring the cache",
    )
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MD_DIR.mkdir(parents=True, exist_ok=True)

    urls = read_urls()
    slugs = {get_slug(url) for url in urls}
    session = make_session()

    successful = []
    failed = []
    need_delay = False

    logger.info("Articles: %d (from %s)", len(urls), REFS_FILE.name)

    for index, url in enumerate(urls, start=1):
        slug = get_slug(url)
        logger.info("[%d/%d] %s", index, len(urls), slug)

        try:
            if need_delay:
                time.sleep(REQUEST_DELAY)

            html, downloaded = fetch_html(url, session, args.refresh)
            need_delay = downloaded

            markdown, title = make_markdown(html, url, slugs)
            output_file = MD_DIR / f"{slug}.md"
            output_file.write_text(markdown, encoding="utf-8")

            successful.append(
                {"title": title, "slug": slug, "url": url, "file": output_file.name}
            )
            logger.info(
                "Saved %s (%s characters)%s",
                output_file.name,
                f"{len(markdown):,}",
                "" if downloaded else " [cached]",
            )

        except Exception as error:  # noqa: BLE001 - one bad article must not stop the batch; it is reported below
            failed.append({"url": url, "error": str(error)})
            logger.error("Failed: %s - %s", slug, error)

    session.close()

    index_lines = [
        "# Stanford Encyclopedia of Philosophy",
        "",
        f"Total articles: {len(successful)}",
        "",
        *(
            f"- [{article['title']}]({article['file']})"
            for article in sorted(successful, key=lambda a: a["title"].lower())
        ),
    ]
    (MD_DIR / "index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    REPORT_FILE.write_text(
        json.dumps(
            {"successful": successful, "failed": failed, "total": len(urls)},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    logger.info("Done: %d succeeded, %d failed", len(successful), len(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
