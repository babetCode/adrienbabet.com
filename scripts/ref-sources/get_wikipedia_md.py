#!/usr/bin/env python3

"""
Download the Wikipedia articles the books link to and convert them to Markdown.

The articles are every wikipedia.org/wiki/... link in sites/**/*.md (outside _build). Links
to different sections of one article fetch it once. To add an article, link to it and rerun.

Pages come from Wikipedia's REST API (/api/rest_v1/page/html/<title>) as Parsoid HTML, in
which each formula keeps its TeX source, so math comes out as $...$ and $$...$$. (The
wikipedia-api package's text extracts drop formulas.) Each file records the revision it
was made from, so it can be cited by permalink.

    static/data/ref-sources/wikipedia/
        html-source-cache/    raw pages as downloaded; a cached page is not fetched again
        md-files/             one Markdown file per article, plus index.md
        download-report.json  which articles worked

Files are named by the title in the link, with spaces as underscores: Euclid's_lemma.md.
Articles on another language's Wikipedia get a prefix: fr.Lemme_d'Euclide.md.

Usage:
    uv run scripts/ref-sources/get_wikipedia_md.py             # download what is not cached, convert all
    uv run scripts/ref-sources/get_wikipedia_md.py --refresh   # download everything again

Exits with status 1 if any article failed.
"""

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path
from urllib.parse import quote, unquote, urldefrag, urljoin

import pypandoc
import requests
from bs4 import BeautifulSoup, NavigableString
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REPO = (
    Path(__file__).resolve().parents[2]
)  # scripts/ref-sources/ -> scripts/ -> repo root
SITES = REPO / "sites"
ROOT = REPO / "static" / "data" / "ref-sources" / "wikipedia"
CACHE_DIR = ROOT / "html-source-cache"
MD_DIR = ROOT / "md-files"
REPORT_FILE = ROOT / "download-report.json"

REQUEST_DELAY = 1.0  # seconds between downloads, to be polite to Wikimedia

# Wikimedia asks for a descriptive User-Agent and blocks generic library defaults.
HEADERS = {
    "User-Agent": "RefSourcesMarkdownDownloader/1.0 (static-site reference archive; python-requests)"
}

# A link to a Wikipedia article: the language and the title, which may hold balanced
# parentheses, as in Tree_(abstract_data_type), and ends before any #fragment.
# tests/check.mjs repeats this pattern, so change both together.
WIKI_LINK = re.compile(
    r"https?://([a-z-]+)\.(?:m\.)?wikipedia\.org/wiki/((?:[^\s()<>\[\]\"'#]|\([^\s()<>\[\]\"']*\))+)"
)

# Parts of a Parsoid page that are not article content.
DROP = (
    "style, link, script, meta, noscript, "
    ".navbox, .navbox-styles, .vertical-navbox, .sidebar, .navigation-not-searchable, "
    ".ambox, .metadata, .noprint, .mw-empty-elt, .shortdescription, "
    ".sistersitebox, .portalbox, [role=navigation]"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def name_of(lang, title):
    """The file name (without extension) for an article. tests/check.mjs repeats this."""
    title = unquote(title).replace(" ", "_").replace("/", "%2F")
    return title if lang == "en" else f"{lang}.{title}"


def read_articles():
    """The articles the books link to, as {name: (lang, title)}, in order of first link."""
    articles = {}
    pages = sorted(
        p for p in SITES.rglob("*.md") if "_build" not in p.relative_to(SITES).parts
    )
    for page in pages:
        for lang, raw in WIKI_LINK.findall(page.read_text(encoding="utf-8")):
            title = unquote(raw).replace(" ", "_")
            articles.setdefault(name_of(lang, title), (lang, title))
    if not articles:
        raise SystemExit(f"No wikipedia.org/wiki links in {SITES}/**/*.md")
    return articles


def article_url(lang, title):
    return f"https://{lang}.wikipedia.org/wiki/{quote(title, safe='()_,:;!*$@-.~')}"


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


def fetch_html(name, lang, title, session, refresh):
    """Return the page's Parsoid HTML, from the cache if it is there. Second value: was it downloaded?"""
    cache_file = CACHE_DIR / f"{name}.html"
    if cache_file.exists() and not refresh:
        return cache_file.read_text(encoding="utf-8"), False

    # The API follows redirects, so a link to a redirect gets the target article.
    api = f"https://{lang}.wikipedia.org/api/rest_v1/page/html/{quote(title, safe='')}"
    response = session.get(api, timeout=45)
    response.raise_for_status()
    response.encoding = "utf-8"
    cache_file.write_text(response.text, encoding="utf-8")
    return response.text, True


def replace_math(body):
    """Swap each MathML formula for its TeX source, as \\(...\\) or \\[...\\] text for pandoc to read."""
    for math in body.select("math"):
        try:
            tex = json.loads(math.get("data-mw", ""))["body"]["extsrc"].strip()
        except (ValueError, KeyError, TypeError):
            tex = math.get("alttext", "").strip()
            tex = re.sub(r"^\{\\displaystyle (.*)\}$", r"\1", tex, flags=re.DOTALL)
        if not tex:
            math.decompose()
            continue
        block = (
            "mwe-math-element-block" in (math.get("class") or [])
            or math.get("display") == "block"
        )
        math.replace_with(NavigableString(f"\\[{tex}\\]" if block else f"\\({tex}\\)"))


def rewrite_links(body, page_url, names):
    """Keep in-page anchors, point links between our articles at their .md files, make the rest absolute."""
    page = urldefrag(page_url)[0]
    base = page.rsplit("/wiki/", 1)[0] + "/wiki/"
    for element in body.find_all(["a", "img"]):
        attribute = "href" if element.name == "a" else "src"
        value = element.get(attribute)
        if not value or value.startswith("#"):
            continue

        absolute = urljoin(base, value)  # Parsoid links are ./Title, relative to /wiki/
        if element.name == "a":
            target, fragment = urldefrag(absolute)
            if unquote(target) == unquote(page):
                absolute = f"#{fragment}" if fragment else page
            elif match := WIKI_LINK.fullmatch(target):
                name = name_of(*match.groups())
                if name in names:
                    absolute = f"{quote(name)}.md" + (
                        f"#{fragment}" if fragment else ""
                    )
        element[attribute] = absolute


def simplify(soup, body):
    """Reduce Parsoid markup to what Markdown can say, so pandoc writes little raw HTML."""
    # A figure becomes its image, captioned by its alt text.
    for figure in body.find_all("figure"):
        img = figure.find("img")
        caption = figure.find("figcaption")
        if img is None:
            figure.decompose()
            continue
        alt = caption.get_text(" ", strip=True) if caption else img.get("alt", "")
        image = soup.new_tag("img", src=img["src"].split("?")[0], alt=alt)
        paragraph = soup.new_tag("p")
        paragraph.append(image)
        figure.replace_with(paragraph)

    # A citation marker [1] is a link in the text, not a raw <sup>.
    for sup in body.find_all("sup"):
        links = sup.find_all("a")
        if links and all(a.get("href", "").startswith("#cite_note") for a in links):
            sup.unwrap()

    # Sections and wrapper divs only add noise. Parsoid gives nearly every element an id
    # (mwAB, mw-reference-text-...) that nothing links to; the rest are link targets,
    # such as a footnote's cite_note-4.
    for element in body.find_all(["section", "div"]):
        element.unwrap()
    for element in body.find_all(id=True):
        if element["id"].startswith("mw"):
            del element["id"]
    # A span with an id becomes an empty anchor before its text, so the text stays Markdown.
    for span in body.find_all("span"):
        if span.get("id"):
            span.insert_before(soup.new_tag("span", id=span["id"]))
        span.unwrap()

    keep = {
        "a": {"href"},
        "img": {"src", "alt"},
        "td": {"colspan", "rowspan"},
        "th": {"colspan", "rowspan"},
        "ol": {"start"},
    }
    for element in body.find_all(True):
        allowed = keep.get(element.name, set()) | {"id"}
        element.attrs = {k: v for k, v in element.attrs.items() if k in allowed}


def make_markdown(html, name, lang, title, names):
    """Convert a Wikipedia article's Parsoid HTML to Markdown."""
    soup = BeautifulSoup(html, "html.parser")

    page_title = (
        soup.title.get_text(strip=True) if soup.title else title.replace("_", " ")
    )
    canonical = article_url(lang, page_title.replace(" ", "_"))

    revision = None
    if match := re.search(
        r"/revision/(\d+)", soup.html.get("about", "") if soup.html else ""
    ):
        revision = match.group(1)
    modified_tag = soup.find("meta", attrs={"property": "dc:modified"})
    modified = modified_tag.get("content") if modified_tag else None

    body = soup.body
    if body is None:
        raise ValueError("The page has no <body>.")

    for element in body.select(DROP):
        element.decompose()

    replace_math(body)
    rewrite_links(body, canonical, names)

    simplify(soup, body)

    content = pypandoc.convert_text(
        body.decode_contents(),
        "gfm-tex_math_gfm+tex_math_dollars",  # math as $...$ and $$...$$, as MyST reads it
        format="html+tex_math_single_backslash",  # replace_math wrote it as \\(...\\) and \\[...\\]
        extra_args=[
            "--wrap=none",
            "--mathjax",
        ],  # --mathjax keeps TeX in tables left as HTML
    )
    content = re.sub(r"\n{3,}", "\n\n", content).strip()

    frontmatter = [
        "---",
        f"title: {json.dumps(page_title, ensure_ascii=False)}",
        f"source: {canonical}",
    ]
    if revision:
        frontmatter.append(f"revision: {revision}")
        frontmatter.append(
            f"permalink: https://{lang}.wikipedia.org/w/index.php?oldid={revision}"
        )
    if modified:
        frontmatter.append(f"last_modified: {modified}")
    frontmatter.append("license: CC BY-SA 4.0 (Wikipedia contributors)")
    frontmatter.append("---")

    return (
        "\n".join(frontmatter) + "\n\n" + content + "\n",
        page_title,
        canonical,
        revision,
    )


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

    articles = read_articles()
    session = make_session()

    successful = []
    failed = []
    need_delay = False

    logger.info(
        "Articles: %d (from links in %s)", len(articles), SITES.relative_to(REPO)
    )

    for index, (name, (lang, title)) in enumerate(articles.items(), start=1):
        logger.info("[%d/%d] %s", index, len(articles), name)

        try:
            if need_delay:
                time.sleep(REQUEST_DELAY)

            html, downloaded = fetch_html(name, lang, title, session, args.refresh)
            need_delay = downloaded

            markdown, page_title, url, revision = make_markdown(
                html, name, lang, title, articles
            )
            output_file = MD_DIR / f"{name}.md"
            output_file.write_text(markdown, encoding="utf-8")

            successful.append(
                {
                    "title": page_title,
                    "name": name,
                    "url": url,
                    "revision": revision,
                    "file": output_file.name,
                }
            )
            logger.info(
                "Saved %s (%s characters)%s",
                output_file.name,
                f"{len(markdown):,}",
                "" if downloaded else " [cached]",
            )

        except Exception as error:  # noqa: BLE001 - one bad article must not stop the batch; it is reported below
            failed.append(
                {"name": name, "url": article_url(lang, title), "error": str(error)}
            )
            logger.error("Failed: %s - %s", name, error)

    session.close()

    index_lines = [
        "# Wikipedia",
        "",
        f"Total articles: {len(successful)}",
        "",
        *(
            f"- [{article['title']}](<{article['file']}>)"
            for article in sorted(successful, key=lambda a: a["title"].lower())
        ),
    ]
    (MD_DIR / "index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    REPORT_FILE.write_text(
        json.dumps(
            {"successful": successful, "failed": failed, "total": len(articles)},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    logger.info("Done: %d succeeded, %d failed", len(successful), len(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
