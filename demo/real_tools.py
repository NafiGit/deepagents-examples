"""Live web tools for the real-model demo: web_search and fetch_page.

No API key needed, but a search key gives much better results. Search tries
Tavily (TAVILY_API_KEY), Brave (BRAVE_API_KEY), then the keyless fallbacks: Bing's
and DuckDuckGo's public result pages (often throttled for servers) and finally
Wikipedia's search API. Results that share no words with the query are dropped.
fetch_page downloads one public http(s) page and returns readable text.

Guard rails (this runs on a public server):
- only http/https, only public IPs (no localhost, private or link-local ranges),
  re-checked on every redirect, at most 3 redirects;
- 10 s timeout, 2 MB download cap, text clipped to 2,000 characters (FETCH_MAX_CHARS);
- per-run budgets on searches and fetches, enforced through RunBudget.
"""
from __future__ import annotations

import base64
import ipaddress
import os
import socket
import threading
import time
from urllib.parse import parse_qs, urljoin, urlparse

import httpx
from langchain_core.tools import tool
from lxml import html as lxml_html

UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/130.0 Safari/537.36")
HEADERS = {"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"}
MAX_BYTES = 2_000_000
MAX_CHARS = int(os.environ.get("FETCH_MAX_CHARS", "2000"))


def _client() -> httpx.Client:
    return httpx.Client(headers=HEADERS, timeout=10.0, follow_redirects=False)


# ---------------------------------------------------------------- budgets
class RunBudget:
    """Shared caps for one agent run. Tools call .spend(); past the cap they get a polite refusal."""

    def __init__(self, searches=6, fetches=6, seconds=200.0):
        self.left = {"search": searches, "fetch": fetches}
        self.deadline = time.monotonic() + seconds
        self.lock = threading.Lock()
        self.found: list[dict] = []  # every search hit and page read, for auto notes and the fallback report
        self.repeats = 0  # refused attempts to re-read a page already read in this run

    def exhausted(self) -> bool:
        """True once research should stop: time is up, or no searches and no fetches remain."""
        return self.time_left() <= 0 or (self.left["search"] <= 0 and self.left["fetch"] <= 0)

    def record(self, title: str, url: str, snippet: str, read: bool = False, excerpt: str = ""):
        with self.lock:
            for f in self.found:
                if f["url"] == url:
                    f["read"] = f["read"] or read
                    if excerpt:
                        f["excerpt"] = excerpt
                        f["title"] = f["title"] or title
                    return
            self.found.append({"title": title, "url": url, "snippet": snippet, "read": read, "excerpt": excerpt})

    def time_left(self) -> float:
        return self.deadline - time.monotonic()

    def spend(self, kind: str) -> str | None:
        with self.lock:
            if self.time_left() <= 0:
                return "Time budget used up. Stop researching and call write_file now with what you already have."
            if self.left[kind] <= 0:
                return f"No {kind} calls left in this run. Use what you already found; if nothing else is left, call write_file now."
            self.left[kind] -= 1
            return None


# ---------------------------------------------------------------- safety
def _public_host(host: str) -> bool:
    if os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
        # Behind an egress proxy the proxy resolves and connects; local DNS may return proxy-internal
        # addresses. The literal-host check in _looks_internal still applies.
        return True
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            return False
    return True


def _looks_internal(host: str) -> bool:
    h = host.lower().strip("[]")
    if h in ("localhost",) or h.endswith((".local", ".internal", ".localhost")):
        return True
    try:
        ip = ipaddress.ip_address(h)
        return not ip.is_global
    except ValueError:
        return False


def _check_url(url: str) -> str | None:
    p = urlparse(url)
    if p.scheme not in ("http", "https"):
        return "Only http and https links can be fetched."
    if not p.hostname or _looks_internal(p.hostname) or not _public_host(p.hostname):
        return "That address is not a public website."
    return None


def _get(url: str, params=None, headers=None) -> httpx.Response:
    """GET with manual, re-checked redirects and a size cap."""
    with _client() as c:
        if headers:
            c.headers.update(headers)
        for _ in range(4):
            err = _check_url(url)
            if err:
                raise ValueError(err)
            with c.stream("GET", url, params=params) as r:
                if r.is_redirect and r.headers.get("location"):
                    url, params = urljoin(str(r.url), r.headers["location"]), None
                    continue
                chunks, size = [], 0
                for chunk in r.iter_bytes():
                    size += len(chunk)
                    if size > MAX_BYTES:
                        break
                    chunks.append(chunk)
                r._content = b"".join(chunks)  # noqa: SLF001 - keep httpx decoding helpers
                return r
    raise ValueError("Too many redirects.")


# ---------------------------------------------------------------- search backends
def _bing_url(href: str) -> str:
    """Bing wraps results as /ck/a?...&u=a1<base64url>. Unwrap to the real link."""
    if "bing.com/ck/a" not in href:
        return href
    u = parse_qs(urlparse(href).query).get("u", [""])[0]
    if u.startswith("a1"):
        b = u[2:]
        try:
            return base64.urlsafe_b64decode(b + "=" * (-len(b) % 4)).decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            return href
    return href


def _search_bing(q: str, k: int):
    r = _get("https://www.bing.com/search", params={"q": q, "setlang": "en"})
    doc = lxml_html.fromstring(r.text)
    out = []
    for li in doc.xpath('//li[contains(@class,"b_algo")]'):
        a = li.xpath(".//h2/a")
        if not a:
            continue
        url = _bing_url(a[0].get("href", ""))
        if not url.startswith("http"):
            continue
        out.append({"title": a[0].text_content().strip(), "url": url,
                    "snippet": " ".join(li.xpath(".//p//text()")).strip()[:300]})
        if len(out) >= k:
            break
    return out


def _search_ddg(q: str, k: int):
    with _client() as c:
        r = c.post("https://html.duckduckgo.com/html/", data={"q": q})
    if r.status_code != 200:
        return []
    doc = lxml_html.fromstring(r.text)
    out = []
    for res in doc.xpath('//div[contains(@class,"result__body")]'):
        a = res.xpath('.//a[contains(@class,"result__a")]')
        if not a:
            continue
        href = a[0].get("href", "")
        if "uddg=" in href:
            href = parse_qs(urlparse(href).query).get("uddg", [href])[0]
        if not href.startswith("http"):
            continue
        snip = res.xpath('.//*[contains(@class,"result__snippet")]')
        out.append({"title": a[0].text_content().strip(), "url": href,
                    "snippet": snip[0].text_content().strip()[:300] if snip else ""})
        if len(out) >= k:
            break
    return out


def _search_tavily(q: str, k: int):
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        return []
    with httpx.Client(timeout=15.0) as c:
        r = c.post("https://api.tavily.com/search",
                   json={"query": q, "max_results": k},
                   headers={"Authorization": f"Bearer {key}"})
    r.raise_for_status()
    return [{"title": x.get("title", ""), "url": x.get("url", ""), "snippet": (x.get("content") or "")[:300]}
            for x in r.json().get("results", [])][:k]


def _search_brave(q: str, k: int):
    key = os.environ.get("BRAVE_API_KEY")
    if not key:
        return []
    with httpx.Client(timeout=15.0) as c:
        r = c.get("https://api.search.brave.com/res/v1/web/search", params={"q": q, "count": k},
                  headers={"X-Subscription-Token": key, "Accept": "application/json"})
    r.raise_for_status()
    return [{"title": x.get("title", ""), "url": x.get("url", ""),
             "snippet": lxml_html.fromstring(f"<p>{x.get('description') or ''}</p>").text_content()[:300]}
            for x in r.json().get("web", {}).get("results", [])][:k]


def _search_wikipedia(q: str, k: int):
    r = _get("https://en.wikipedia.org/w/api.php",
             params={"action": "query", "list": "search", "srsearch": q, "format": "json", "srlimit": k},
             headers={"User-Agent": "deepagents-examples-demo/1.0 (https://github.com/NafiGit/deepagents-examples)"})
    items = r.json().get("query", {}).get("search", [])
    clean = lambda s: lxml_html.fromstring(f"<p>{s}</p>").text_content() if s else ""  # noqa: E731
    return [{"title": x["title"], "url": "https://en.wikipedia.org/wiki/" + x["title"].replace(" ", "_"),
             "snippet": clean(x.get("snippet", ""))[:300]} for x in items]


BACKENDS = [("tavily", _search_tavily), ("brave", _search_brave), ("bing", _search_bing),
            ("duckduckgo", _search_ddg), ("wikipedia", _search_wikipedia)]


_STOP = {"what", "with", "that", "this", "from", "have", "does", "about", "which", "when", "where",
         "your", "their", "there", "into", "than", "then", "them", "they", "will", "would", "could",
         "should", "best", "most", "much", "many", "more", "some", "each", "other", "how", "why"}


def _relevant(q: str, hits):
    """Drop junk results: keep hits that mention at least one meaningful query word."""
    words = {w for w in "".join(ch.lower() if ch.isalnum() else " " for ch in q).split()
             if len(w) >= 4 and w not in _STOP}
    if not words:
        return hits
    need = min(2, len(words))
    keep = []
    for h in hits:
        hay = (h["title"] + " " + h["snippet"] + " " + h["url"]).lower()
        if sum(w in hay for w in words) >= need:
            keep.append(h)
    return keep


def search_web(q: str, k: int = 5):
    """Try each backend in order; Bing gets one retry because it sometimes serves unrelated results."""
    errors, loose = [], None
    plan = [b for b in BACKENDS if b[0] != "bing"]
    plan[2:2] = [b for b in BACKENDS if b[0] == "bing"] * 2  # tavily, brave, bing, bing, ddg, wikipedia
    for name, fn in plan:
        try:
            raw = fn(q, k)
        except Exception as e:  # noqa: BLE001 - try the next backend
            code = getattr(getattr(e, "response", None), "status_code", "")
            errors.append(f"{name}: {type(e).__name__}{' ' + str(code) if code else ''}")
            continue
        hits = _relevant(q, raw)
        if hits:
            failed = [x for x in errors if not x.endswith("no relevant results")]
            return (name + (f" after {'; '.join(failed)}" if failed else "")), hits
        if raw and loose is None:
            loose = (name, raw)
        errors.append(f"{name}: no relevant results")
    if loose:
        return loose[0] + ", low relevance", loose[1]
    return None, errors


# ---------------------------------------------------------------- text extraction
def page_text(raw: str) -> tuple[str, str]:
    doc = lxml_html.fromstring(raw)
    for bad in doc.xpath("//script|//style|//noscript|//svg|//nav|//footer|//header|//form|//aside"):
        bad.drop_tree()
    title = (doc.findtext(".//title") or "").strip()
    root = (doc.xpath("//main") or doc.xpath("//article") or doc.xpath("//body") or [doc])[0]
    lines = []
    for el in root.iter("h1", "h2", "h3", "h4", "p", "li", "pre", "td"):
        t = " ".join(el.text_content().split())
        if len(t) >= 25 or el.tag.startswith("h"):
            lines.append(("## " if el.tag in ("h1", "h2", "h3") else "") + t)
    text = "\n".join(dict.fromkeys(lines))  # drop exact repeats, keep order
    return title, text


# ---------------------------------------------------------------- tools
def make_tools(budget: RunBudget):
    """Build web_search and fetch_page bound to one run's budget."""
    read_urls: set[str] = set()

    @tool
    def web_search(query: str, max_results: int = 5) -> str:
        """Search the live web. Returns up to max_results results, each with a title, URL and snippet.
        Use short, specific queries. Fetch a result with fetch_page before relying on it."""
        refusal = budget.spend("search")
        if refusal:
            return refusal
        k = max(1, min(int(max_results), 8))
        backend, hits = search_web(query[:200], k)
        if backend is None:
            return f"Search failed on every backend ({', '.join(hits)}). Try a different query."
        lines = [f"Results for {query!r} (via {backend}):"]
        for h in hits:
            budget.record(h.get("title", ""), h.get("url", ""), h.get("snippet", ""))
        for i, h in enumerate(hits, 1):
            lines.append(f"{i}. {h['title']}\n   {h['url']}\n   {h['snippet']}")
        return "\n".join(lines)

    @tool
    def fetch_page(url: str) -> str:
        """Download one public web page and return its readable text (clipped to about 2,000 characters).
        Use it on URLs from web_search results to read what a source actually says."""
        key = url.strip().rstrip("/")
        if key in read_urls:
            with budget.lock:
                budget.repeats += 1
            return f"You already read {url} in this run. Use your notes instead of reading it again."
        refusal = budget.spend("fetch")
        read_urls.add(key)
        if refusal:
            return refusal
        try:
            r = _get(url.strip())
        except Exception as e:  # noqa: BLE001
            return f"Could not fetch {url}: {e}"
        if r.status_code >= 400:
            return f"Could not fetch {url}: HTTP {r.status_code}"
        ctype = r.headers.get("content-type", "")
        if "html" not in ctype and "text" not in ctype:
            return f"{url} is not a text page ({ctype or 'unknown type'})."
        title, text = "", r.text
        if "html" in ctype:
            try:
                title, text = page_text(r.text)
            except Exception:  # noqa: BLE001
                pass
        if not text.strip():
            return f"{url} returned no readable text (it may need JavaScript)."
        clipped = text[:MAX_CHARS] + ("\n[... clipped]" if len(text) > MAX_CHARS else "")
        budget.record(title or url, url.strip(), " ".join(text.split())[:300], read=True,
                      excerpt=" ".join(text.split())[:1200])
        return f"URL: {r.url}\nTitle: {title}\n\n{clipped}"

    return [web_search, fetch_page]
