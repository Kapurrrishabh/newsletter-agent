"""Tools used by the Newsletter Agent.

Tools (LangChain @tool):
  1. web_search               - find recent news (Tavily -> DuckDuckGo -> Google News RSS)
  2. fetch_article            - download an article and extract readable text
  3. render_newsletter_html   - HTML generator
  4. send_email_simulated     - "sends" the email by saving it to disk and printing it
"""
import datetime as dt
import os
import re
from pathlib import Path
from urllib.parse import urlencode, urlparse

import requests
from bs4 import BeautifulSoup
from jinja2 import Environment
from langchain_core.tools import tool

UA = {"User-Agent": "Mozilla/5.0 (compatible; NewsletterAgent/1.0)"}
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "outputs"))


# --------------------------------------------------------------------------- #
# Search backends
# --------------------------------------------------------------------------- #
def _search_tavily(query: str, n: int) -> list[dict]:
    r = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": os.environ["TAVILY_API_KEY"],
            "query": query,
            "topic": "news",
            "days": 7,
            "max_results": n,
        },
        timeout=20,
    )
    r.raise_for_status()
    return [
        {
            "title": x.get("title", ""),
            "url": x.get("url", ""),
            "snippet": (x.get("content") or "")[:400],
            "source": urlparse(x.get("url", "")).netloc,
            "date": x.get("published_date", ""),
        }
        for x in r.json().get("results", [])
    ]


def _search_ddg(query: str, n: int) -> list[dict]:
    try:
        from ddgs import DDGS
    except ImportError:  # older package name
        from duckduckgo_search import DDGS
    rows = DDGS().news(query, max_results=n, timelimit="w") or []
    return [
        {
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "snippet": (r.get("body") or "")[:400],
            "source": r.get("source", ""),
            "date": r.get("date", ""),
        }
        for r in rows
    ]


def _search_rss(query: str, n: int) -> list[dict]:
    import feedparser

    url = "https://news.google.com/rss/search?" + urlencode(
        {"q": f"{query} when:7d", "hl": "en-US", "gl": "US", "ceid": "US:en"}
    )
    feed = feedparser.parse(url)
    out = []
    for e in feed.entries[:n]:
        out.append(
            {
                "title": e.get("title", ""),
                "url": e.get("link", ""),
                "snippet": BeautifulSoup(e.get("summary", ""), "html.parser").get_text(" ")[:400],
                "source": (e.get("source") or {}).get("title", ""),
                "date": e.get("published", ""),
            }
        )
    return out


@tool
def web_search(query: str, max_results: int = 8) -> list[dict]:
    """Search the web for recent news. Returns dicts with title, url, snippet, source, date."""
    backends = []
    if os.getenv("TAVILY_API_KEY"):
        backends.append(_search_tavily)
    backends += [_search_ddg, _search_rss]
    for backend in backends:
        try:
            results = [r for r in backend(query, max_results) if r["url"] and r["title"]]
            if results:
                return results
        except Exception:
            continue  # try the next backend
    return []


@tool
def fetch_article(url: str) -> str:
    """Download a web page and return its main text (max ~5000 chars). Empty string on failure."""
    try:
        resp = requests.get(url, headers=UA, timeout=10)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for t in soup(["script", "style", "nav", "header", "footer", "aside", "form"]):
            t.decompose()
        paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        text = "\n".join(p for p in paras if len(p) > 40)
        return text[:5000]
    except Exception:
        return ""


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
_HTML = Environment(autoescape=True).from_string(
    """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ n.subject }}</title></head>
<body style="margin:0;background:#f4f5f7;font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#1f2430;">
<span style="display:none;max-height:0;overflow:hidden;">{{ n.preheader }}</span>
<table role="presentation" width="100%" cellpadding="0" cellspacing="0"><tr><td align="center" style="padding:24px 12px;">
<table role="presentation" width="640" cellpadding="0" cellspacing="0" style="max-width:640px;background:#fff;border-radius:12px;overflow:hidden;">
<tr><td style="background:#111827;color:#fff;padding:28px 32px;">
  <div style="font-size:13px;letter-spacing:.08em;text-transform:uppercase;opacity:.7;">The Weekly Agent Brief &middot; {{ date }}</div>
  <h1 style="margin:8px 0 0;font-size:26px;line-height:1.25;">{{ n.subject }}</h1>
</td></tr>
<tr><td style="padding:28px 32px 8px;font-size:16px;line-height:1.6;">{{ n.intro }}</td></tr>
{% for i in n["items"] %}
<tr><td style="padding:16px 32px;">
  <div style="border-top:1px solid #e5e7eb;padding-top:16px;">
    <div style="font-size:12px;color:#6b7280;">{{ loop.index }} &middot; {{ i.source }}</div>
    <h2 style="margin:4px 0 8px;font-size:19px;line-height:1.3;"><a href="{{ i.url }}" style="color:#1d4ed8;text-decoration:none;">{{ i.headline }}</a></h2>
    <p style="margin:0 0 8px;font-size:15px;line-height:1.6;">{{ i.blurb }}</p>
    <p style="margin:0;font-size:14px;line-height:1.5;color:#374151;"><strong>Why it matters:</strong> {{ i.why_it_matters }}</p>
  </div></td></tr>
{% endfor %}
<tr><td style="padding:16px 32px 28px;">
  <div style="background:#eff6ff;border-radius:8px;padding:16px 18px;font-size:15px;line-height:1.6;"><strong>Takeaway:</strong> {{ n.takeaway }}</div>
</td></tr>
<tr><td style="padding:18px 32px;background:#f9fafb;font-size:12px;color:#6b7280;text-align:center;">
  You are receiving this because you subscribed to the Weekly Agent Brief. <a href="#" style="color:#6b7280;">Unsubscribe</a>
</td></tr>
</table></td></tr></table></body></html>"""
)


def _today() -> str:
    return dt.date.today().strftime("%B %d, %Y")


@tool
def render_newsletter_html(newsletter: dict) -> str:
    """Render a newsletter dict (subject, preheader, intro, items[], takeaway) to email-ready HTML."""
    return _HTML.render(n=newsletter, date=_today())


def to_markdown(n: dict) -> str:
    lines = [f"# {n['subject']}", f"*{_today()}*", "", n["intro"], ""]
    for idx, i in enumerate(n["items"], 1):
        lines += [
            f"## {idx}. [{i['headline']}]({i['url']})",
            f"*{i['source']}*",
            "",
            i["blurb"],
            "",
            f"**Why it matters:** {i['why_it_matters']}",
            "",
        ]
    lines += ["---", f"**Takeaway:** {n['takeaway']}"]
    return "\n".join(lines)


@tool
def send_email_simulated(subject: str, preheader: str, html: str, markdown: str) -> dict:
    """Simulate sending the newsletter: save .html/.md files and print the email. Returns file paths."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "-", subject.lower()).strip("-")[:40] or "newsletter"
    html_path = OUTPUT_DIR / f"{stamp}_{slug}.html"
    md_path = OUTPUT_DIR / f"{stamp}_{slug}.md"
    html_path.write_text(html, encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    recipients = os.getenv("SUBSCRIBERS", "subscribers@example.com")
    print(
        "\n=== SIMULATED EMAIL SENT ===\n"
        f"To:        {recipients}\nSubject:   {subject}\nPreheader: {preheader}\n"
        f"HTML body: {html_path}\nMarkdown:  {md_path}\n============================\n"
    )
    return {"html_path": str(html_path), "md_path": str(md_path), "to": recipients}
