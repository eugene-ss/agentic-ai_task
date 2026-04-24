"""GNews.io News MCP Server.

Provides tools for fetching top headlines and searching news articles using
the GNews.io API (free tier: 100 requests/day). All tunables - timeouts,
retries, max-results cap, base URL, API key env var - are read from
``config/app_config.yaml`` via :mod:`src.config`.
"""

from __future__ import annotations

import asyncio
import logging
import ssl
import sys
from pathlib import Path

import httpx
import truststore
from mcp.server.fastmcp import FastMCP

# Allow ``from config import ...`` when run as a subprocess script.
_SRC_DIR = Path(__file__).resolve().parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from config import load_config, require_env  # noqa: E402
from model.schemas import NewsArticle, NewsResponse  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("news_server")

_cfg = load_config()
_gn = _cfg.apis.gnews

ssl_ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

mcp = FastMCP("news")

VALID_CATEGORIES = [
    "general", "world", "nation", "business",
    "technology", "entertainment", "sports", "science", "health",
]

VALID_LANGUAGES = [
    "ar", "zh", "nl", "en", "fr", "de", "el", "he", "hi",
    "it", "ja", "ml", "mr", "no", "pt", "ro", "ru", "es",
    "sv", "ta", "te", "uk",
]

_http_client: httpx.AsyncClient | None = None


def _get_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None:
        _http_client = httpx.AsyncClient(
            verify=ssl_ctx,
            timeout=_gn.timeout_s,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
    return _http_client


async def _request_json(path: str, params: dict) -> dict:
    """GET a GNews endpoint with retry + exponential backoff."""
    url = f"{_gn.base_url}{path}"
    client = _get_client()
    last_error: Exception | None = None
    for attempt in range(_gn.retries + 1):
        try:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPError, ValueError) as e:
            last_error = e
            if attempt >= _gn.retries:
                break
            backoff = 0.5 * (2**attempt)
            logger.warning("GNews request failed (attempt %d): %s; retrying in %.1fs",
                           attempt + 1, e, backoff)
            await asyncio.sleep(backoff)
    raise RuntimeError(f"GNews request failed after retries: {last_error}")


def _format_articles(data: dict) -> str:
    articles = [
        NewsArticle(
            title=a.get("title", ""),
            description=a.get("description", "") or "",
            source_name=(a.get("source") or {}).get("name", ""),
            url=a.get("url", ""),
            published_at=a.get("publishedAt", ""),
            image_url=a.get("image", "") or "",
        )
        for a in data.get("articles", [])
    ]
    response = NewsResponse(
        total_articles=int(data.get("totalArticles", len(articles))),
        articles=articles,
    )
    return response.model_dump_json(indent=2)


@mcp.tool()
async def get_top_headlines(
    category: str = "general",
    country: str = "us",
    max_results: int = 5,
) -> str:
    """Get top news headlines by category and country.

    Args:
        category: News category. One of: general, world, nation, business,
                  technology, entertainment, sports, science, health.
        country: Two-letter country code (e.g. "us", "gb", "de").
        max_results: Number of articles to return (1-10). Defaults to 5.
    """
    max_results = max(1, min(max_results, _gn.max_results_cap))
    if category not in VALID_CATEGORIES:
        category = "general"

    params = {
        "category": category,
        "country": country,
        "max": max_results,
        "apikey": require_env(_gn.api_key_env),
    }
    data = await _request_json("/top-headlines", params)
    return _format_articles(data)


@mcp.tool()
async def search_news(
    query: str,
    language: str = "en",
    max_results: int = 5,
) -> str:
    """Search for news articles by keyword query.

    Args:
        query: Search keywords (e.g. "climate change", "AI technology").
        language: Two-letter language code (e.g. "en", "fr", "de"). Defaults to "en".
        max_results: Number of articles to return (1-10). Defaults to 5.
    """
    max_results = max(1, min(max_results, _gn.max_results_cap))
    if language not in VALID_LANGUAGES:
        language = "en"

    params = {
        "q": query,
        "lang": language,
        "max": max_results,
        "apikey": require_env(_gn.api_key_env),
    }
    data = await _request_json("/search", params)
    return _format_articles(data)


@mcp.tool()
async def get_news_by_topic(topic: str, max_results: int = 5) -> str:
    """Get news articles about a specific topic.

    Convenience wrapper around :func:`search_news` (English, default
    sorting). Prefer ``search_news`` directly when you need to control the
    language.

    Args:
        topic: Topic to search for (e.g. "artificial intelligence",
               "elections", "stock market", "space exploration").
        max_results: Number of articles to return (1-10). Defaults to 5.
    """
    return await search_news(query=topic, language="en", max_results=max_results)


if __name__ == "__main__":
    mcp.run()
