"""Open-Meteo Weather MCP Server.

Provides tools for geocoding, current weather and weather forecasts using
the free Open-Meteo API (no API key required). All tunables - timeouts,
retries, cache size, endpoint URLs - are read from
``config/app_config.yaml`` via :mod:`src.config`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import ssl
import sys
from functools import lru_cache
from pathlib import Path

import httpx
import truststore
from mcp.server.fastmcp import FastMCP

# Allow ``from config import ...`` when run as a subprocess script.
_SRC_DIR = Path(__file__).resolve().parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from config import load_config  # noqa: E402
from model.schemas import (  # noqa: E402
    DailyForecast,
    GeoLocation,
    WeatherData,
    WeatherForecastResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("weather_server")

_cfg = load_config()
_om = _cfg.apis.open_meteo

ssl_ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

mcp = FastMCP("weather")

_http_client: httpx.AsyncClient | None = None


def _get_client() -> httpx.AsyncClient:
    """Lazily create a process-wide AsyncClient with connection pooling."""
    global _http_client
    if _http_client is None:
        _http_client = httpx.AsyncClient(
            verify=ssl_ctx,
            timeout=_om.timeout_s,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
    return _http_client


async def _request_json(url: str, params: dict) -> dict:
    """GET ``url`` with retry + exponential backoff; return parsed JSON."""
    client = _get_client()
    last_error: Exception | None = None
    for attempt in range(_om.retries + 1):
        try:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPError, ValueError) as e:
            last_error = e
            if attempt >= _om.retries:
                break
            backoff = 0.5 * (2**attempt)
            logger.warning("Request to %s failed (attempt %d): %s; retrying in %.1fs",
                           url, attempt + 1, e, backoff)
            await asyncio.sleep(backoff)
    raise RuntimeError(f"Open-Meteo request failed after retries: {last_error}")


WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Foggy", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    56: "Light freezing drizzle", 57: "Dense freezing drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    66: "Light freezing rain", 67: "Heavy freezing rain",
    71: "Slight snowfall", 73: "Moderate snowfall", 75: "Heavy snowfall",
    77: "Snow grains",
    80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail",
}


def _describe_weather_code(code: int) -> str:
    return WMO_WEATHER_CODES.get(code, f"Unknown ({code})")


@lru_cache(maxsize=1)
def _geocode_cache_box():
    """Wrap an lru_cache around a function whose size is configured at runtime."""
    cache = {}
    cap = _om.geocode_cache_size

    async def _do_geocode(city_name: str) -> str:
        key = city_name.strip().lower()
        if key in cache:
            return cache[key]
        data = await _request_json(
            _om.geocoding_url,
            {"name": city_name, "count": 3, "language": "en", "format": "json"},
        )
        results = data.get("results")
        if not results:
            payload = json.dumps(
                {"error": "Location not found", "city_name": city_name}
            )
            return payload
        locations = [
            GeoLocation(
                name=r.get("name", ""),
                latitude=r["latitude"],
                longitude=r["longitude"],
                country=r.get("country", ""),
                admin1=r.get("admin1", ""),
            ).model_dump()
            for r in results
        ]
        payload = json.dumps(locations, indent=2)
        if len(cache) >= cap:
            cache.pop(next(iter(cache)))
        cache[key] = payload
        return payload

    return _do_geocode


@mcp.tool()
async def geocode_location(city_name: str) -> str:
    """Convert a city name to latitude/longitude coordinates.

    Args:
        city_name: Name of the city to geocode (e.g. "London", "New York").
    """
    return await _geocode_cache_box()(city_name)


@mcp.tool()
async def get_current_weather(
    latitude: float,
    longitude: float,
    units: str = "metric",
) -> str:
    """Get current weather conditions for a location.

    Args:
        latitude: Latitude of the location.
        longitude: Longitude of the location.
        units: Unit system - "metric" (Celsius, km/h) or "imperial" (Fahrenheit, mph).
    """
    temperature_unit = "fahrenheit" if units == "imperial" else "celsius"
    wind_speed_unit = "mph" if units == "imperial" else "kmh"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
        "temperature_unit": temperature_unit,
        "wind_speed_unit": wind_speed_unit,
    }

    data = await _request_json(_om.forecast_url, params)
    current = data.get("current", {})
    weather_code = int(current.get("weather_code", 0))

    payload = WeatherData(
        location=f"{data.get('latitude')},{data.get('longitude')}",
        latitude=float(data.get("latitude", latitude)),
        longitude=float(data.get("longitude", longitude)),
        temperature=float(current.get("temperature_2m", 0.0)),
        temperature_unit="\u00b0F" if units == "imperial" else "\u00b0C",
        wind_speed=float(current.get("wind_speed_10m", 0.0)),
        wind_speed_unit="mph" if units == "imperial" else "km/h",
        relative_humidity=int(current.get("relative_humidity_2m", 0)),
        weather_code=weather_code,
        weather_description=_describe_weather_code(weather_code),
    )
    return payload.model_dump_json(indent=2)


@mcp.tool()
async def get_weather_forecast(
    latitude: float,
    longitude: float,
    days: int = 5,
    units: str = "metric",
) -> str:
    """Get a multi-day weather forecast for a location.

    Args:
        latitude: Latitude of the location.
        longitude: Longitude of the location.
        days: Number of forecast days (1-16). Defaults to 5.
        units: Unit system - "metric" (Celsius, km/h) or "imperial" (Fahrenheit, mph).
    """
    days = max(1, min(days, 16))
    temperature_unit = "fahrenheit" if units == "imperial" else "celsius"
    wind_speed_unit = "mph" if units == "imperial" else "kmh"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max,weather_code",
        "temperature_unit": temperature_unit,
        "wind_speed_unit": wind_speed_unit,
        "forecast_days": days,
    }

    data = await _request_json(_om.forecast_url, params)
    daily = data.get("daily", {})
    dates = daily.get("time", [])

    forecast_days: list[DailyForecast] = []
    for i, date in enumerate(dates):
        code = int(daily["weather_code"][i])
        forecast_days.append(
            DailyForecast(
                date=date,
                temperature_max=float(daily["temperature_2m_max"][i]),
                temperature_min=float(daily["temperature_2m_min"][i]),
                precipitation_sum=float(daily["precipitation_sum"][i]),
                wind_speed_max=float(daily["wind_speed_10m_max"][i]),
                weather_code=code,
                weather_description=_describe_weather_code(code),
            )
        )

    response = WeatherForecastResponse(
        location=f"{data.get('latitude')},{data.get('longitude')}",
        latitude=float(data.get("latitude", latitude)),
        longitude=float(data.get("longitude", longitude)),
        temperature_unit="\u00b0F" if units == "imperial" else "\u00b0C",
        days=forecast_days,
    )
    return response.model_dump_json(indent=2)


if __name__ == "__main__":
    mcp.run()
