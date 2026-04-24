from __future__ import annotations

from pydantic import BaseModel, Field

class GeoLocation(BaseModel):
    name: str
    latitude: float
    longitude: float
    country: str = ""
    admin1: str = Field(default="", description="State / region")

class WeatherData(BaseModel):
    location: str
    latitude: float
    longitude: float
    temperature: float
    temperature_unit: str = "°C"
    wind_speed: float
    wind_speed_unit: str = "km/h"
    relative_humidity: int
    weather_code: int
    weather_description: str

class DailyForecast(BaseModel):
    date: str
    temperature_max: float
    temperature_min: float
    precipitation_sum: float
    wind_speed_max: float
    weather_code: int
    weather_description: str

class WeatherForecastResponse(BaseModel):
    location: str
    latitude: float
    longitude: float
    temperature_unit: str = "°C"
    days: list[DailyForecast]

class NewsArticle(BaseModel):
    title: str
    description: str
    source_name: str
    url: str
    published_at: str
    image_url: str = ""

class NewsResponse(BaseModel):
    total_articles: int
    articles: list[NewsArticle]