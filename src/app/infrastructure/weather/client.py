"""
Weather service client implementing the WeatherClientPort interface.
"""
from __future__ import annotations

from typing import Any

from app.core.config import AppSettings
from app.core.logging import get_logger
from app.domain.exceptions import ExternalServiceError, ValidationError
from app.domain.ports import WeatherClientPort

logger = get_logger(__name__)


class WeatherClient(WeatherClientPort):
    """
    Client for fetching weather data from external APIs.

    Supports multiple weather providers with timeout and error handling.
    """

    def __init__(self, settings: AppSettings):
        """
        Initialize the weather client.

        Args:
            settings: Application settings with weather configuration
        """
        self._settings = settings
        self._api_key = settings.weather_api_key
        self._timeout = settings.weather_timeout_seconds

    def get_weather(self, location: str) -> dict:
        """
        Get weather information for a location.

        Args:
            location: Location name or coordinates

        Returns:
            Weather data dict with location, condition, temperature, etc.

        Raises:
            ValidationError: If location is invalid
            ExternalServiceError: If API call fails
        """
        if not location or not location.strip():
            raise ValidationError("Location is required for weather lookup")

        location = location.strip()

        # If no API key configured, return mock data for development
        if not self._api_key:
            logger.warning("Weather API key not configured, returning mock data")
            return self._get_mock_weather(location)

        try:
            return self._fetch_from_api(location)
        except ExternalServiceError:
            raise
        except Exception as e:
            logger.error(f"Weather fetch failed: {e}")
            raise ExternalServiceError(f"Failed to fetch weather: {e}") from e

    def _fetch_from_api(self, location: str) -> dict:
        """Fetch weather from configured API."""
        import urllib.request
        import urllib.parse
        import json
        import time

        # Try OpenWeatherMap-style API (common pattern)
        encoded_location = urllib.parse.quote(location)
        url = f"https://api.openweathermap.org/data/2.5/weather?q={encoded_location}&appid={self._api_key}&units=metric"

        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=self._timeout) as response:
                data = json.loads(response.read().decode())

            return self._parse_owm_response(data)

        except urllib.error.HTTPError as e:
            if e.code == 401:
                raise ExternalServiceError("Invalid weather API key")
            elif e.code == 404:
                raise ValidationError(f"Location not found: {location}")
            else:
                raise ExternalServiceError(f"Weather API error: {e.code}")
        except urllib.error.URLError as e:
            raise ExternalServiceError(f"Network error fetching weather: {e}")

    def _parse_owm_response(self, data: dict) -> dict:
        """Parse OpenWeatherMap API response."""
        from datetime import datetime, timezone

        weather = data.get("weather", [{}])[0]
        main = data.get("main", {})

        return {
            "location": data.get("name", "Unknown"),
            "condition": weather.get("description", "Unknown"),
            "temperature_c": round(main.get("temp", 0), 1),
            "feels_like_c": round(main.get("feels_like", 0), 1),
            "humidity": main.get("humidity", 0),
            "source": "openweathermap",
            "observed_at": datetime.now(timezone.utc).isoformat(),
        }

    def _get_mock_weather(self, location: str) -> dict:
        """Return mock weather data for development/testing."""
        from datetime import datetime, timezone

        return {
            "location": location,
            "condition": "partly cloudy",
            "temperature_c": 22.5,
            "feels_like_c": 23.0,
            "humidity": 65,
            "source": "mock",
            "observed_at": datetime.now(timezone.utc).isoformat(),
        }
