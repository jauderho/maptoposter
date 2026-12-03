"""
Geocoding: city and country to (latitude, longitude) through Nominatim.

Results are cached (coords key). geopy is a PEP 810 lazy import: a run with
cached coordinates does not import it.
"""

import logging
import time
from typing import cast

lazy from geopy.geocoders import Nominatim

from maptoposter.cache import CacheError, _coords_key, cache_get, cache_set

logger = logging.getLogger(__name__)


def get_coordinates(city: str, country: str) -> tuple[float, float]:
    """
    Fetches coordinates for a given city and country using geopy.
    Includes rate limiting to be respectful to the geocoding service.
    """
    coords = _coords_key(city, country)
    cached = cache_get(coords)
    if cached:
        logger.info("✓ Using cached coordinates for %s, %s", city, country)
        logger.debug("Coordinate source: cache (%s) -> %s", coords, cached)
        return cast("tuple[float, float]", cached)

    logger.info("Looking up coordinates...")
    logger.debug("Coordinate source: Nominatim geocoder (cache key %s)", coords)
    geolocator = Nominatim(user_agent="city_map_poster", timeout=10)

    # Add a small delay to respect Nominatim's usage policy
    time.sleep(1)

    try:
        location = geolocator.geocode(f"{city}, {country}")
    except Exception as e:
        raise ValueError(f"Geocoding failed for {city}, {country}: {e}") from e

    if location:
        # Use getattr to safely access address (helps static analyzers)
        addr = getattr(location, "address", None)
        if addr:
            logger.info("✓ Found: %s", addr)
        else:
            logger.info("✓ Found location (address not available)")
        logger.info("✓ Coordinates: %s, %s", location.latitude, location.longitude)
        try:
            cache_set(coords, (location.latitude, location.longitude))
        except CacheError as e:
            logger.warning("%s", e)
        return (location.latitude, location.longitude)

    raise ValueError(f"Could not find coordinates for {city}, {country}")
