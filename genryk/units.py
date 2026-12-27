"""Real-world units for genryk: cells and 0..1 elevation -> km, km2, metres.

One place for every conversion and every number the UI prints, so the app
can speak in kilometres and metres instead of grid cells. Deliberately
dependency-light: numpy only, never pygame, and never genryk.config (which
imports pygame), so this module is safe to import from anywhere, including
headless tools and tests.

Scale lives on GenParams (``cell_m``, ``max_alt_m``). Every accessor here
takes the params object and falls back to the DEFAULT_* constants below, so
old save files and bare objects still work.
"""

import math

import numpy as np

__all__ = [
    "DEFAULT_CELL_M", "DEFAULT_MAX_ALT_M", "DEFAULT_SEA_LEVEL",
    "cell_m", "max_alt_m", "altitude_m",
    "cell_area_km2", "cells_to_km2", "cells_to_km",
    "format_area", "format_distance", "format_height",
]

# Fallbacks, matching the GenParams defaults. Kept as literals rather than
# imported so this module stays free of the pygame-importing config module.
DEFAULT_CELL_M = 2000.0
DEFAULT_MAX_ALT_M = 4200.0
DEFAULT_SEA_LEVEL = 0.32

NOT_A_NUMBER = "\u2014"      # em dash, shown for NaN / inf


# --- scale accessors --------------------------------------------------------

def cell_m(params) -> float:
    """Metres across one simulation cell."""
    return float(getattr(params, "cell_m", DEFAULT_CELL_M))


def max_alt_m(params) -> float:
    """Metres above sea level at elevation 1.0."""
    return float(getattr(params, "max_alt_m", DEFAULT_MAX_ALT_M))


def sea_level(params) -> float:
    """The 0..1 elevation that counts as zero metres."""
    return float(getattr(params, "sea_level", DEFAULT_SEA_LEVEL))


# --- conversions ------------------------------------------------------------

def altitude_m(elev, params):
    """Metres above sea level for a 0..1 elevation value or field.

    Sea level is the zero point, so ocean cells come back negative. Accepts
    a Python/numpy scalar (returns a float) or an ndarray (returns a float
    array of the same shape).
    """
    sea = sea_level(params)
    span = max(1.0 - sea, 1e-6)
    scale = max_alt_m(params)
    if isinstance(elev, np.ndarray):
        return (elev.astype(float, copy=False) - sea) / span * scale
    if np.isscalar(elev):
        return (float(elev) - sea) / span * scale
    # lists, tuples, 0-d arrays, anything else array-like
    return (np.asarray(elev, dtype=float) - sea) / span * scale


def cell_area_km2(params) -> float:
    """Ground area of one cell, in square kilometres."""
    return (cell_m(params) / 1000.0) ** 2


def cells_to_km2(n_cells, params) -> float:
    """Area of n_cells cells, in square kilometres."""
    return float(n_cells) * cell_area_km2(params)


def cells_to_km(n_cells, params) -> float:
    """Length of a run of n_cells cells, in kilometres."""
    return float(n_cells) * cell_m(params) / 1000.0


# --- formatting -------------------------------------------------------------

def _finite(value):
    """Coerce to a finite float, or None for NaN / inf / junk."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _number(value) -> str:
    """Comma-grouped number: no decimals at 100 and above, else one.

    A trailing ".0" is dropped, so 86.0 reads as "86" rather than "86.0".
    """
    if abs(value) >= 100.0:
        return f"{value:,.0f}"
    text = f"{value:,.1f}"
    return text[:-2] if text.endswith(".0") else text


def format_area(km2) -> str:
    """Area in square kilometres: "412,000 km2" / "12.4 km2" / "0.8 km2"."""
    value = _finite(km2)
    if value is None:
        return NOT_A_NUMBER
    if value == 0.0:
        return "0 km\u00b2"
    if abs(value) < 0.05:       # would print as a bare 0.0
        return ("< 0.1 km\u00b2" if value > 0 else "> -0.1 km\u00b2")
    return f"{_number(value)} km\u00b2"


def format_distance(km) -> str:
    """Distance in kilometres, dropping to metres below 1 km."""
    value = _finite(km)
    if value is None:
        return NOT_A_NUMBER
    if abs(value) < 1.0:
        return f"{round(value * 1000.0):,.0f} m"
    return f"{_number(value)} km"


def format_height(m) -> str:
    """Height above sea level in metres; "sea level" within a metre of zero."""
    value = _finite(m)
    if value is None:
        return NOT_A_NUMBER
    if abs(value) < 1.0:
        return "sea level"
    return f"{_number(value)} m"
