"""Biome classification from elevation, temperature and rainfall."""

import numpy as np

DEEP_OCEAN = 0
OCEAN = 1
COASTAL_WATER = 2
LAKE = 3
RIVER = 4
BEACH = 5
ICE_CAP = 6
TUNDRA = 7
TAIGA = 8
COLD_DESERT = 9
TEMPERATE_RAINFOREST = 10
TEMPERATE_FOREST = 11
GRASSLAND = 12
SHRUBLAND = 13
DESERT = 14
SAVANNA = 15
TROPICAL_SEASONAL_FOREST = 16
TROPICAL_RAINFOREST = 17
WETLAND = 18
ALPINE = 19
SNOW_PEAK = 20

NAMES = {
    DEEP_OCEAN: "Deep ocean",
    OCEAN: "Ocean",
    COASTAL_WATER: "Coastal shelf",
    LAKE: "Lake",
    RIVER: "River",
    BEACH: "Beach",
    ICE_CAP: "Ice cap",
    TUNDRA: "Tundra",
    TAIGA: "Taiga",
    COLD_DESERT: "Cold desert",
    TEMPERATE_RAINFOREST: "Temperate rainforest",
    TEMPERATE_FOREST: "Temperate forest",
    GRASSLAND: "Grassland",
    SHRUBLAND: "Shrubland",
    DESERT: "Desert",
    SAVANNA: "Savanna",
    TROPICAL_SEASONAL_FOREST: "Tropical seasonal forest",
    TROPICAL_RAINFOREST: "Tropical rainforest",
    WETLAND: "Wetland",
    ALPINE: "Alpine",
    SNOW_PEAK: "Snow peak",
}


def _neighbour_any(mask):
    """True where any 4-neighbour is True."""
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    return p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]


def classify(elev, temp, rain, water, params):
    """Return an int array of biome ids for the cell grid."""
    return classify_fields(elev, temp, rain, water["land"], water["lake"],
                           water["ocean"], water["river"], float(params.sea_level),
                           near_fresh=water.get("near_fresh"),
                           near_ocean=water.get("near_ocean"))


def classify_fields(elev, temp, rain, land, lake, ocean, river, sea,
                    near_fresh=None, near_ocean=None):
    """Classify from plain arrays, so the detail renderer can reuse it.

    Everything here is elementwise or a 4-neighbour test, so it works on the
    cell grid and on a finer resampled grid alike.
    """
    alt = np.clip((elev - sea) / max(1.0 - sea, 1e-3), 0.0, 1.0)

    # Snowline falls with temperature, so cold latitudes get bare peaks lower.
    snowline = np.clip(0.55 + temp * 0.45, 0.0, 1.0)

    out = np.full(elev.shape, OCEAN, dtype=np.int16)

    # --- water ---------------------------------------------------------
    depth = np.clip((sea - elev) / max(sea, 1e-3), 0.0, 1.0)
    out[ocean & (depth > 0.45)] = DEEP_OCEAN
    out[ocean & (depth <= 0.45)] = OCEAN
    out[ocean & (depth <= 0.16)] = COASTAL_WATER
    out[lake] = LAKE

    # --- land ----------------------------------------------------------
    cold = temp < 0.14
    polar = temp < 0.27
    boreal = temp < 0.44
    temperate = temp < 0.68

    conditions = [
        alt > snowline,
        alt > snowline - 0.16,
        cold,
        polar,
        boreal & (rain > 0.30),
        boreal,
        temperate & (rain > 0.78),
        temperate & (rain > 0.46),
        temperate & (rain > 0.27),
        temperate & (rain > 0.14),
        temperate,
        rain > 0.74,
        rain > 0.50,
        rain > 0.29,
        rain > 0.15,
    ]
    choices = [
        SNOW_PEAK,
        ALPINE,
        ICE_CAP,
        TUNDRA,
        TAIGA,
        COLD_DESERT,
        TEMPERATE_RAINFOREST,
        TEMPERATE_FOREST,
        GRASSLAND,
        SHRUBLAND,
        DESERT,
        TROPICAL_RAINFOREST,
        TROPICAL_SEASONAL_FOREST,
        SAVANNA,
        SHRUBLAND,
    ]
    land_biome = np.select(conditions, choices, default=DESERT).astype(np.int16)
    out = np.where(land & ~lake, land_biome, out)

    # --- local overrides -------------------------------------------------
    # How close a cell is to water is a cell-scale fact, so the caller can pass
    # masks worked out once on the grid. Recomputing them on a magnified grid
    # would measure a neighbour as a fraction of a cell and shift the result.
    if near_fresh is None:
        near_fresh = _neighbour_any(lake | river)
    if near_ocean is None:
        near_ocean = _neighbour_any(ocean)

    # Wetlands: soaking, flat and low-lying next to standing water.
    flat = alt < 0.22
    wetland = land & ~lake & near_fresh & flat & (rain > 0.55) & (temp > 0.22)
    out = np.where(wetland, WETLAND, out)

    # Beaches: low land touching the sea, except where it is freezing.
    shore = land & near_ocean & (alt < 0.06) & (temp > 0.20)
    out = np.where(shore, BEACH, out)

    return out
