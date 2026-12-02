"""Colours for biomes and for the analysis layers."""

import numpy as np

from ..generation import biomes as B

BIOME_COLOURS = {
    B.DEEP_OCEAN: (16, 40, 76),
    B.OCEAN: (26, 60, 104),
    B.COASTAL_WATER: (48, 98, 146),
    B.LAKE: (58, 114, 162),
    B.RIVER: (72, 130, 180),
    B.BEACH: (223, 209, 165),
    B.ICE_CAP: (237, 243, 247),
    B.TUNDRA: (151, 157, 137),
    B.TAIGA: (56, 92, 72),
    B.COLD_DESERT: (169, 165, 141),
    B.TEMPERATE_RAINFOREST: (42, 95, 63),
    B.TEMPERATE_FOREST: (71, 117, 69),
    B.GRASSLAND: (151, 169, 101),
    B.SHRUBLAND: (160, 156, 105),
    B.DESERT: (217, 196, 142),
    B.SAVANNA: (186, 176, 103),
    B.TROPICAL_SEASONAL_FOREST: (96, 136, 70),
    B.TROPICAL_RAINFOREST: (45, 106, 56),
    B.WETLAND: (97, 129, 88),
    B.ALPINE: (140, 134, 128),
    B.SNOW_PEAK: (242, 242, 246),
}

RIVER_COLOUR = (62, 118, 170)
# The backdrop behind the map. Matches the deep water at the world's edge, so
# the ocean appears to carry on past the generated area.
OPEN_WATER = BIOME_COLOURS[B.DEEP_OCEAN]
COAST_LINE = (14, 32, 58)
BORDER_COLOURS = [
    (214, 78, 72), (226, 150, 58), (236, 206, 86), (118, 182, 92),
    (84, 168, 190), (112, 118, 212), (176, 104, 196), (222, 118, 162),
]

# --- UI chrome --------------------------------------------------------------
UI_BG = (26, 28, 34)
UI_PANEL = (34, 37, 45)
UI_PANEL_ALT = (42, 46, 56)
UI_LINE = (62, 68, 82)
UI_TEXT = (226, 230, 238)
UI_TEXT_DIM = (142, 150, 166)
UI_ACCENT = (108, 170, 220)
UI_ACCENT_DIM = (62, 96, 128)
UI_WARN = (222, 142, 92)


def biome_lut():
    """Lookup table indexed by biome id -> RGB uint8."""
    size = max(BIOME_COLOURS) + 1
    lut = np.zeros((size, 3), dtype=np.uint8)
    for bid, rgb in BIOME_COLOURS.items():
        lut[bid] = rgb
    return lut


def _ramp(stops):
    """Build a 256-entry colour ramp from (position, rgb) stops."""
    lut = np.zeros((256, 3), dtype=np.float32)
    xs = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    pos = [p for p, _ in stops]
    for ch in range(3):
        vals = [c[ch] for _, c in stops]
        lut[:, ch] = np.interp(xs, pos, vals)
    return lut.astype(np.uint8)


ELEVATION_RAMP = _ramp([
    (0.00, (12, 30, 58)), (0.30, (34, 78, 124)), (0.45, (62, 120, 160)),
    (0.50, (214, 204, 162)), (0.58, (126, 158, 96)), (0.70, (168, 160, 108)),
    (0.82, (146, 122, 96)), (0.92, (176, 170, 164)), (1.00, (248, 248, 252)),
])

TEMPERATURE_RAMP = _ramp([
    (0.00, (182, 212, 240)), (0.25, (108, 160, 208)), (0.45, (118, 190, 150)),
    (0.65, (236, 214, 118)), (0.85, (224, 136, 70)), (1.00, (176, 48, 44)),
])

RAINFALL_RAMP = _ramp([
    (0.00, (226, 206, 150)), (0.25, (204, 200, 130)), (0.50, (130, 186, 136)),
    (0.75, (62, 148, 150)), (1.00, (28, 78, 132)),
])
