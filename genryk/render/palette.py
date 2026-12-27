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
# A cool, deep dark theme with genuinely separated elevation levels and one
# vivid teal accent. Everything below the divider is chrome only: no map data
# is read from here, so these can be restyled freely.
#
# Elevation, darkest first:
#   UI_BG      the window itself, and the inside of recessed wells
#   UI_WELL    text inputs and inset tracks, a hair above the background
#   UI_PANEL   panels, the sidebar, floating cards
#   UI_PANEL_ALT  the toolbar and status bar - a panel that sits above a panel
#   UI_RAISED  a control resting on a panel (buttons, segment containers)

UI_BG = (13, 16, 22)
UI_WELL = (11, 14, 19)
UI_PANEL = (22, 26, 34)
UI_PANEL_ALT = (32, 38, 48)
UI_RAISED = (48, 56, 69)
UI_RAISED_HI = (62, 72, 88)        # a raised control under the pointer
UI_RAISED_LO = (26, 31, 40)        # a raised control being pressed in

# Hairlines. SOFT and LINE are dividers - decoration, drawn between things
# that are already distinct. UI_LINE_HI is different in kind: it is the edge
# that tells you something is a control you can use, so it is set light
# enough to clear WCAG 1.4.11's 3:1 against both UI_PANEL (3.47:1) and
# UI_PANEL_ALT (3.03:1). Do not darken it to taste.
UI_LINE = (52, 60, 74)
UI_LINE_SOFT = (37, 43, 54)
UI_LINE_HI = (98, 112, 134)

# Type. TEXT for body, DIM for secondary, MUTE for disabled only.
UI_TEXT = (233, 238, 245)
UI_TEXT_DIM = (150, 161, 179)
UI_TEXT_MUTE = (106, 116, 133)
UI_TEXT_HEAD = (196, 206, 222)     # section headings: above DIM, below TEXT

# The accent. Used sparingly: focus, selection, the active tool, filled track.
UI_ACCENT = (56, 214, 199)
UI_ACCENT_HI = (120, 240, 227)     # hover / the lit edge of a handle
UI_ACCENT_SOFT = (28, 94, 96)      # fill behind a selected row
UI_ACCENT_DIM = (22, 72, 74)       # fill behind a resting accented control
UI_ACCENT_MUTE = (18, 52, 56)      # the quietest accent wash
UI_ACCENT_INK = (5, 24, 25)        # text laid on top of a full-accent fill

# Status. WARN advises, DANGER destroys - they are deliberately unalike.
UI_WARN = (245, 170, 72)
UI_WARN_DIM = (84, 56, 22)
UI_DANGER = (255, 124, 116)
UI_DANGER_DIM = (88, 34, 34)
UI_OK = (104, 216, 142)

# Parts that are neither surface nor type.
UI_SHADOW = (3, 5, 9)              # the colour soft shadows are built from
UI_TRACK = (38, 44, 55)            # the unfilled part of a slider track
UI_KNOB = (240, 246, 250)          # slider handles and switch knobs
UI_FOCUS = UI_ACCENT               # the focus ring and its glow

#: Every chrome colour by name, for swatch sheets and theme tooling.
UI_CHROME = {
    "UI_BG": UI_BG, "UI_WELL": UI_WELL, "UI_PANEL": UI_PANEL,
    "UI_PANEL_ALT": UI_PANEL_ALT, "UI_RAISED": UI_RAISED,
    "UI_RAISED_HI": UI_RAISED_HI, "UI_RAISED_LO": UI_RAISED_LO,
    "UI_LINE": UI_LINE, "UI_LINE_SOFT": UI_LINE_SOFT, "UI_LINE_HI": UI_LINE_HI,
    "UI_TEXT": UI_TEXT, "UI_TEXT_DIM": UI_TEXT_DIM, "UI_TEXT_MUTE": UI_TEXT_MUTE,
    "UI_TEXT_HEAD": UI_TEXT_HEAD, "UI_ACCENT": UI_ACCENT,
    "UI_ACCENT_HI": UI_ACCENT_HI, "UI_ACCENT_SOFT": UI_ACCENT_SOFT,
    "UI_ACCENT_DIM": UI_ACCENT_DIM, "UI_ACCENT_MUTE": UI_ACCENT_MUTE,
    "UI_ACCENT_INK": UI_ACCENT_INK, "UI_WARN": UI_WARN, "UI_WARN_DIM": UI_WARN_DIM,
    "UI_DANGER": UI_DANGER, "UI_DANGER_DIM": UI_DANGER_DIM, "UI_OK": UI_OK,
    "UI_SHADOW": UI_SHADOW, "UI_TRACK": UI_TRACK, "UI_KNOB": UI_KNOB,
}


def mix(a, b, t):
    """Blend two colours. ``t`` of 0 gives ``a``, 1 gives ``b``.

    Used at build time to make hover and disabled variants, never per frame.
    """
    t = min(max(float(t), 0.0), 1.0)
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def dim(colour, amount=0.45, towards=UI_PANEL):
    """A washed-out version of a colour, for a control that is switched off."""
    return mix(colour, towards, amount)


def relative_luminance(colour):
    """WCAG relative luminance of an RGB triple."""
    chan = []
    for v in colour[:3]:
        v /= 255.0
        chan.append(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4)
    return 0.2126 * chan[0] + 0.7152 * chan[1] + 0.0722 * chan[2]


def contrast_ratio(fg, bg):
    """WCAG contrast ratio between two opaque colours."""
    a, b = relative_luminance(fg), relative_luminance(bg)
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)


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
