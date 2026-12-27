"""Global configuration for genryk."""

from dataclasses import dataclass, field

import pygame

APP_NAME = "GenRyk"
APP_TITLE = "GenRyk - continent generator"

# --- window -----------------------------------------------------------------
# The size GenRyk is laid out at. A 1400 x 860 window does not fit a
# 1366 x 768 laptop screen, and a window bigger than the desktop opens
# with its own edges out of reach, so fit_to_screen() below trims these
# to whatever the screen can take. On a big monitor nothing changes.
FULL_WINDOW_W = 1400
FULL_WINDOW_H = 860
FULL_SIDEBAR_W = 300

WINDOW_W = FULL_WINDOW_W
WINDOW_H = FULL_WINDOW_H
SIDEBAR_W = FULL_SIDEBAR_W
MIN_WINDOW_W = 900
MIN_WINDOW_H = 600

SCREEN_MARGIN_W = 40        # left for the desktop's own edges
SCREEN_MARGIN_H = 90        # left for the panel and the title bar
SMALLEST_SIDEBAR_W = 220    # under this the controls stop fitting


def fit_to_screen():
    """Trim the window sizes to suit this screen.

    Called once, after pygame.display.init() and before the window is
    made, which is the earliest the desktop size can be asked for. On a
    screen with room for the full size this changes nothing.
    """
    global WINDOW_W, WINDOW_H, SIDEBAR_W, MIN_WINDOW_W, MIN_WINDOW_H
    try:
        screen_w, screen_h = pygame.display.get_desktop_sizes()[0]
    except (pygame.error, IndexError, AttributeError, TypeError):
        return      # no desktop to ask: leave the full size alone
    room_w = max(640, screen_w - SCREEN_MARGIN_W)
    room_h = max(480, screen_h - SCREEN_MARGIN_H)
    WINDOW_W = min(FULL_WINDOW_W, room_w)
    WINDOW_H = min(FULL_WINDOW_H, room_h)
    # The sidebar keeps its share of a narrower window, down to a floor,
    # so the map is not squeezed out of view on a small screen.
    SIDEBAR_W = max(SMALLEST_SIDEBAR_W,
                    min(FULL_SIDEBAR_W,
                        round(FULL_SIDEBAR_W * WINDOW_W / FULL_WINDOW_W)))
    # The smallest the window may be dragged to has to fit the screen as
    # well, or it can never be made small enough to sit on it.
    MIN_WINDOW_W = min(MIN_WINDOW_W, WINDOW_W)
    MIN_WINDOW_H = min(MIN_WINDOW_H, WINDOW_H)

# --- world grid presets (cells) --------------------------------------------
SIZE_PRESETS = {
    "small": (256, 160),
    "medium": (384, 240),
    "large": (512, 320),
    "huge": (768, 480),
}
DEFAULT_SIZE = "medium"


@dataclass
class GenParams:
    """Everything the generator needs. Serialisable, so a map is reproducible."""

    seed: int = 1337
    size: str = DEFAULT_SIZE

    # world scale: what one dimensionless cell and one unit of elevation
    # are worth in the real world, so the UI can talk in km and metres.
    # SIZE_PRESETS stays in cells, so a bigger preset is a bigger
    # continent at the same resolution, not a finer-grained one.
    # genryk.units does the conversion and the formatting.
    cell_m: float = 2000.0           # metres across one simulation cell
    max_alt_m: float = 4200.0        # metres above sea level at elevation 1.0

    # land shape
    sea_level: float = 0.32          # 0..1 threshold on normalised elevation
    roughness: float = 0.55          # fBm persistence -> jagged vs smooth
    continent_size: float = 0.80     # how much of the map the landmass fills
    island_chance: float = 0.35      # offshore island frequency
    mountain_strength: float = 0.45  # weight of the ridged octaves

    # climate
    world_temp: float = 0.5          # 0 = ice world, 1 = hot world
    rainfall: float = 0.5            # global moisture multiplier

    # hydrology
    river_density: float = 0.5       # lower threshold -> more rivers
    lake_amount: float = 0.5

    def width(self) -> int:
        return SIZE_PRESETS[self.size][0]

    def height(self) -> int:
        return SIZE_PRESETS[self.size][1]

    def copy(self) -> "GenParams":
        return GenParams(**self.__dict__)


@dataclass
class Annotations:
    """User-drawn overlay: countries, plain borders and place labels."""

    borders: list = field(default_factory=list)  # list of {points:[(x,y)], color:(r,g,b), closed:bool}
    labels: list = field(default_factory=list)   # list of {pos:(x,y), text:str, size:int}
    countries: list = field(default_factory=list)  # list of countries.Country
