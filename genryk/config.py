"""Global configuration for genryk."""

from dataclasses import dataclass, field

APP_NAME = "GenRyk"
APP_TITLE = "GenRyk - continent generator"

# --- window -----------------------------------------------------------------
WINDOW_W = 1400
WINDOW_H = 860
SIDEBAR_W = 300
MIN_WINDOW_W = 900
MIN_WINDOW_H = 600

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
