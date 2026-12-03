"""The World object: one generated continent, plus everything derived from it."""

from dataclasses import dataclass, field

import numpy as np

from . import biomes as B
from . import climate
from .heightmap import build_elevation
from .hydrology import build_water


@dataclass
class World:
    params: object
    elevation: np.ndarray
    mask: np.ndarray
    water: dict
    temperature: np.ndarray
    rainfall: np.ndarray
    biomes: np.ndarray
    shade: np.ndarray
    ruggedness: np.ndarray
    stats: dict = field(default_factory=dict)

    @property
    def width(self):
        return self.elevation.shape[1]

    @property
    def height(self):
        return self.elevation.shape[0]

    def describe(self, x, y):
        """Human-readable summary of one cell, for the status bar."""
        if not (0 <= x < self.width and 0 <= y < self.height):
            return ""
        bid = int(self.biomes[y, x])
        name = B.NAMES.get(bid, "?")
        if self.water["river"][y, x]:
            name = f"{name} + river"
        sea = float(self.params.sea_level)
        if self.water["land"][y, x]:
            alt = (float(self.elevation[y, x]) - sea) / max(1.0 - sea, 1e-3)
            extra = f"alt {alt * 100:.0f}%"
        else:
            depth = (sea - float(self.elevation[y, x])) / max(sea, 1e-3)
            extra = f"depth {depth * 100:.0f}%"
        return (
            f"{name}  |  {extra}  |  temp {self.temperature[y, x]:.2f}"
            f"  |  rain {self.rainfall[y, x]:.2f}  |  ({x}, {y})"
        )


def generate(params, progress=None):
    """Build a complete world from GenParams."""
    def step(fraction, message):
        if progress:
            progress(fraction, message)

    step(0.05, "raising land")
    elevation, mask = build_elevation(params)

    step(0.35, "carving rivers")
    water = build_water(elevation, params)

    step(0.70, "setting the climate")
    rng = np.random.default_rng(params.seed + 9176)
    temperature = climate.temperature(elevation, params, rng)
    rainfall = climate.rainfall(elevation, water, params, rng)

    step(0.85, "settling biomes")
    biome_ids = B.classify(elevation, temperature, rainfall, water, params)

    step(0.95, "shading relief")
    from ..render.renderer import hillshade
    shade = hillshade(elevation)

    # How broken-up the ground is locally. The renderer uses this to decide
    # where invented sub-cell detail belongs: mountains get rough, plains and
    # the sea floor stay smooth, which is what stops added noise reading as
    # speckle over flat ground.
    gy, gx = np.gradient(elevation.astype(np.float32))
    relief = np.sqrt(gx * gx + gy * gy)
    from .noise import blur, normalise
    ruggedness = normalise(blur(relief, 2))

    land = water["land"]
    land_cells = int(land.sum())
    total = land.size
    ids, counts = np.unique(biome_ids[land], return_counts=True)
    breakdown = sorted(
        ((B.NAMES.get(int(i), "?"), int(c)) for i, c in zip(ids, counts)),
        key=lambda kv: -kv[1],
    )
    stats = {
        "land_fraction": land_cells / total if total else 0.0,
        "land_cells": land_cells,
        "lake_cells": int(water["lake"].sum()),
        "river_cells": int(water["river"].sum()),
        "peak": float(elevation.max()),
        "biomes": breakdown,
    }

    step(1.0, "done")
    return World(
        params=params.copy(),
        elevation=elevation,
        mask=mask,
        water=water,
        temperature=temperature,
        rainfall=rainfall,
        biomes=biome_ids,
        shade=shade,
        ruggedness=ruggedness,
        stats=stats,
    )
