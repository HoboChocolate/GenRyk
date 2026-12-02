"""Sanity checks for the generator. Run: python3 tests/test_generation.py"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from genryk.config import GenParams
from genryk.generation.world import generate


def check(label, condition, detail=""):
    status = "ok  " if condition else "FAIL"
    print(f"[{status}] {label}" + (f"  ({detail})" if detail else ""))
    return bool(condition)


def main():
    results = []
    world = generate(GenParams(seed=12345, size="small"))
    water = world.water

    results.append(check(
        "elevation is normalised",
        0.0 <= world.elevation.min() and world.elevation.max() <= 1.0,
        f"{world.elevation.min():.3f}..{world.elevation.max():.3f}"))

    land = world.stats["land_fraction"]
    results.append(check("land covers a sensible share of the map",
                         0.05 < land < 0.75, f"{land:.2f}"))

    results.append(check("land and ocean never overlap",
                         not (water["land"] & water["ocean"]).any()))

    results.append(check("rivers only run on land",
                         not (water["river"] & ~water["land"]).any()))

    results.append(check("the map has at least one river",
                         water["river"].sum() > 0, f"{int(water['river'].sum())} cells"))

    filled = water["filled"]
    results.append(check("depression filling never lowers ground",
                         bool((filled >= world.elevation - 1e-5).all())))

    results.append(check("temperature stays in range",
                         0.0 <= world.temperature.min() and world.temperature.max() <= 1.0))
    results.append(check("rainfall stays in range",
                         0.0 <= world.rainfall.min() and world.rainfall.max() <= 1.0))

    results.append(check("cold poles, warm middle",
                         world.temperature[world.height // 2].mean()
                         > world.temperature[0].mean()))

    again = generate(GenParams(seed=12345, size="small"))
    results.append(check("the same seed gives the same world",
                         np.array_equal(world.elevation, again.elevation)))

    other = generate(GenParams(seed=999, size="small"))
    results.append(check("a different seed gives a different world",
                         not np.array_equal(world.elevation, other.elevation)))

    results.append(check("every land cell has a biome",
                         bool((world.biomes[water["land"]] >= 0).all())))

    passed = sum(results)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
