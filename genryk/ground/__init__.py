"""Ground view: the world seen from eye height, standing on it.

``GroundField`` turns the simulation grid into a continuous height, biome and
canopy function in metres; ``render_panorama`` ray-marches that function into a
360-degree equirectangular panorama. Both are headless - numpy only, no
pygame - so they can be rendered in a worker thread and tested without a
display.
"""

from .field import GroundField, NO_WATER
from .march import render_panorama
from .water import WaterCarver

__all__ = ["GroundField", "NO_WATER", "WaterCarver", "render_panorama"]
