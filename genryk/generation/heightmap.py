"""Continent shaping: turn noise into a believable landmass."""

import numpy as np

from . import noise as nz


def _coords(shape):
    h, w = shape
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    return yy, xx


def domain_warp(field, rng, strength=0.06, cells=3):
    """Displace every sample by a noise vector.

    This is what stops a mask looking like overlapping ellipses: coastlines
    pick up fjords, spits and peninsulas instead of smooth arcs.
    """
    h, w = field.shape
    wx = (nz.fbm(rng, field.shape, cells=cells, octaves=4, persistence=0.5) - 0.5) * 2.0
    wy = (nz.fbm(rng, field.shape, cells=cells, octaves=4, persistence=0.5) - 0.5) * 2.0
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    yi = np.clip(ys + wy * strength * h, 0, h - 1).astype(np.int32)
    xi = np.clip(xs + wx * strength * w, 0, w - 1).astype(np.int32)
    return field[yi, xi]


def continent_mask(rng, shape, continent_size=0.62):
    """A warped mask: 1 well inland, 0 out at sea.

    Lobes are strung along a wandering spine so the result is one cohesive
    landmass with peninsulas, not a scatter of islands.
    """
    yy, xx = _coords(shape)

    # Walk a short spine across the middle of the map and hang lobes off it.
    n_lobes = int(rng.integers(5, 9))
    cx, cy = float(rng.uniform(-0.25, 0.25)), float(rng.uniform(-0.20, 0.20))
    ang = float(rng.uniform(0.0, np.pi * 2.0))
    step = 0.52 * continent_size

    field = np.zeros(shape, dtype=np.float32)
    for _ in range(n_lobes):
        rx = float(rng.uniform(0.34, 0.78)) * continent_size
        ry = float(rng.uniform(0.34, 0.78)) * continent_size
        d = ((xx - cx) / max(rx, 1e-3)) ** 2 + ((yy - cy) / max(ry, 1e-3)) ** 2
        field = np.maximum(field, np.exp(-d * 1.5))
        ang += float(rng.uniform(-1.3, 1.3))
        cx += np.cos(ang) * step * float(rng.uniform(0.6, 1.1))
        cy += np.sin(ang) * step * float(rng.uniform(0.6, 1.1))
        cx = float(np.clip(cx, -0.58, 0.58))
        cy = float(np.clip(cy, -0.50, 0.50))

    field = domain_warp(field, rng, strength=0.07, cells=3)
    field = nz.blur(field, 1)

    # Fade to sea at the map border so the continent never runs off the edge.
    edge = np.minimum(1.0 - np.abs(xx), 1.0 - np.abs(yy))
    edge = np.clip(np.broadcast_to(edge, shape) / 0.20, 0.0, 1.0) ** 0.8

    mask = nz.normalise(field) * edge
    return mask.astype(np.float32)


def mountain_belts(rng, shape):
    """Long sinuous belts, so ranges run in lines instead of mottling."""
    belt = nz.ridged_fbm(rng, shape, cells=2, octaves=3, persistence=0.45)
    belt = domain_warp(belt, rng, strength=0.05, cells=2)
    return nz.normalise(nz.blur(belt, 1))


def build_elevation(params):
    """Return (elevation 0..1, mask) for the given GenParams."""
    shape = (params.height(), params.width())
    rng = np.random.default_rng(params.seed)

    persistence = 0.38 + 0.30 * float(np.clip(params.roughness, 0.0, 1.0))

    base = nz.fbm(rng, shape, cells=3, octaves=5, persistence=persistence)
    base = domain_warp(base, rng, strength=0.04, cells=4)
    detail = nz.fbm(rng, shape, cells=12, octaves=4, persistence=persistence)

    mask = continent_mask(
        rng, shape, continent_size=float(np.clip(params.continent_size, 0.2, 1.0))
    )

    # Ranges sit where a broad belt field crosses already-high ground, which
    # pushes them inland and leaves the coastal shelf comparatively flat.
    belts = mountain_belts(rng, shape)
    crests = nz.ridged_fbm(rng, shape, cells=6, octaves=3, persistence=0.45)
    orogeny = np.clip((belts - 0.45) / 0.55, 0.0, 1.0) ** 1.3
    mtn = params.mountain_strength * crests * orogeny * (0.35 + 0.85 * base)

    land = nz.normalise(0.62 * base + 0.24 * detail + mtn)

    # The mask sets the broad outline; the terrain noise is added on top with
    # real amplitude so the coastline crinkles at every scale instead of
    # tracing a smooth contour of the mask.
    coastal = 0.30 + 0.26 * float(np.clip(params.island_chance, 0.0, 1.0))
    elev = (mask ** 0.70) * (0.52 + 0.48 * land) + coastal * (land - 0.52)
    elev = np.clip(elev, 0.0, None)

    elev = nz.normalise(elev)

    # Hypsometric curve: on a real continent most land is low plain and only a
    # small fraction is high ground. Without this the interior reads as one
    # vast plateau and the snow line swallows it.
    sea = float(np.clip(params.sea_level, 0.01, 0.95))
    above = np.clip((elev - sea) / max(1.0 - sea, 1e-3), 0.0, 1.0) ** 1.75
    elev = np.where(elev >= sea, sea + above * (1.0 - sea), elev)

    return elev.astype(np.float32), mask
