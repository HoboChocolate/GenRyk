"""Temperature and rainfall.

Temperature is latitude minus an altitude lapse rate. Rainfall is simulated
by marching air across the map along prevailing winds: it picks up moisture
over water and drops it over land, dropping far more where the ground rises.
That is what produces wet windward coasts and dry rain shadows inland.
"""

import numpy as np

from . import noise as nz


def temperature(elev, params, rng):
    """0 = polar, 1 = equatorial."""
    h, w = elev.shape
    sea = float(params.sea_level)

    lat = np.abs(np.linspace(-1.0, 1.0, h, dtype=np.float32))[:, None]
    band = np.clip(np.cos(lat * (np.pi / 2.0)), 0.0, 1.0) ** 0.75   # warm middle, cold poles

    wobble = nz.fbm(rng, (h, w), cells=3, octaves=4, persistence=0.5)
    t = band * 0.88 + (wobble - 0.5) * 0.14

    # Altitude lapse: high ground is cold whatever the latitude.
    alt = np.clip((elev - sea) / max(1.0 - sea, 1e-3), 0.0, 1.0)
    t = t - np.where(elev >= sea, alt ** 1.15 * 0.55, 0.0)

    t = t + (float(np.clip(params.world_temp, 0.0, 1.0)) - 0.5) * 0.45
    return np.clip(t, 0.0, 1.0).astype(np.float32)


def _wind_direction(h):
    """Trade easterlies in the tropics, westerlies mid-latitude, polar easterlies."""
    lat = np.abs(np.linspace(-1.0, 1.0, h))
    return np.where(lat < 0.33, -1, np.where(lat < 0.68, 1, -1)).astype(np.int8)


def rainfall(elev, water, params, rng):
    """0 = arid, 1 = soaking. Simulated by advecting moisture along the winds."""
    h, w = elev.shape
    sea = float(params.sea_level)
    is_water = water["ocean"] | water["lake"]
    relief = np.clip((elev - sea) / max(1.0 - sea, 1e-3), 0.0, 1.0)
    relief = np.where(elev >= sea, relief, 0.0).astype(np.float32)

    rain = np.zeros((h, w), dtype=np.float32)
    dirs = _wind_direction(h)

    for d in (-1, 1):
        rows = np.nonzero(dirs == d)[0]
        if rows.size == 0:
            continue
        cols = range(w) if d == 1 else range(w - 1, -1, -1)
        carry = np.full(rows.size, 0.35, dtype=np.float32)
        prev = relief[rows, 0 if d == 1 else w - 1].copy()

        for x in cols:
            wet = is_water[rows, x]
            ground = relief[rows, x]
            # Evaporation over water, orographic lift over rising ground.
            carry = np.where(wet, np.minimum(1.0, carry + 0.22), carry)
            rise = np.clip(ground - prev, 0.0, None)
            drop = np.where(wet, carry * 0.04, carry * (0.030 + 3.2 * rise))
            drop = np.minimum(drop, carry)
            rain[rows, x] = drop
            # Some of what falls on land is recycled rather than lost, so big
            # continents are not bone dry the moment you step inland.
            carry = carry - drop * 0.62
            carry = np.where(wet, carry, np.minimum(1.0, carry + 0.012))
            prev = ground

    rain = nz.blur(rain, 2)
    speckle = nz.fbm(rng, (h, w), cells=5, octaves=4, persistence=0.5)
    rain = rain * 0.80 + speckle * 0.20

    # Spread the land values evenly over 0..1. The simulation gives a good
    # *ordering* of wet to dry but a very skewed spread, and the biome
    # thresholds need a predictable distribution to stay varied on any seed.
    land = elev >= sea
    rain = _rank_normalise(rain, land)

    # Global dial: bend the curve rather than scaling, so the wettest places
    # stay wet and the dry ones move most.
    dial = float(np.clip(params.rainfall, 0.0, 1.0))
    gamma = 2.0 ** ((0.5 - dial) * 2.0)
    rain = np.clip(rain, 0.0, 1.0) ** gamma
    return rain.astype(np.float32)


def _rank_normalise(field, mask):
    """Replace values inside the mask by their rank, scaled to 0..1."""
    out = np.zeros_like(field, dtype=np.float32)
    idx = np.nonzero(mask.ravel())[0]
    if idx.size == 0:
        return out
    vals = field.ravel()[idx]
    order = np.argsort(vals, kind="stable")
    ranks = np.empty(idx.size, dtype=np.float32)
    ranks[order] = np.linspace(0.0, 1.0, idx.size, dtype=np.float32)
    flat = out.ravel()
    flat[idx] = ranks
    return flat.reshape(field.shape)
