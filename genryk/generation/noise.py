"""Numpy-only value noise. No external noise library needed."""

import numpy as np


def _smoothstep(t):
    return t * t * (3.0 - 2.0 * t)


def _octave(rng, shape, cells_y, cells_x):
    """One octave of smoothed value noise, shape (H, W), values in 0..1."""
    h, w = shape
    gy = max(1, int(cells_y))
    gx = max(1, int(cells_x))
    grid = rng.random((gy + 1, gx + 1))

    ys = np.linspace(0.0, gy, h, endpoint=False)
    xs = np.linspace(0.0, gx, w, endpoint=False)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    fy = _smoothstep(ys - y0)[:, None]
    fx = _smoothstep(xs - x0)[None, :]
    y1 = np.minimum(y0 + 1, gy)
    x1 = np.minimum(x0 + 1, gx)

    v00 = grid[np.ix_(y0, x0)]
    v01 = grid[np.ix_(y0, x1)]
    v10 = grid[np.ix_(y1, x0)]
    v11 = grid[np.ix_(y1, x1)]

    top = v00 + (v01 - v00) * fx
    bot = v10 + (v11 - v10) * fx
    return top + (bot - top) * fy


def fbm(rng, shape, cells=3, octaves=6, persistence=0.5, lacunarity=2.0):
    """Fractal brownian motion. Returns array in 0..1."""
    h, w = shape
    aspect = w / h
    total = np.zeros(shape, dtype=np.float32)
    amp = 1.0
    norm = 0.0
    cy = cells
    for _ in range(octaves):
        total += amp * _octave(rng, shape, cy, cy * aspect)
        norm += amp
        amp *= persistence
        cy *= lacunarity
    out = total / max(norm, 1e-6)
    return out.astype(np.float32)


def ridged_fbm(rng, shape, cells=4, octaves=5, persistence=0.5, lacunarity=2.0):
    """Ridged multifractal - gives mountain-range style crests. Returns 0..1."""
    h, w = shape
    aspect = w / h
    total = np.zeros(shape, dtype=np.float32)
    amp = 1.0
    norm = 0.0
    cy = cells
    for _ in range(octaves):
        n = _octave(rng, shape, cy, cy * aspect)
        ridge = 1.0 - np.abs(n * 2.0 - 1.0)
        total += amp * (ridge ** 2)
        norm += amp
        amp *= persistence
        cy *= lacunarity
    out = total / max(norm, 1e-6)
    return out.astype(np.float32)


def normalise(a):
    """Rescale to 0..1."""
    lo = float(a.min())
    hi = float(a.max())
    if hi - lo < 1e-9:
        return np.zeros_like(a, dtype=np.float32)
    return ((a - lo) / (hi - lo)).astype(np.float32)


def blur(a, passes=1):
    """Cheap 3x3 box blur using edge-padded shifts."""
    out = a.astype(np.float32)
    for _ in range(passes):
        p = np.pad(out, 1, mode="edge")
        out = (
            p[0:-2, 0:-2] + p[0:-2, 1:-1] + p[0:-2, 2:]
            + p[1:-1, 0:-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
            + p[2:, 0:-2] + p[2:, 1:-1] + p[2:, 2:]
        ) / 9.0
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Coordinate-addressable noise.
#
# Everything above builds a random grid sized to its output, which is fine for
# generating a world once but cannot be asked "what is the value at x = 141.37".
# The renderer needs exactly that: when the view magnifies past one pixel per
# cell, it has to invent detail finer than the simulation grid, and that detail
# must be identical every time the same patch of world is drawn - otherwise it
# would crawl as you pan. Hashing the integer lattice gives repeatable values
# at any coordinate without storing anything.
# ---------------------------------------------------------------------------

_MIX_X = np.int32(73856093)
_MIX_Y = np.int32(19349663)
_MIX_S = np.int32(83492791)
_MIX_A = np.int32(1274126177)
_MASK = np.int32(0xFFFFFF)
_INV_MASK = np.float32(1.0 / 0xFFFFFF)


def _wrap32(value):
    """Fold a Python int into signed 32-bit range.

    The hash relies on multiplication wrapping around. Array operations wrap
    silently, but the same arithmetic on a plain scalar raises an overflow
    warning, so the scalar term is folded explicitly here instead.
    """
    value &= 0xFFFFFFFF
    return np.int32(value - 0x100000000 if value >= 0x80000000 else value)


def _lattice(hx, hy, seed_mix):
    """Repeatable value in 0..1 from pre-mixed row and column terms.

    ``hx`` and ``hy`` arrive already multiplied and still one-dimensional, so
    the first full-size array this touches is the XOR. Everything here is
    int32 rather than int64: half the memory traffic, and this is the hottest
    loop in the renderer.
    """
    h = (hx ^ hy ^ seed_mix) * _MIX_A
    h = (h ^ (h >> np.int32(15))) * _MIX_A
    return ((h >> np.int32(6)) & _MASK).astype(np.float32) * _INV_MASK


def value_noise_at(x, y, seed):
    """Smooth value noise sampled at float coordinates.

    ``x`` and ``y`` broadcast against each other, so the renderer can pass a
    row vector and a column vector instead of building full coordinate grids.
    """
    fx = np.floor(x)
    fy = np.floor(y)
    tx = (x - fx).astype(np.float32)
    ty = (y - fy).astype(np.float32)
    tx = tx * tx * (3.0 - 2.0 * tx)
    ty = ty * ty * (3.0 - 2.0 * ty)

    ix = fx.astype(np.int32)
    iy = fy.astype(np.int32)
    hx0 = ix * _MIX_X
    hx1 = (ix + np.int32(1)) * _MIX_X
    hy0 = iy * _MIX_Y
    hy1 = (iy + np.int32(1)) * _MIX_Y
    seed_mix = _wrap32(int(seed) * 83492791)

    top = _lattice(hx0, hy0, seed_mix)
    top = top + (_lattice(hx1, hy0, seed_mix) - top) * tx
    bot = _lattice(hx0, hy1, seed_mix)
    bot = bot + (_lattice(hx1, hy1, seed_mix) - bot) * tx
    return top + (bot - top) * ty


def detail_at(x, y, seed, octaves, base_frequency=2.0, persistence=0.55):
    """Signed fBm detail at float coordinates.

    ``octaves`` is fractional on purpose. The renderer raises it as the view
    magnifies, and the partial octave lets the newest, finest band fade in
    rather than appear all at once - without that, detail visibly pops on at
    certain zoom levels.

    The result is divided by the sum the series would reach given unlimited
    octaves, not by the sum actually used. Normalising by what was used would
    rescale the whole field every time an octave was added, undoing the fade
    and producing a jump at each whole number.
    """
    whole = int(np.floor(octaves))
    frac = float(octaves) - whole
    if whole <= 0 and frac <= 1e-3:
        return None

    limit = 1.0 / max(1.0 - persistence, 1e-3)
    total = None
    amp = 1.0
    freq = float(base_frequency)
    for i in range(whole + (1 if frac > 1e-3 else 0)):
        weight = amp * (frac if i == whole else 1.0)
        # The offset keeps each octave's lattice off the cell grid, which would
        # otherwise reinforce the very squares this is meant to hide.
        layer = value_noise_at(x * freq + i * 37.19, y * freq + i * 11.73,
                               seed + i * 101)
        layer -= 0.5
        total = layer * weight if total is None else total + layer * weight
        amp *= persistence
        freq *= 2.0
    return (total / limit).astype(np.float32)
