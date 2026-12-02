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
