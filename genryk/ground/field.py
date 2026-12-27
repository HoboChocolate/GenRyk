"""The ground as a continuous function of world position, in metres.

The simulation grid gives the shape of the land at kilometre scale; hashed
value-noise octaves invent everything below that, keyed to world position so
the same patch of ground always looks the same. This is exactly what the 2-D
map renderer does with ``detail_octaves``, carried down to metres so a person
standing on the map has something under their boots.

Headless on purpose: no pygame, no display, nothing but numpy. Every entry
point takes and returns arrays so the ray marcher can ask about a million
places at once.
"""

import math

import numpy as np

# --- the invented-detail law ------------------------------------------------
# Coarsest invented octave, its amplitude at full ruggedness, and the decay per
# octave (H ~ 0.84: smooth hills, crisp ground). Tuned by eye; do not drift.
DETAIL_WAVE0 = 1000.0      # metres
DETAIL_AMP0 = 70.0         # metres at ruggedness 1.0
DETAIL_FALLOFF = 0.58
DETAIL_MAXOCT = 12

# Micro-relief (hummocks, tussocks, stones) fades in under this footprint.
MICRO_FOOTPRINT = 9.0
# Canopy stops being modelled as a shell past this footprint.
CANOPY_FOOTPRINT = 160.0

_HX = np.uint32(73856093)
_HY = np.uint32(19349663)
_HS = np.uint32(83492791)
_HM = np.uint32(1274126177)
_HMASK = np.uint32(0xFFFFFF)
_HNORM = np.float32(1.0 / 0xFFFFFF)

NO_WATER = -1e9            # water_z sentinel: no standing water here

# How tall the tree cover stands, by biome id. Woodland has to be a lumpy
# shell sitting on the ground or it reads as green paint.
CANOPY_M = {
    8: 14.0,    # taiga
    10: 24.0,   # temperate rainforest
    11: 19.0,   # temperate forest
    13: 2.2,    # shrubland
    15: 4.5,    # savanna
    16: 17.0,   # tropical seasonal forest
    17: 26.0,   # tropical rainforest
    18: 3.0,    # wetland
}


def _sstep(t):
    return t * t * (np.float32(3.0) - np.float32(2.0) * t)


def vnoise(x, y, seed, ox=0, oy=0):
    """Smoothstep-interpolated value noise on the unit lattice.

    ``ox``/``oy`` shift the integer lattice without touching the floats, which
    is how a sample a long way from the origin keeps its precision: see
    local_noise().
    """
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    fx = np.floor(x)
    fy = np.floor(y)
    tx = _sstep(x - fx)
    ty = _sstep(y - fy)
    ix = (fx.astype(np.int64) + int(ox)).astype(np.uint32)
    iy = (fy.astype(np.int64) + int(oy)).astype(np.uint32)
    # (ix + 1) * _HX == ix * _HX + _HX, so the multiply is done once per axis.
    hx0 = ix * _HX
    hx1 = hx0 + _HX
    hy0 = iy * _HY
    hy1 = hy0 + _HY
    s = np.uint32(int(seed) * 83492791 & 0xFFFFFFFF)

    def mix(hx, hy):
        h = (hx ^ hy) ^ s
        h = (h ^ (h >> np.uint32(15))) * _HM
        h = h ^ (h >> np.uint32(16))
        return (h & _HMASK).astype(np.float32) * _HNORM

    a = mix(hx0, hy0)
    b = mix(hx1, hy0)
    c = mix(hx0, hy1)
    d = mix(hx1, hy1)
    top = a + (b - a) * tx
    bot = c + (d - c) * tx
    return top + (bot - top) * ty


def local_noise(lx, ly, ax, ay, freq, seed, offx=0.0, offy=0.0):
    """Value noise at ``(ax + lx, ay + ly) * freq``, evaluated precisely.

    A float32 world metre near the far corner of a continent carries about
    three centimetres of precision, so multiplying it by a frequency fine
    enough to show stones throws the detail away before the hash ever sees it.
    Splitting the position into a float64 anchor and a small float32 offset,
    and carrying the anchor's whole part as an integer lattice shift, puts the
    precision back without changing what the noise field is.
    """
    px = float(ax) * freq + offx
    py = float(ay) * freq + offy
    ox = math.floor(px)
    oy = math.floor(py)
    f = np.float32(freq)
    return vnoise(lx * f + np.float32(px - ox), ly * f + np.float32(py - oy),
                  seed, ox, oy)


def smooth_sample(grids, cx, cy, gw, gh):
    """Smoothstep bilinear lookup into flattened cell grids.

    ``grids`` is (k, gh*gw); ``cx``, ``cy`` are cell coordinates. Returns
    (k, n). Shared by the height function and by anything else that has to
    read a per-cell field without showing the cells.
    """
    cx = np.clip(cx, 0.0, gw - 1.001)
    cy = np.clip(cy, 0.0, gh - 1.001)
    x0 = cx.astype(np.int32)
    y0 = cy.astype(np.int32)
    tx = _sstep(cx - x0)
    ty = _sstep(cy - y0)
    x1 = np.minimum(x0 + 1, gw - 1)
    y1 = np.minimum(y0 + 1, gh - 1)
    row0 = y0 * gw
    row1 = y1 * gw
    a = grids[:, row0 + x0]
    b = grids[:, row0 + x1]
    c = grids[:, row1 + x0]
    d = grids[:, row1 + x1]
    top = a + (b - a) * tx
    bot = c + (d - c) * tx
    return top + (bot - top) * ty


class GroundField:
    """Continuous elevation, biome and canopy over one generated world.

    ``carver`` is an optional object with
    ``carve(mx, my, h, footprint) -> (h_out, water_z)``, both float32 arrays
    shaped like ``mx``; ``water_z`` is ``NO_WATER`` where there is no standing
    water. It is how river and lake geometry gets into the ground; ``None``
    means a world without them.
    """

    def __init__(self, world, carver=None):
        self.world = world
        self.carver = carver
        self._carver_failed = False

        params = world.params
        self.cell_m = float(getattr(params, "cell_m", 2000.0))
        self.max_alt_m = float(getattr(params, "max_alt_m", 4200.0))
        self.sea_level = float(getattr(params, "sea_level", 0.32))
        self.seed = int(getattr(params, "seed", 0))

        elev = np.ascontiguousarray(world.elevation, dtype=np.float32)
        self.gh, self.gw = elev.shape
        rugg = np.ascontiguousarray(world.ruggedness, dtype=np.float32)
        self.biomes = np.ascontiguousarray(world.biomes, dtype=np.int16)

        canopy = np.zeros(elev.shape, dtype=np.float32)
        for bid, metres in CANOPY_M.items():
            canopy[self.biomes == bid] = metres

        # One stacked, flattened array so a grid lookup gathers elevation,
        # ruggedness and canopy from the same four indices.
        self._grids = np.ascontiguousarray(
            np.stack([elev.ravel(), rugg.ravel(), canopy.ravel()]))

        # Elevation 1.0 stands max_alt_m above sea level; the sea surface is
        # z = 0 by definition, so land below sea level comes out negative.
        self._alt_scale = np.float32(self.max_alt_m / max(1.0 - self.sea_level, 1e-6))
        self._sea = np.float32(self.sea_level)

        # The ceiling a ray can be certain to have cleared.
        self.max_terrain_m = float(
            (float(elev.max()) - self.sea_level) * self._alt_scale
            + DETAIL_AMP0 * 2.0 + 40.0)

    # -- grid sampling -------------------------------------------------------
    def cell_xy(self, mx, my):
        """World metres -> fractional cell coordinates.

        Cell (i, j) is centred at ((i+0.5)*cell_m, (j+0.5)*cell_m), which is
        the convention ground_at, biome_at and hydrology.river_paths already
        use. Sampling the grid without this half-cell shift puts every river
        half a cell out of its own valley.
        """
        inv = np.float32(1.0 / self.cell_m)
        half = np.float32(0.5)
        return mx * inv - half, my * inv - half

    def _sample(self, cx, cy):
        """Smoothstep bilinear lookup -> (elev, ruggedness, canopy)."""
        out = smooth_sample(self._grids, cx, cy, self.gw, self.gh)
        return out[0], out[1], out[2]

    # -- the height function -------------------------------------------------
    def _bare_height(self, mx, my, footprint, local=None):
        """Ground height before any river carving, metres above sea level."""
        e, rug, can = self._sample(*self.cell_xy(mx, my))
        if local is None:
            lx, ly, ax, ay = mx, my, 0.0, 0.0
        else:
            lx, ly, ax, ay = local

        def N(freq, seed, offx=0.0, offy=0.0):
            return local_noise(lx, ly, ax, ay, freq, seed, offx, offy)
        h = (e - self._sea) * self._alt_scale

        scalar_fp = np.isscalar(footprint) or np.ndim(footprint) == 0
        if scalar_fp:
            fp = np.float32(max(float(footprint), 1e-6))
            fp_min = float(fp)
        else:
            fp = np.maximum(np.asarray(footprint, np.float32), np.float32(1e-6))
            fp_min = float(fp.min())

        # Invented octaves, coarse to fine. An octave finer than the sample's
        # own footprint would only alias, so instead of appearing all at once
        # the finest band fades in as the footprint shrinks - the same
        # level-of-detail idea as the 2-D renderer's detail_octaves().
        amp = DETAIL_AMP0 * (np.float32(0.16) + np.float32(0.84) * rug)
        wave = DETAIL_WAVE0
        for i in range(DETAIL_MAXOCT):
            if wave < 0.008 * fp_min:
                break                      # finer than anything here can see
            w = np.float32(wave * 0.5) / fp
            if scalar_fp:
                k = amp * np.float32(min(1.0, float(w)))
            else:
                k = amp * np.minimum(w, np.float32(1.0))
            h = h + k * (N(1.0 / wave, 101 + i * 7, i * 37.19, i * 11.73)
                         - np.float32(0.5))
            amp = amp * np.float32(DETAIL_FALLOFF)
            wave *= 0.5

        # Close up, ground is never smooth: hummocks, tussocks, stones.
        if fp_min < MICRO_FOOTPRINT:
            k = np.float32(1.0) - fp / np.float32(MICRO_FOOTPRINT)
            k = np.clip(k, 0.0, 1.0)
            micro = ((N(0.085, 400) - np.float32(0.5)) * np.float32(1.70)
                     + (N(0.32, 401) - np.float32(0.5)) * np.float32(0.52))
            if fp_min < 2.0:
                k2 = np.clip(np.float32(1.0) - fp / np.float32(2.0), 0.0, 1.0)
                micro = micro + (N(1.15, 402) - np.float32(0.5)) * np.float32(0.26) * k2
            # Underfoot the ground is clods and stones, not a surface.
            if fp_min < 0.45:
                k3 = np.clip(np.float32(1.0) - fp / np.float32(0.45), 0.0, 1.0)
                micro = micro + (N(3.3, 403) - np.float32(0.5)) * np.float32(0.105) * k3
            if fp_min < 0.12:
                k4 = np.clip(np.float32(1.0) - fp / np.float32(0.12), 0.0, 1.0)
                micro = micro + (N(11.0, 404) - np.float32(0.5)) * np.float32(0.034) * k4
            if fp_min < 0.035:
                k5 = np.clip(np.float32(1.0) - fp / np.float32(0.035), 0.0, 1.0)
                micro = micro + (N(38.0, 405) - np.float32(0.5)) * np.float32(0.0105) * k5
            h += micro * (np.float32(0.55) + np.float32(0.45) * rug) * k * k

        # Woodland: crowns, and the clearings between stands.
        if fp_min < CANOPY_FOOTPRINT:
            stand = N(0.0062, 311)
            cover = stand * np.float32(0.75) + np.float32(0.25)
            crown = N(0.085, 312)
            if fp_min < 14.0:
                lump = N(0.26, 313) - np.float32(0.5)
                if not scalar_fp:
                    lump = np.where(fp < np.float32(14.0), lump, np.float32(0.0))
            else:
                lump = np.float32(0.0)
            fade = np.clip((np.float32(CANOPY_FOOTPRINT) - fp) / np.float32(70.0), 0.0, 1.0)
            h += (can * cover
                  * (np.float32(0.45) + np.float32(0.75) * crown + np.float32(0.28) * lump)
                  * fade)

        return h.astype(np.float32, copy=False)

    def _carve(self, mx, my, h, footprint):
        """Apply the river carver, if there is one. -> (h, water_z or None)."""
        if self.carver is None or self._carver_failed:
            return h, None
        try:
            h_out, water_z = self.carver.carve(mx, my, h, footprint)
            h_out = np.asarray(h_out, dtype=np.float32)
            water_z = np.asarray(water_z, dtype=np.float32)
            if h_out.shape != np.shape(mx) or water_z.shape != np.shape(mx):
                raise ValueError("carver returned the wrong shape")
            return h_out, water_z
        except Exception as exc:                      # a half-built carver
            self._carver_failed = True
            print(f"[ground] carver disabled: {exc!r}")
            return h, None

    def surface(self, mx, my, footprint, local=None):
        """-> (ground height, water surface height or None), float32 metres.

        The water surface is ``NO_WATER`` where there is no standing water, so
        ``water_z > h`` is the test for 'this place is wet'.
        """
        h = self._bare_height(mx, my, footprint, local)
        return self._carve(mx, my, h, footprint)

    def height(self, mx, my, footprint, local=None):
        """Terrain height in metres above sea level.

        ``mx``, ``my``: float32 arrays of world metres, same shape.
        ``footprint``: scalar or same-shaped array, the width in metres this
        sample stands for.
        """
        return self.surface(mx, my, footprint, local)[0]

    # -- lookups -------------------------------------------------------------
    def biome_at(self, mx, my):
        """Biome id at a world position. -> int16 array."""
        cx = np.clip((np.asarray(mx, np.float32) / self.cell_m).astype(np.int32),
                     0, self.gw - 1)
        cy = np.clip((np.asarray(my, np.float32) / self.cell_m).astype(np.int32),
                     0, self.gh - 1)
        return self.biomes[cy, cx]

    def ground_at(self, cell_x, cell_y):
        """Height in metres at a cell centre, at a boot-sized footprint."""
        mx = np.float32((float(cell_x) + 0.5) * self.cell_m)
        my = np.float32((float(cell_y) + 0.5) * self.cell_m)
        return float(self.height(np.array([mx], np.float32),
                                 np.array([my], np.float32), 0.05)[0])
