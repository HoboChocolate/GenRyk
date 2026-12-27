"""Ray-march a GroundField into a 360-degree panorama.

The terrain is a function, not a mesh, so the only way to see it is to walk
rays into it. Doing that per pixel in numpy is hopeless - a million rays times
a thousand steps - so this exploits the one thing an equirectangular panorama
gives you for free: every pixel in a column shares the same compass bearing.
March one ground track per column, remember the steepest slope seen so far,
and the whole column of pixels falls out of a binary search on that profile.
Same picture as a per-pixel march, roughly a hundredth of the work, and the
silhouette comes out sub-pixel accurate instead of quantised to a step.

Headless: numpy only, no pygame. Safe to run in a worker thread.
"""

import numpy as np

from .field import GroundField, local_noise, smooth_sample, vnoise

# --- look of the place, all tuned by eye in linear light --------------------
FOG_M = 30000.0                     # haze distance at sea level
HAZE_SCALE_M = 1500.0               # air thins with height, so highland is clearer
CLOUD_COVER = 0.550                  # higher = clearer sky
CLOUD_LIFT_M = 1700.0                # cloud base above the viewer, at least
CLOUD_FLOOR_M = 2700.0
CLOUD_SHADOW = 0.50                 # how much of the direct sun a cloud takes
SUN_DIR = (-0.55, -0.62, 0.56)      # behind the viewer's left shoulder, 34 deg up
SKY_ZENITH = (0.075, 0.195, 0.585)
SKY_HORIZON = (0.485, 0.610, 0.757)
GROUND_HAZE = (0.135, 0.167, 0.185)
SEA_DEEP = (0.010, 0.045, 0.073)
LAKE_DEEP = (0.016, 0.052, 0.062)
SAND = (0.612, 0.516, 0.300)
ROCK = (0.177, 0.152, 0.130)
SNOW = (0.888, 0.909, 0.953)
SUNLIT = (1.05, 0.99, 0.86)
SHADE = (0.72, 0.82, 1.05)
SAND_TOP_M = 14.0                   # sand fades out this far above the water
SNOW_BASE_M = 2300.0
SNOW_BAND_M = 800.0
MAX_DIST_M = 90000.0                # rays must carry to the horizon

_FALLBACK_COLOURS = {
    0: (16, 40, 76), 1: (26, 60, 104), 2: (48, 98, 146), 3: (58, 114, 162),
    4: (72, 130, 180), 5: (223, 209, 165), 6: (237, 243, 247),
    7: (151, 157, 137), 8: (56, 92, 72), 9: (169, 165, 141),
    10: (42, 95, 63), 11: (71, 117, 69), 12: (151, 169, 101),
    13: (160, 156, 105), 14: (217, 196, 142), 15: (186, 176, 103),
    16: (96, 136, 70), 17: (45, 106, 56), 18: (97, 129, 88),
    19: (140, 134, 128), 20: (242, 242, 246),
}


# The map palette is a set of symbols, chosen to be told apart at a glance.
# Standing on the ground you are looking at albedo instead, so the colours are
# pulled back toward neutral and down toward what real cover reflects -
# otherwise a forest lit by a 34-degree sun comes out like green velvet.
GROUND_DESAT = 0.34
GROUND_ALBEDO = 0.74
LUMA = (0.2126, 0.7152, 0.0722)


def _biome_lut():
    """Biome albedos in linear light. Palette entries are display sRGB."""
    try:
        from ..render.palette import BIOME_COLOURS as src
    except Exception:
        src = _FALLBACK_COLOURS
    lut = np.full((64, 3), 0.19, dtype=np.float32)
    for bid, rgb in src.items():
        if 0 <= int(bid) < 64:
            lin = np.array([(c / 255.0) ** 2.2 for c in rgb], dtype=np.float32)
            grey = float(lin @ np.array(LUMA, dtype=np.float32))
            lut[int(bid)] = (lin * (1.0 - GROUND_DESAT) + grey * GROUND_DESAT) \
                * GROUND_ALBEDO
    return lut


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.sqrt(float(v @ v))


def _sky(dx, dy, dz, sun):
    """Sky colour down a direction, in linear light. -> (r, g, b) arrays."""
    up = np.maximum(dz, np.float32(0.0))
    k = up ** np.float32(0.55)
    one = np.float32(1.0) - k
    r = np.float32(SKY_HORIZON[0]) * one + np.float32(SKY_ZENITH[0]) * k
    g = np.float32(SKY_HORIZON[1]) * one + np.float32(SKY_ZENITH[1]) * k
    b = np.float32(SKY_HORIZON[2]) * one + np.float32(SKY_ZENITH[2]) * k

    s = np.maximum(dx * sun[0] + dy * sun[1] + dz * sun[2], np.float32(0.0))
    glow = s ** np.float32(180.0) * np.float32(1.4) + s ** np.float32(8.0) * np.float32(0.18)
    r = r + glow
    g = g + glow * np.float32(0.92)
    b = b + glow * np.float32(0.72)

    below = np.maximum(-dz, np.float32(0.0))       # under the horizon: haze
    one = np.float32(1.0) - below
    r = r * one + np.float32(GROUND_HAZE[0]) * below
    g = g * one + np.float32(GROUND_HAZE[1]) * below
    b = b * one + np.float32(GROUND_HAZE[2]) * below
    return r, g, b


def _fog(t, z_eye, z_hit):
    """Aerial perspective. Air thins with height, so a valley forty kilometres
    off goes blue and a peak at the same distance stays sharp."""
    zav = np.float32(0.5) * (np.float32(z_eye) + z_hit)
    dens = np.exp(-np.maximum(zav, np.float32(0.0)) * np.float32(1.0 / HAZE_SCALE_M))
    return np.float32(1.0) - np.exp(-t * dens * np.float32(1.0 / FOG_M))


def _cloud_cover(x, y, foot):
    """Broken cloud as a fractal field on a flat layer. 0 = clear sky."""
    n = np.zeros_like(x)
    amp = np.float32(0.52)
    wave = 5600.0
    for i in range(5):
        if wave < 0.02 * float(np.min(foot)):
            break
        w = np.minimum(np.float32(wave * 0.5) / np.maximum(foot, np.float32(1e-3)),
                       np.float32(1.0))
        n = n + amp * w * (vnoise(x * np.float32(1.0 / wave),
                                  y * np.float32(1.0 / wave), 900 + 5 * i)
                           - np.float32(0.5))
        amp *= np.float32(0.56)
        wave *= 0.41
    n = n + np.float32(0.5)
    c = (n - np.float32(CLOUD_COVER)) * np.float32(1.0 / 0.21)
    c = np.clip(c, 0.0, 1.0)
    return (c * c * (np.float32(3.0) - np.float32(2.0) * c)).astype(np.float32)


def _sky_full(dx, dy, dz, sun, eye, cloud_z, ang):
    """Sky plus a broken cloud layer, in linear light."""
    r, g, b = _sky(dx, dy, dz, sun)
    up = np.flatnonzero(dz > 0.0045)
    if up.size == 0:
        return r, g, b
    dzk = dz[up]
    t = (np.float32(cloud_z - eye[2])) / dzk
    cx = np.float32(eye[0]) + dx[up] * t
    cy = np.float32(eye[1]) + dy[up] * t
    foot = np.maximum(np.float32(ang) * t, np.float32(1.0))
    cover = _cloud_cover(cx, cy, foot)

    # Seen from below: the longer the slant through the layer the more opaque
    # and the darker it gets, so edges glow white and the bellies go grey.
    path = np.clip(np.float32(1.0) / np.maximum(dzk, np.float32(0.05)),
                   1.0, 3.5).astype(np.float32)
    tau = cover * path
    alpha = np.float32(1.0) - np.exp(-np.float32(2.7) * tau)
    lum = np.float32(0.30) + np.float32(1.12) * np.exp(-np.float32(1.85) * tau)
    sdot = np.maximum(dx[up] * sun[0] + dy[up] * sun[1] + dzk * sun[2],
                      np.float32(0.0))
    rim = sdot ** np.float32(5.0) * np.float32(0.45) * np.exp(-tau * np.float32(0.8))
    cr = lum + rim
    cg = lum * np.float32(0.995) + rim * np.float32(0.95)
    cb = lum * np.float32(1.07) + rim * np.float32(0.80)

    # Far down the layer the cloud dissolves into the haze at the horizon.
    fade = np.float32(1.0) - np.exp(-t * np.float32(1.0 / 70000.0))
    one = np.float32(1.0) - fade
    cr = cr * one + r[up] * fade
    cg = cg * one + g[up] * fade
    cb = cb * one + b[up] * fade

    a = alpha
    ia = np.float32(1.0) - a
    r[up] = r[up] * ia + cr * a
    g[up] = g[up] * ia + cg * a
    b[up] = b[up] * ia + cb * a
    return r, g, b


def _steps(near, far, dr_min, rel):
    """Sample distances along a ground track: fine underfoot, then geometric.

    ``rel`` keeps the spacing proportional to the pixel footprint, so the
    silhouette stays about half a pixel accurate the whole way out.
    """
    out = []
    r = float(near)
    while r < far:
        out.append(r)
        r += max(dr_min, rel * r)
    out.append(float(far))
    return np.asarray(out, dtype=np.float32)


def render_panorama(field, cell_x, cell_y, width=1440, height=720,
                    eye_height_m=1.7, progress=None, supersample=None):
    """Equirectangular 360x180 panorama from a cell of the world.

    ``field``: a GroundField. ``progress``: optional callable(fraction) called
    a few dozen times with increasing values, ending at 1.0.

    Longitude 0 sits at the image centre and looks along +y (south in grid
    terms). The left edge looks along -y (north) and bearing turns clockwise
    with x, so the strip reads north, east, south, west, north - what a camera
    sweeps when the person turns to their right. Returns a
    (height, width, 3) uint8 array.
    """
    if not isinstance(field, GroundField):
        raise TypeError("render_panorama wants a GroundField")
    width = int(width)
    height = int(height)
    if width < 4 or height < 2:
        raise ValueError("panorama too small")

    def tell(f):
        if progress is not None:
            progress(min(1.0, max(0.0, float(f))))

    tell(0.0)

    if supersample is None:
        # 2x2 is worth paying for at ordinary sizes: terrain silhouettes are
        # the one thing a hard pixel edge ruins.
        supersample = 2 if width * height <= 1440 * 760 else 1
    ss = max(1, int(supersample))
    cols = width * ss
    rows = height * ss

    sun = _unit(SUN_DIR)
    lut = _biome_lut()
    # Biome colour as a continuous field. Looking up the nearest cell paints
    # the land in two-kilometre rectangles, which is the single most
    # artificial thing a ground view can do; sampling it smoothly and warping
    # the lookup with a little noise gives boundaries that wander.
    cgrid = np.ascontiguousarray(
        lut[np.clip(field.biomes.astype(np.int32), 0, 63).ravel()].T)

    # -- where the eye is ----------------------------------------------------
    eye_x = (float(cell_x) + 0.5) * field.cell_m
    eye_y = (float(cell_y) + 0.5) * field.cell_m
    ground = field.ground_at(cell_x, cell_y)
    # Clicking the sea or a lake on the map is an obvious thing to do, and an
    # eye below the waterline would show nothing but the inside of the water,
    # so the viewpoint floats up to whatever surface is there.
    _, _wz = field.surface(np.float32([eye_x]), np.float32([eye_y]), 0.05)
    standing = 0.0 if _wz is None else max(0.0, float(_wz[0]))
    eye_z = max(ground, standing, 0.0) + float(eye_height_m)
    eye = (eye_x, eye_y, eye_z)
    cloud_z = max(eye_z + CLOUD_LIFT_M, CLOUD_FLOOR_M)

    # -- one ground track per column ----------------------------------------
    # The grid's axes are x east and y south, which is left-handed, so a
    # panorama built from (sin lon, cos lon) comes out mirrored: facing south
    # you would see east on your right, and a viewer turning right would see
    # the world turn left. Negating the east component puts the strip in the
    # order a real camera sweeps: north, east, south, west.
    lon = ((np.arange(cols, dtype=np.float64) + 0.5) / cols) * 2.0 * np.pi - np.pi
    sx = (-np.sin(lon)).astype(np.float32)
    sy = np.cos(lon).astype(np.float32)

    ang = float(2.0 * np.pi / cols)             # radians per sample, both ways
    rs = _steps(0.5, MAX_DIST_M, 0.5, 0.5 * ang)
    nsteps = rs.size

    slope = np.empty((nsteps, cols), dtype=np.float32)
    wet = np.zeros((nsteps, cols), dtype=bool)
    ex = np.float32(eye_x)
    ey = np.float32(eye_y)
    ez = np.float32(eye_z)
    report_every = max(1, nsteps // 40)
    for j in range(nsteps):
        r = rs[j]
        lx = sx * r
        ly = sy * r
        h, water_z = field.surface(ex + lx, ey + ly, float(ang * r),
                                   local=(lx, ly, eye_x, eye_y))
        if water_z is not None:
            w = water_z > h
            wet[j] = w
            h = np.where(w, water_z, h)
        slope[j] = (h - ez) * np.float32(1.0 / r)
        if j % report_every == 0:
            tell(0.02 + 0.52 * j / nsteps)

    # The steepest slope seen so far is the skyline: a pixel is terrain the
    # moment the running maximum rises past the pixel's own slope.
    horizon = np.maximum.accumulate(slope, axis=0)
    del slope
    tell(0.56)

    # -- pixel directions ----------------------------------------------------
    lat = (0.5 - (np.arange(rows, dtype=np.float64) + 0.5) / rows) * np.pi
    sl = np.sin(lat).astype(np.float32)
    cl = np.maximum(np.cos(lat), 1e-4).astype(np.float32)
    m_row = (sl / cl).astype(np.float32)         # rise per metre of ground track

    # Which step each pixel's slope is first overtaken at. The profile is
    # non-decreasing by construction, so this is a binary search per column.
    idx = np.empty((rows, cols), dtype=np.int32)
    mq = m_row.astype(np.float32)
    for c in range(cols):
        idx[:, c] = np.searchsorted(horizon[:, c], mq, side="right")
    tell(0.60)

    out = np.empty((height, width, 3), dtype=np.uint8)
    band_rows = ss * 24
    nbands = (rows + band_rows - 1) // band_rows
    col_ix = np.arange(cols, dtype=np.int32)

    # Bands are nothing like equal work: the top of the frame is sky and costs
    # nothing, the bottom is ground a few metres away and needs every octave.
    # Weighting the progress by that is the difference between a bar that
    # moves and a bar that sits at 82% for twenty seconds.
    _hit = idx < nsteps
    _near = idx < max(1, int(nsteps * 0.55))
    costs = np.array([float(_hit[b * band_rows:(b + 1) * band_rows].sum()
                            + 2.0 * _near[b * band_rows:(b + 1) * band_rows].sum())
                      + 0.08 * band_rows * cols for b in range(nbands)])
    costs = np.cumsum(costs)
    costs /= max(costs[-1], 1.0)

    for band in range(nbands):
        r0 = band * band_rows
        r1 = min(rows, r0 + band_rows)
        nb = r1 - r0
        bi = idx[r0:r1]
        bm = m_row[r0:r1, None]
        bcl = cl[r0:r1, None]
        bsl = sl[r0:r1, None]

        hit = bi < nsteps
        j = np.clip(bi, 1, nsteps - 1)
        jm = j - 1
        cols_b = np.broadcast_to(col_ix, (nb, cols))
        h0 = horizon[jm, cols_b]
        h1 = horizon[j, cols_b]
        frac = np.clip((bm - h0) / np.maximum(h1 - h0, np.float32(1e-12)),
                       0.0, 1.0).astype(np.float32)
        r_hit = rs[jm] + frac * (rs[j] - rs[jm])
        # Rays steep enough to be underground at the first sample: they land at
        # the viewer's own feet, so solve for that directly.
        first = bi == 0
        if first.any():
            r_hit = np.where(
                first,
                np.clip(np.float32(-eye_height_m) / np.minimum(bm, np.float32(-1e-4)),
                        1e-3, rs[0]).astype(np.float32),
                r_hit)
        r_hit = np.where(hit, r_hit, np.float32(MAX_DIST_M * 2.0)).astype(np.float32)
        wet_hit = wet[j, cols_b] & hit

        # The sea, and any lake surface the carver put in, are flat planes.
        r_sea = np.broadcast_to(
            np.where(bm < np.float32(-1e-7),
                     np.float32(-eye_z) / np.minimum(bm, np.float32(-1e-7)),
                     np.float32(MAX_DIST_M * 4.0)).astype(np.float32),
            (nb, cols))
        sea = (eye_z > 0.0) & (r_sea < r_hit) & (r_sea < np.float32(MAX_DIST_M))

        col_r = np.empty((nb, cols), dtype=np.float32)
        col_g = np.empty((nb, cols), dtype=np.float32)
        col_b = np.empty((nb, cols), dtype=np.float32)

        dx_b = np.ascontiguousarray(bcl * sx)
        dy_b = np.ascontiguousarray(bcl * sy)
        dz_b = np.ascontiguousarray(np.broadcast_to(bsl, (nb, cols)))
        cl_b = np.ascontiguousarray(np.broadcast_to(bcl, (nb, cols)))
        m_b = np.ascontiguousarray(np.broadcast_to(bm, (nb, cols)))
        sx_b = np.ascontiguousarray(np.broadcast_to(sx, (nb, cols)))
        sy_b = np.ascontiguousarray(np.broadcast_to(sy, (nb, cols)))

        # --- sky ------------------------------------------------------------
        sky_px = ~hit & ~sea
        if sky_px.any():
            k = np.flatnonzero(sky_px.ravel())
            dxk = np.take(dx_b, k)
            dyk = np.take(dy_b, k)
            dzk = np.take(dz_b, k)
            sr, sg, sb = _sky_full(dxk, dyk, dzk, sun, eye, cloud_z, ang)
            col_r.ravel()[k] = sr
            col_g.ravel()[k] = sg
            col_b.ravel()[k] = sb

        # --- water: sea plane and inland water ------------------------------
        water_px = sea | wet_hit
        if water_px.any():
            k = np.flatnonzero(water_px.ravel())
            dxk = np.take(dx_b, k)
            dyk = np.take(dy_b, k)
            dzk = np.take(dz_b, k)
            clk = np.take(cl_b, k)
            is_sea = np.take(sea.ravel(), k)
            rk = np.where(is_sea, np.take(np.ascontiguousarray(r_sea), k), np.take(r_hit.ravel(), k))
            tk = rk / clk

            # A flat sheet reflects the sky; fresnel decides how much of it.
            sr, sg, sb = _sky_full(dxk, dyk, -dzk, sun, eye, cloud_z, ang)
            # Glancing angles mirror the sky; looking down, you see the depths.
            fres = np.clip(np.float32(1.0) + np.minimum(dzk, np.float32(0.0)),
                           0.0, 1.0) ** np.float32(4.0)
            deep_r = np.where(is_sea, np.float32(SEA_DEEP[0]), np.float32(LAKE_DEEP[0]))
            deep_g = np.where(is_sea, np.float32(SEA_DEEP[1]), np.float32(LAKE_DEEP[1]))
            deep_b = np.where(is_sea, np.float32(SEA_DEEP[2]), np.float32(LAKE_DEEP[2]))
            one = np.float32(1.0) - fres
            wr = deep_r * one + sr * fres
            wg = deep_g * one + sg * fres
            wb = deep_b * one + sb * fres

            # Water is never a mirror: the chop spreads the sun into a path
            # across it, with the true specular spike inside that.
            sp = np.maximum(dxk * sun[0] + dyk * sun[1] - dzk * sun[2],
                            np.float32(0.0))
            glint = (sp ** np.float32(900.0) * np.float32(2.0)
                     + sp ** np.float32(5.0) * np.float32(0.20)
                     + sp ** np.float32(48.0) * np.float32(0.35))
            wr = wr + glint
            wg = wg + glint * np.float32(0.95)
            wb = wb + glint * np.float32(0.8)

            fog = _fog(tk, eye_z, np.float32(0.0))
            hr, hg, hb = _sky(dxk, dyk, np.full_like(dxk, 0.02), sun)
            one = np.float32(1.0) - fog
            col_r.ravel()[k] = wr * one + hr * fog
            col_g.ravel()[k] = wg * one + hg * fog
            col_b.ravel()[k] = wb * one + hb * fog

        # --- ground ----------------------------------------------------------
        land_px = hit & ~sea & ~wet_hit
        if land_px.any():
            k = np.flatnonzero(land_px.ravel())
            rk = np.take(r_hit.ravel(), k)
            clk = np.take(cl_b, k)
            mk = np.take(m_b, k)
            dxk = np.take(dx_b, k)
            dyk = np.take(dy_b, k)
            sxk = np.take(sx_b, k)
            syk = np.take(sy_b, k)

            lx = sxk * rk
            ly = syk * rk
            px = ex + lx
            py = ey + ly
            pz = ez + mk * rk
            tk = rk / clk
            foot = (np.float32(ang) * tk).astype(np.float32)

            # Normal by central difference, at the scale the pixel can see.
            # The difference has to be taken at the scale the pixel resolves,
            # or the relief it can see is averaged away before it is shaded.
            eps = np.clip(np.float32(2.2) * foot, np.float32(0.03),
                          np.float32(0.9) + np.float32(0.0035) * tk).astype(np.float32)
            hxp = field.height(px + eps, py, foot, (lx + eps, ly, eye_x, eye_y))
            hxm = field.height(px - eps, py, foot, (lx - eps, ly, eye_x, eye_y))
            hyp = field.height(px, py + eps, foot, (lx, ly + eps, eye_x, eye_y))
            hym = field.height(px, py - eps, foot, (lx, ly - eps, eye_x, eye_y))
            nx = hxm - hxp
            ny = hym - hyp
            nz = np.float32(2.0) * eps
            inv = np.float32(1.0) / np.sqrt(nx * nx + ny * ny + nz * nz)
            nx *= inv
            ny *= inv
            nz *= inv

            ccx, ccy = field.cell_xy(px, py)

            def lod(freq):
                """Weight for an octave of that wavelength at this footprint.

                Colour detail obeys the same level-of-detail law as the
                height: anything finer than the pixel it lands in is not
                detail, it is speckle. Skipping this is what makes a far
                hillside fizz.
                """
                return np.clip(np.float32(1.0 / (2.2 * freq)) / foot, 0.0, 1.0)

            def oct_(freq, seed, amp, shape=None):
                w = lod(freq)
                if float(w.max()) <= 0.003:
                    return None
                n = (local_noise(lx, ly, eye_x, eye_y, freq, seed)
                     - np.float32(0.5)) * np.float32(amp)
                return n * w if shape is None else n * w * shape

            # Biome colour as a continuous, wandering field rather than a
            # lookup of the nearest two-kilometre cell.
            wx = np.zeros_like(px)
            wy = np.zeros_like(px)
            for freq, sa, sb, amp in ((0.00067, 820, 822, 0.85),
                                      (0.0031, 821, 823, 0.30)):
                a = oct_(freq, sa, amp)
                if a is not None:
                    wx = wx + a
                    wy = wy + oct_(freq, sb, amp)
            base = smooth_sample(cgrid, ccx + wx, ccy + wy, field.gw, field.gh)
            base_r = np.ascontiguousarray(base[0])
            base_g = np.ascontiguousarray(base[1])
            base_b = np.ascontiguousarray(base[2])

            # A flat palette colour reads as plastic. Ground varies at every
            # scale from the valley down to the boot sole, so the tint does
            # too, each octave fading out as the pixel outgrows it.
            tint = np.zeros_like(px)
            for freq, seed, amp in ((0.0040, 702, 0.40), (0.019, 701, 0.32),
                                    (0.11, 703, 0.42), (0.55, 704, 0.34),
                                    (2.1, 705, 0.40), (8.0, 706, 0.40),
                                    (26.0, 707, 0.42), (95.0, 708, 0.34)):
                a = oct_(freq, seed, amp)
                if a is not None:
                    tint = tint + a
            base_r = base_r * (np.float32(1.0) + tint * np.float32(0.88))
            base_g = base_g * (np.float32(1.0) + tint)
            base_b = base_b * (np.float32(1.0) + tint * np.float32(0.74))

            # Value alone is not enough: real ground shifts hue too, dry and
            # ochre on one slope, dark and blue-green in the next hollow.
            hue = np.zeros_like(px)
            for freq, seed, amp in ((0.0013, 710, 0.52), (0.0075, 711, 0.34)):
                a = oct_(freq, seed, amp)
                if a is not None:
                    hue = hue + a
            base_r = base_r * (np.float32(1.0) + hue * np.float32(0.55))
            base_g = base_g * (np.float32(1.0) + hue * np.float32(0.14))
            base_b = base_b * (np.float32(1.0) - hue * np.float32(0.24))

            # Bare earth and shadow between the tufts. Neutral: a dark patch
            # that also shifts hue reads as a bruise, not as ground.
            wspot = lod(2.6)
            if float(wspot.max()) > 0.01:
                spot = local_noise(lx, ly, eye_x, eye_y, 2.6, 709)
                dk = np.clip((spot - np.float32(0.62)) * np.float32(3.1),
                             0.0, 1.0) * wspot * np.float32(0.26)
                base_r = base_r * (np.float32(1.0) - dk * np.float32(0.92))
                base_g = base_g * (np.float32(1.0) - dk)
                base_b = base_b * (np.float32(1.0) - dk * np.float32(1.06))

            # Woodland: crowns catch the light, the gaps between them hold
            # shadow. The same noise the canopy shell is built from, so the
            # colour sits on the bumps instead of floating over them.
            can = field._sample(ccx, ccy)[2]
            treed = np.clip(can * np.float32(0.14), 0.0, 1.0)
            if float(treed.max()) > 0.01:
                vg = np.zeros_like(px)
                a = oct_(0.085, 312, 0.85)
                if a is not None:
                    vg = vg + a
                a = oct_(0.0062, 311, 0.55)
                if a is not None:
                    vg = vg + a
                vg = vg * treed
                base_r = base_r * (np.float32(1.0) + vg * np.float32(0.55))
                base_g = base_g * (np.float32(1.0) + vg * np.float32(0.80))
                base_b = base_b * (np.float32(1.0) + vg * np.float32(0.35))

            # Sand along the waterline.
            sand = np.clip(np.float32(1.0) - pz / np.float32(SAND_TOP_M), 0.0, 1.0)
            sand *= sand
            one = np.float32(1.0) - sand
            base_r = base_r * one + np.float32(SAND[0]) * sand
            base_g = base_g * one + np.float32(SAND[1]) * sand
            base_b = base_b * one + np.float32(SAND[2]) * sand

            # Steep ground shows rock; high ground holds snow.
            steep = np.float32(1.0) - nz
            rock = np.clip((steep - np.float32(0.42)) / np.float32(0.38), 0.0, 1.0)
            one = np.float32(1.0) - rock
            base_r = base_r * one + np.float32(ROCK[0]) * rock
            base_g = base_g * one + np.float32(ROCK[1]) * rock
            base_b = base_b * one + np.float32(ROCK[2]) * rock

            snow = np.clip((pz - np.float32(SNOW_BASE_M)) / np.float32(SNOW_BAND_M),
                           0.0, 1.0)
            snow = np.where(nz > np.float32(0.55), snow, np.float32(0.0))
            one = np.float32(1.0) - snow
            base_r = base_r * one + np.float32(SNOW[0]) * snow
            base_g = base_g * one + np.float32(SNOW[1]) * snow
            base_b = base_b * one + np.float32(SNOW[2]) * snow

            diff = np.maximum(nx * sun[0] + ny * sun[1] + nz * sun[2],
                              np.float32(0.0))
            # Where the cloud above would be, standing between here and the sun.
            lift = (np.float32(cloud_z) - pz) * np.float32(1.0 / sun[2])
            shade_cover = _cloud_cover(px + np.float32(sun[0]) * lift,
                                       py + np.float32(sun[1]) * lift,
                                       np.maximum(foot, np.float32(45.0)))
            diff = diff * (np.float32(1.0) - np.float32(CLOUD_SHADOW) * shade_cover)
            amb = np.float32(0.215) + np.float32(0.15) * nz
            lr = amb * np.float32(SHADE[0]) + diff * np.float32(SUNLIT[0])
            lg = amb * np.float32(SHADE[1]) + diff * np.float32(SUNLIT[1])
            lb = amb * np.float32(SHADE[2]) + diff * np.float32(SUNLIT[2])

            fog = _fog(tk, eye_z, pz)
            hr, hg, hb = _sky(dxk, dyk, np.full_like(dxk, 0.02), sun)
            one = np.float32(1.0) - fog
            col_r.ravel()[k] = base_r * lr * one + hr * fog
            col_g.ravel()[k] = base_g * lg * one + hg * fog
            col_b.ravel()[k] = base_b * lb * one + hb * fog

        # --- linear light -> display sRGB, averaging before the curve -------
        stack = np.stack([col_r, col_g, col_b], axis=-1)
        if ss > 1:
            stack = stack.reshape(nb // ss, ss, width, ss, 3).mean(axis=(1, 3))
        np.clip(stack, 0.0, None, out=stack)
        stack **= np.float32(1.0 / 2.2)
        np.clip(stack, 0.0, 1.0, out=stack)
        out[r0 // ss:r1 // ss] = (stack * np.float32(255.0) + np.float32(0.5)
                                 ).astype(np.uint8)
        tell(0.60 + 0.39 * costs[band])

    tell(1.0)
    return out
