"""Turn a World into pixels.

Two paths share the same colour logic:

* ``render_layer`` draws the whole world at one pixel per cell. Cheap, used
  while the camera is moving and whenever the map is zoomed out.
* ``render_region`` redraws just the visible rectangle at screen resolution,
  resampling the underlying fields between cells. That is what makes zooming
  in show smooth coastlines and relief instead of enlarged squares.
"""

import numpy as np

from . import palette
from ..generation import biomes as B
from ..generation import noise as nz

LAYERS = ("biomes", "elevation", "temperature", "rainfall", "relief")
LAYER_LABELS = {
    "biomes": "Biomes",
    "elevation": "Elevation",
    "temperature": "Temperature",
    "rainfall": "Rainfall",
    "relief": "Relief",
}

BASE_EXAGGERATION = 14.0
SUN_ALTITUDE = 45.0
FLAT_SHADE = float(np.sin(np.radians(SUN_ALTITUDE)))   # hillshade of level ground

# Sub-cell detail. The simulation runs on cells, so magnifying past one pixel
# per cell has nothing real to show. These octaves invent the finer terrain the
# grid was too coarse to hold, keyed to world position so it never crawls.
DETAIL_AMPLITUDE = 0.055     # in elevation units, at full ruggedness
DETAIL_FLOOR = 0.25          # how much detail flat ground still gets
DETAIL_MAX_OCTAVES = 6.0
DETAIL_DIVISOR = 2           # detail grid is this much coarser than the output
BAND_WOBBLE = 0.55           # how hard detail breaks up beach and marsh edges


# --------------------------------------------------------------- sampling
def smooth_sample(field, ys, xs):
    """Sample ``field`` at fractional cell coordinates.

    Uses smoothstep weights rather than plain bilinear ones. Bilinear is
    continuous but its *slope* jumps at every cell boundary, which shows up in
    hillshading as a quilt of facets; smoothstep removes that.

    ``ys`` has shape (H, 1) and ``xs`` shape (1, W); the result is (H, W).
    """
    h, w = field.shape
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    ty = (ys - y0).astype(np.float32)
    tx = (xs - x0).astype(np.float32)
    ty = ty * ty * (3.0 - 2.0 * ty)
    tx = tx * tx * (3.0 - 2.0 * tx)

    y0c = np.clip(y0, 0, h - 1)
    x0c = np.clip(x0, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)

    v00 = field[y0c, x0c]
    v01 = field[y0c, x1]
    v10 = field[y1, x0c]
    v11 = field[y1, x1]
    top = v00 + (v01 - v00) * tx
    bot = v10 + (v11 - v10) * tx
    return (top + (bot - top) * ty).astype(np.float32)


# --------------------------------------------------------------- shading
def hillshade(elev, azimuth=315.0, altitude=SUN_ALTITUDE,
              exaggeration=BASE_EXAGGERATION):
    """Classic shaded relief. Returns 0..1, 1 = fully lit."""
    gy, gx = np.gradient(elev.astype(np.float32))
    gx = gx * exaggeration
    gy = gy * exaggeration

    az = np.radians(azimuth)
    alt = np.radians(altitude)
    slope = np.arctan(np.sqrt(gx * gx + gy * gy))
    aspect = np.arctan2(-gy, gx)
    shade = (
        np.sin(alt) * np.cos(slope)
        + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    )
    return np.clip(shade, 0.0, 1.0).astype(np.float32)


def _apply_shade(rgb, shade, land, strength=0.55):
    """Multiply land pixels by the hillshade, leave water flat."""
    factor = (1.0 - strength * 0.5) + strength * (shade - 0.5)
    np.clip(factor, 0.35, 1.45, out=factor)
    factor[~land] = 1.0
    out = rgb.astype(np.float32)
    out *= factor[..., None]
    np.clip(out, 0.0, 255.0, out=out)
    return out.astype(np.uint8)


# ----------------------------------------------------------------- masks
def _erode(mask, steps=1):
    """Shrink a mask. Pads by replication so the array edge is not an edge of
    the mask - otherwise a region cropped out of the middle of the world comes
    back with a coastline drawn around its frame."""
    out = mask
    for _ in range(steps):
        p = np.pad(out, 1, mode="edge")
        out = out & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return out


def _outline(mask, width=1):
    """Inner edge of a mask, ``width`` pixels thick."""
    return mask & ~_erode(mask, max(1, width))


# ----------------------------------------------------------------- colour
def _colourise(layer, elev, temp, rain, biome, land):
    """Layer colours before shading and overlays."""
    if layer == "biomes":
        return palette.biome_lut()[biome]
    if layer == "elevation":
        idx = np.clip(elev * 255.0, 0, 255).astype(np.uint8)
        return palette.ELEVATION_RAMP[idx]
    if layer == "temperature":
        idx = np.clip(temp * 255.0, 0, 255).astype(np.uint8)
        rgb = palette.TEMPERATURE_RAMP[idx]
        return np.where(land[..., None], rgb, (rgb * 0.45).astype(np.uint8))
    if layer == "rainfall":
        idx = np.clip(rain * 255.0, 0, 255).astype(np.uint8)
        rgb = palette.RAINFALL_RAMP[idx]
        return np.where(land[..., None], rgb, (rgb * 0.40).astype(np.uint8))
    if layer == "relief":
        base = np.where(land, 0.78, 0.30)[..., None] * np.array(
            [235, 232, 226], np.float32)
        return np.clip(base, 0, 255).astype(np.uint8)
    raise ValueError(f"unknown layer: {layer}")


def _compose(layer, elev, temp, rain, biome, land, lake, shade, shaded,
             coast_width):
    rgb = _colourise(layer, elev, temp, rain, biome, land)
    if shaded:
        rgb = _apply_shade(rgb, shade, land)
    else:
        rgb = np.ascontiguousarray(rgb)

    # Boolean assignment writes in place; np.where would copy the whole image
    # again for each overlay, which is the bulk of the cost at screen size.
    rgb[_outline(land, coast_width)] = palette.COAST_LINE
    rgb[lake] = palette.BIOME_COLOURS[B.LAKE]
    return rgb


# ---------------------------------------------------------------- drawing
def render_layer(world, layer="biomes", shaded=True):
    """Whole world, one pixel per cell. Returns (H, W, 3) uint8.

    Rivers are not drawn here; they are traced lines painted over the top by
    the view, so they look the same at every zoom level.
    """
    water = world.water
    return _compose(layer, world.elevation, world.temperature, world.rainfall,
                    world.biomes, water["land"], water["lake"],
                    world.shade, shaded, coast_width=1)


def detail_octaves(scale):
    """How many octaves of invented detail the current magnification supports.

    One more octave per doubling of zoom, and fractional, so the finest band
    fades in instead of appearing all at once. Capped so that the finest
    wavelength stays a couple of pixels wide - beyond that it would alias into
    speckle rather than read as terrain.
    """
    if scale <= 1.0:
        return 0.0
    return float(np.clip(np.log2(scale) - 1.5, 0.0, DETAIL_MAX_OCTAVES))


def _detail_field(world, x0, y0, span_x, span_y, out_w, out_h, octaves):
    """Sub-cell elevation detail, evaluated coarse and smoothed up.

    Evaluated on a grid coarser than the output because the hash is the most
    expensive thing in the renderer, and the finest band survives the upsample
    well enough that paying for it per output pixel is not worth the
    resolution it would cost elsewhere.
    """
    dh = max(2, out_h // DETAIL_DIVISOR)
    dw = max(2, out_w // DETAIL_DIVISOR)
    dys = (y0 + (np.arange(dh, dtype=np.float32) + 0.5) * (span_y / dh))[:, None]
    dxs = (x0 + (np.arange(dw, dtype=np.float32) + 0.5) * (span_x / dw))[None, :]

    coarse = nz.detail_at(dxs, dys, int(world.params.seed), octaves)
    if coarse is None:
        return None

    uys = ((np.arange(out_h, dtype=np.float32) + 0.5) * (dh / out_h) - 0.5)[:, None]
    uxs = ((np.arange(out_w, dtype=np.float32) + 0.5) * (dw / out_w) - 0.5)[None, :]
    return smooth_sample(coarse, uys, uxs)


def render_region(world, x0, y0, x1, y1, out_w, out_h, layer="biomes",
                  shaded=True, detail=True):
    """Resample the rectangle (x0, y0)-(x1, y1) in cell space to out_w x out_h.

    Water bodies are recovered from the resampled fields rather than scaled up
    from the cell masks, so coastlines, lake shores and rivers all land on
    smooth contours at any magnification.
    """
    water = world.water
    sea = float(world.params.sea_level)
    span_x = max(x1 - x0, 1e-6)
    span_y = max(y1 - y0, 1e-6)

    ys = (y0 + (np.arange(out_h, dtype=np.float32) + 0.5) * (span_y / out_h))[:, None]
    xs = (x0 + (np.arange(out_w, dtype=np.float32) + 0.5) * (span_x / out_w))[None, :]

    base_elev = smooth_sample(world.elevation, ys, xs)
    elev = base_elev
    scale = out_w / span_x

    octaves = detail_octaves(scale) if detail else 0.0
    added = None
    field = None
    if octaves > 0.0:
        field = _detail_field(world, x0, y0, span_x, span_y, out_w, out_h, octaves)
        if field is not None:
            rough = smooth_sample(world.ruggedness, ys, xs)
            added = (DETAIL_AMPLITUDE * (DETAIL_FLOOR
                                         + (1.0 - DETAIL_FLOOR) * rough)) * field
            elev = elev + added

    temp = smooth_sample(world.temperature, ys, xs)
    rain = smooth_sample(world.rainfall, ys, xs)
    filled = smooth_sample(water["filled"], ys, xs)
    ocean_w = smooth_sample(water["ocean"].astype(np.float32), ys, xs)
    river_w = smooth_sample(water["river"].astype(np.float32), ys, xs)
    near_fresh_w = smooth_sample(water["near_fresh"].astype(np.float32), ys, xs)
    near_ocean_w = smooth_sample(water["near_ocean"].astype(np.float32), ys, xs)

    # Where water is allowed to be is decided from the *simulated* surface,
    # and only then does the detailed ground decide whether it is wet. Testing
    # invented detail against the fill surface directly would read every dip in
    # a dry field as a lake.
    below = elev < sea
    lake_region = (filled - base_elev) > water["lake_threshold"]
    inland_basin = (base_elev < sea) & (ocean_w <= 0.5)

    # The ocean mask is allowed to spread about a cell inland, so the detailed
    # shoreline can wander either side of the simulated one.
    ocean = below & (ocean_w > 0.15) & ~inland_basin
    # Inside a lake, ground pushed above the water line becomes an islet.
    lake = (lake_region & (elev < filled)) | (inland_basin & below)
    # Everything that is not explicitly sea or lake is land, which is what
    # keeps stray low pixels from flooding into specks of water.
    land = ~ocean & ~lake
    # Only used to place wetlands; the visible rivers are drawn as traced lines.
    river = land & ~lake & (river_w > 0.5)

    # How far inland a beach or marsh reaches is measured on the cell grid, so
    # its edge is a smooth contour. Left alone, a magnified shore ends up with
    # a fractal waterline and a ruler-straight band behind it. Wobbling the
    # threshold with the same detail field breaks that edge up to match.
    if field is not None:
        # Driven by the raw detail field, not by the elevation it contributes:
        # that is scaled down by ruggedness, which is near zero on exactly the
        # flat shelves where a straight band edge shows up worst.
        wobble = field * BAND_WOBBLE
        near_fresh = near_fresh_w > (0.5 + wobble)
        near_ocean = near_ocean_w > (0.5 + wobble)
    else:
        near_fresh = near_fresh_w > 0.5
        near_ocean = near_ocean_w > 0.5

    biome = B.classify_fields(elev, temp, rain, land, lake, ocean, river, sea,
                              near_fresh=near_fresh, near_ocean=near_ocean)

    # Interpolate the shading that was computed on the cell grid rather than
    # differentiating the interpolated surface: taking the slope of an
    # interpolant leaves a faint lattice wherever cell boundaries meet.
    shade = smooth_sample(world.shade, ys, xs)
    if added is not None:
        # The invented relief gets its own shading pass. It is genuinely smooth
        # at pixel scale, so differentiating it is safe, and without this the
        # new landforms would be visible only as colour, not as shape.
        bump = hillshade(added, exaggeration=BASE_EXAGGERATION * 6.0)
        # Flat ground hillshades to sin(sun altitude), not to 0.5. Centring on
        # 0.5 would add a constant lift and wash the whole map out.
        shade = np.clip(shade + (bump - FLAT_SHADE) * 0.9, 0.0, 1.0)

    coast_width = int(np.clip(scale / 5.0, 1, 4))
    return _compose(layer, elev, temp, rain, biome, land, lake, shade, shaded,
                    coast_width)
