"""Countries: a closed border becomes a region of the map you can name.

The border tool draws a polygon. Everything here answers the question that
follows: which cells did that polygon enclose, and what is actually in them?
The world has already worked out elevation, biomes, rivers and lakes, so the
facts a country reports are read straight off the simulation rather than
invented.

Nothing in this module imports pygame. The panel that displays a country is in
the ui package; this half is just geometry and counting.
"""

from dataclasses import dataclass, field

import numpy as np

from . import units as U
from .generation import biomes as B

# A country needs at least this many cells before its statistics mean anything.
MIN_CELLS = 4


@dataclass
class Capital:
    """A country's capital city: a point on the map with a name on it."""

    pos: tuple                        # cell coordinates
    name: str = ""
    notes: str = ""
    site: dict = field(default_factory=dict)   # re-measured, never saved

    def to_dict(self):
        return {"pos": [float(self.pos[0]), float(self.pos[1])],
                "name": self.name, "notes": self.notes}

    @classmethod
    def from_dict(cls, data):
        return cls(pos=tuple(data.get("pos", (0, 0))),
                   name=data.get("name", ""), notes=data.get("notes", ""))


@dataclass
class Country:
    """A named region drawn on the map."""

    points: list                      # polygon vertices in cell coordinates
    colour: tuple = (214, 78, 72)
    name: str = ""
    notes: str = ""
    stats: dict = field(default_factory=dict)
    label_at: tuple = None            # cell coords where the name is drawn
    capital: object = None            # a Capital, or None

    def to_dict(self):
        data = {
            "points": [[float(x), float(y)] for x, y in self.points],
            "color": list(self.colour),
            "name": self.name,
            "notes": self.notes,
        }
        if self.capital is not None:
            data["capital"] = self.capital.to_dict()
        return data

    @classmethod
    def from_dict(cls, data):
        cap = data.get("capital")
        return cls(
            points=[tuple(p) for p in data.get("points", [])],
            colour=tuple(data.get("color", (214, 78, 72))),
            name=data.get("name", ""),
            notes=data.get("notes", ""),
            capital=Capital.from_dict(cap) if cap else None,
        )


# ----------------------------------------------------------------- geometry
def polygon_mask(points, shape):
    """Which cells fall inside the polygon. Returns a bool array of ``shape``.

    Even-odd ray casting, vectorised over the polygon's bounding box: for each
    cell centre, count how many edges a ray cast to the left crosses. Odd means
    inside. Working only inside the bounding box keeps this cheap enough to
    rerun whenever a border is edited.
    """
    h, w = shape
    inside = np.zeros(shape, dtype=bool)
    if len(points) < 3:
        return inside

    pts = np.asarray(points, dtype=np.float64)
    x0 = max(0, int(np.floor(pts[:, 0].min())))
    x1 = min(w, int(np.ceil(pts[:, 0].max())) + 1)
    y0 = max(0, int(np.floor(pts[:, 1].min())))
    y1 = min(h, int(np.ceil(pts[:, 1].max())) + 1)
    if x1 <= x0 or y1 <= y0:
        return inside

    cx = (np.arange(x0, x1, dtype=np.float64) + 0.5)[None, :]
    cy = (np.arange(y0, y1, dtype=np.float64) + 0.5)[:, None]

    crossings = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    n = len(pts)
    for i in range(n):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % n]
        if ay == by:
            continue
        # Does a horizontal line through this row cross this edge?
        straddles = (ay > cy) != (by > cy)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (bx - ax) * (cy - ay) / (by - ay) + ax
        crossings ^= straddles & (cx < xint)

    inside[y0:y1, x0:x1] = crossings
    return inside


def _distance_iter(mask, max_steps=96):
    """Distance from each cell to the outside, by repeated minimum-of-neighbours.

    Padding with zero makes the edge of the array count as outside, so a
    country running off the map is measured from that edge too.
    """
    dist = np.where(mask, np.float32(1e6), np.float32(0.0))
    for _ in range(max_steps):
        p = np.pad(dist, 1, mode="constant", constant_values=0.0)
        nxt = np.minimum.reduce([
            dist, p[:-2, 1:-1] + 1.0, p[2:, 1:-1] + 1.0,
            p[1:-1, :-2] + 1.0, p[1:-1, 2:] + 1.0,
        ])
        if np.array_equal(nxt, dist):
            break
        dist = nxt
    return dist


def label_anchor(mask, coarse=4):
    """The point inside the mask furthest from its edge.

    This is where a country's name goes. A centroid would be cheaper but lands
    outside the country whenever it is curved - a crescent round a bay would
    have its name floating in the sea. Measured on a coarsened copy, because
    the name only needs placing to within a few cells.
    """
    if not mask.any():
        return None
    h, w = mask.shape
    ch, cw = max(1, h // coarse), max(1, w // coarse)
    block = mask[:ch * coarse, :cw * coarse]
    small = block.reshape(ch, coarse, cw, coarse).mean(axis=(1, 3)) > 0.5

    if small.any():
        dist = _distance_iter(small)
        y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
        return ((x + 0.5) * coarse, (y + 0.5) * coarse)

    # Too thin to survive coarsening: use the cell nearest the centroid.
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    i = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
    return (float(xs[i]) + 0.5, float(ys[i]) + 0.5)


def count_bodies(mask):
    """How many separate blobs the mask contains."""
    if not mask.any():
        return 0
    h, w = mask.shape
    seen = np.zeros_like(mask)
    count = 0
    for sy, sx in zip(*(a.tolist() for a in np.nonzero(mask))):
        if seen[sy, sx]:
            continue
        count += 1
        stack = [(sy, sx)]
        seen[sy, sx] = True
        while stack:
            y, x = stack.pop()
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
    return count


# -------------------------------------------------------------------- facts
def _neighbour_any(mask):
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    return p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]


def _shared_edges(mask, other):
    """How many cell edges ``mask`` and ``other`` have in common.

    One edge is one cell width of boundary, so this is a real length once
    multiplied by the cell size - the measure a ruler laid along the grid
    would give. Being a grid, a slanted coast is measured as a staircase and
    so comes out longer than a smooth line drawn through it; no fudge factor
    is applied to hide that, because none of it would be measured either.
    """
    return int(
        (mask[:, :-1] & other[:, 1:]).sum()
        + (mask[:, 1:] & other[:, :-1]).sum()
        + (mask[:-1, :] & other[1:, :]).sum()
        + (mask[1:, :] & other[:-1, :]).sum()
    )


def _extent_cells(mask):
    """Bounding box of the mask as (width, height) in cells."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return (0, 0)
    return (int(xs.max() - xs.min()) + 1, int(ys.max() - ys.min()) + 1)


def measure(country, world):
    """Measure a country against the world.

    Stores the result on the country as well as returning it, along with where
    its name should sit, so a caller cannot end up holding a country whose
    statistics were calculated but never attached to it.

    Everything is counted in cells and then converted once, through
    ``genryk.units``, into the square kilometres, kilometres and metres the
    panels actually print. Both are kept: the cell counts are what the facts
    are reasoned about, the real units are what gets shown.
    """
    shape = world.elevation.shape
    inside = polygon_mask(country.points, shape)
    water = world.water
    land = water["land"]
    params = world.params

    own_land = inside & land
    cells = int(own_land.sum())
    total_cells = int(inside.sum())
    country.label_at = label_anchor(inside if cells == 0 else own_land)

    continent = int(land.sum())
    stats = {
        "cells": cells,
        "total_cells": total_cells,
        "water_cells": int((inside & ~land).sum()),
        "valid": cells >= MIN_CELLS,
        # Real units. Present even on a country too small to describe, so
        # nothing downstream has to guess whether they are there.
        "land_km2": U.cells_to_km2(cells, params),
        "total_km2": U.cells_to_km2(total_cells, params),
        "water_km2": U.cells_to_km2(total_cells - cells, params),
        "share": cells / max(continent, 1),
    }
    if not stats["valid"]:
        stats["facts"] = ["Too small to say much about."]
        stats["biomes"] = []
        stats["high_m"] = None
        stats["low_m"] = None
        stats["mean_alt_m"] = None
        stats["coast_km"] = None
        stats["river_km"] = None
        stats["extent_km"] = None
        country.stats = stats
        return stats

    # --- what it is made of ------------------------------------------
    ids, counts = np.unique(world.biomes[own_land], return_counts=True)
    order = np.argsort(counts)[::-1]
    stats["biomes"] = [
        (B.NAMES.get(int(ids[i]), "?"), int(ids[i]), counts[i] / cells)
        for i in order
    ]

    # --- the shape of it ---------------------------------------------
    coast = own_land & _neighbour_any(water["ocean"])
    stats["coast_cells"] = int(coast.sum())
    stats["river_cells"] = int((own_land & water["river"]).sum())
    # Coastline as a length, not a count of cells: the number of cell edges
    # where this country's land meets the ocean, times the cell width.
    stats["coast_km"] = U.cells_to_km(
        _shared_edges(own_land, water["ocean"]), params)
    # Rivers run one cell wide, so a count of river cells is a length too.
    stats["river_km"] = U.cells_to_km(stats["river_cells"], params)
    ew, ns = _extent_cells(own_land)
    stats["extent_km"] = (U.cells_to_km(ew, params), U.cells_to_km(ns, params))
    # Counts a child can picture, rather than areas: how many separate lakes,
    # and how many rivers actually make it to the sea inside this border.
    stats["lakes"] = count_bodies(inside & water["lake"])
    stats["river_mouths"] = count_bodies(
        own_land & water["river"] & _neighbour_any(water["ocean"]))

    sea = float(world.params.sea_level)
    elev = world.elevation[own_land]
    alt = np.clip((elev - sea) / max(1.0 - sea, 1e-3), 0.0, 1.0)
    stats["peak"] = float(alt.max())
    stats["mean_alt"] = float(alt.mean())
    # The same three heights in metres above sea level. Land is defined as
    # elevation at or above sea level, so none of these is really negative;
    # the floor only clears the rounding dust off a cell sitting exactly on it.
    stats["high_m"] = max(0.0, float(U.altitude_m(float(elev.max()), params)))
    stats["low_m"] = max(0.0, float(U.altitude_m(float(elev.min()), params)))
    stats["mean_alt_m"] = max(0.0, float(U.altitude_m(float(elev.mean()), params)))
    stats["temp"] = float(world.temperature[own_land].mean())
    stats["rain"] = float(world.rainfall[own_land].mean())

    # Does it hold the continent's highest ground?
    highest = np.unravel_index(int(np.argmax(np.where(land, world.elevation, -1))),
                               shape)
    stats["has_summit"] = bool(own_land[highest])

    stats["facts"] = _facts(stats, world, own_land)
    country.stats = stats
    return stats


def _facts(stats, world, own_land):
    """Two or three things worth saying, picked for being distinctive.

    Each candidate carries a weight, the heaviest three win, and every number
    quoted is one that was measured - kilometres and metres rather than the
    grid the measuring happened on.
    """
    candidates = []
    land = world.water["land"]
    coast_km = stats["coast_km"]
    ew_km, ns_km = stats["extent_km"]

    top_name, _, top_share = stats["biomes"][0]
    if top_share > 0.55:
        candidates.append((9, f"Almost entirely {top_name.lower()}."))
    elif top_share > 0.33:
        candidates.append((5, f"Mostly {top_name.lower()}."))
    elif len(stats["biomes"]) >= 5:
        candidates.append((6, f"Unusually varied — {len(stats['biomes'])} biomes."))

    if stats["coast_cells"] == 0:
        candidates.append((10, "Landlocked. No coast at all."))
    elif stats["coast_cells"] / max(stats["cells"], 1) > 0.42:
        candidates.append((8, f"Nearly all coastline — {U.format_distance(coast_km)} of it."))
    else:
        candidates.append((3, f"{U.format_distance(coast_km)} of coastline."))

    if stats["has_summit"]:
        candidates.append((10, "Holds the highest ground on the continent, "
                               f"{U.format_height(stats['high_m'])} up."))
    elif stats["peak"] > 0.78:
        candidates.append((6, "Serious mountains — "
                              f"{U.format_height(stats['high_m'])} at the highest."))

    if stats["river_mouths"] >= 4:
        candidates.append((8, f"{stats['river_mouths']} rivers reach the sea here."))
    elif stats["river_cells"] >= max(12, stats["cells"] * 0.03):
        candidates.append((7, "River country — "
                              f"{U.format_distance(stats['river_km'])} of it."))
    elif stats["river_cells"] == 0:
        candidates.append((7, "Not one river crosses it."))

    if stats["lakes"] >= 6:
        candidates.append((7, f"Lake-studded — {stats['lakes']} of them."))
    elif stats["lakes"] == 1:
        candidates.append((4, "One lake sits inside its borders."))

    # Long and thin is worth a line, and the bounding box says so honestly.
    long_km, short_km = max(ew_km, ns_km), min(ew_km, ns_km)
    if short_km > 0 and long_km / short_km > 2.2:
        way = "east to west" if ew_km >= ns_km else "north to south"
        candidates.append((5, f"Long and narrow — {U.format_distance(long_km)} "
                              f"{way}, {U.format_distance(short_km)} the other."))

    # Compared with the continent as a whole
    mean_rain = float(world.rainfall[land].mean())
    mean_temp = float(world.temperature[land].mean())
    if stats["rain"] < mean_rain * 0.7:
        candidates.append((6, "Drier than most of the continent."))
    elif stats["rain"] > mean_rain * 1.3:
        candidates.append((6, "Wetter than most of the continent."))
    if stats["temp"] < mean_temp - 0.18:
        candidates.append((6, "A cold corner of the world."))
    elif stats["temp"] > mean_temp + 0.18:
        candidates.append((6, "Hot, even by this continent's standards."))

    # The summary line above already gives the area and the share, so these
    # say something the numbers do not rather than repeating them.
    if stats["share"] > 0.5:
        candidates.append((8, "More land than all the rest of the continent together."))
    elif stats["share"] > 0.33:
        candidates.append((8, "A third of the continent, or more, lies inside this border."))
    elif stats["share"] < 0.02:
        candidates.append((5, "A small country — under a fiftieth of the continent."))

    candidates.sort(key=lambda c: -c[0])
    picked = [text for _, text in candidates[:3]]
    return picked or ["Nothing much stands out about it."]


# Plain-English shares. A reader takes in "about a fifth" faster than "19.4%",
# so a share close enough to a simple fraction is said that way instead.
_FRACTIONS = [
    (1 / 2, "about half"),
    (2 / 5, "about two fifths"),
    (1 / 3, "about a third"),
    (1 / 4, "about a quarter"),
    (1 / 5, "about a fifth"),
    (1 / 6, "about a sixth"),
    (1 / 8, "about an eighth"),
    (1 / 10, "about a tenth"),
    (1 / 12, "about a twelfth"),
    (1 / 16, "about a sixteenth"),
    (1 / 20, "about a twentieth"),
]


def _share_phrase(share):
    """How much of the continent this is, in words where words will do."""
    if share >= 0.95:
        return "very nearly the whole continent"
    if share >= 0.75:
        return "most of the continent"
    for value, phrase in _FRACTIONS:
        # Within 12% of a simple fraction is close enough to call it that.
        if abs(share - value) <= value * 0.12:
            return f"{phrase} of the continent"
    percent = share * 100.0
    if percent >= 10:
        return f"{percent:.0f}% of the continent"
    if percent >= 1:
        return f"{percent:.1f}% of the continent"
    if percent >= 0.01:
        return f"{percent:.2f}% of the continent"
    return "a rounding error of the continent"


def describe_size(stats):
    """One line on how big it is: the area, and what share of the continent."""
    if not stats:
        return "\u2014"
    if not stats.get("cells"):
        return "No dry land inside this border"
    area = U.format_area(stats.get("land_km2"))
    if not stats.get("valid"):
        return f"{area} — too small to measure properly"
    return f"{area} — {_share_phrase(stats['share'])}"


# ------------------------------------------------------------- city sites
def _within(mask, x, y, radius):
    """Is anything in the mask within ``radius`` cells of (x, y)?"""
    h, w = mask.shape
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    return bool(mask[y0:y1, x0:x1].any())


# How far out a city bothers to look for water. Beyond this the answer is
# "nowhere near", and a number would be no more use than that.
SEARCH_CELLS = 40


def _nearest(mask, x, y, limit=SEARCH_CELLS):
    """Distance in cells to the nearest set cell, or None if none is within
    ``limit``. Straight-line distance between cell centres."""
    h, w = mask.shape
    x0, x1 = max(0, x - limit), min(w, x + limit + 1)
    y0, y1 = max(0, y - limit), min(h, y + limit + 1)
    window = mask[y0:y1, x0:x1]
    if not window.any():
        return None
    ys, xs = np.nonzero(window)
    d2 = (xs + x0 - x) ** 2 + (ys + y0 - y) ** 2
    return float(np.sqrt(d2.min()))


def measure_site(capital, world):
    """What the ground is like where a city has been put.

    Same idea as a country's facts: read the site off the simulation rather
    than ask for it. A city on a river mouth should know that about itself.
    """
    h, w = world.elevation.shape
    x = int(np.clip(int(capital.pos[0]), 0, w - 1))
    y = int(np.clip(int(capital.pos[1]), 0, h - 1))
    water = world.water
    params = world.params
    sea = float(params.sea_level)

    elev = float(world.elevation[y, x])
    alt = max(0.0, (elev - sea) / max(1.0 - sea, 1e-3))

    def km(cells):
        return None if cells is None else U.cells_to_km(cells, params)

    site = {
        "biome": B.NAMES.get(int(world.biomes[y, x]), "?"),
        "alt": alt,
        # Height of the ground here, in metres above sea level. Negative if
        # the city was dropped in the sea, which measure_site allows.
        "alt_m": float(U.altitude_m(elev, params)),
        "temp": float(world.temperature[y, x]),
        "rain": float(world.rainfall[y, x]),
        "on_land": bool(water["land"][y, x]),
        "on_river": _within(water["river"], x, y, 1),
        "on_coast": _within(water["ocean"], x, y, 2),
        "by_lake": _within(water["lake"], x, y, 2),
        # How far to each kind of water, in km, or None if it is further off
        # than a city would care about.
        "coast_km": km(_nearest(water["ocean"], x, y)),
        "river_km": km(_nearest(water["river"], x, y)),
        "lake_km": km(_nearest(water["lake"], x, y)),
    }

    facts = []
    if not site["on_land"]:
        # Nothing else is worth saying about a city in the water, and most of
        # the tests below would cheerfully call it a port.
        site["facts"] = ["Out at sea. Bold choice, but choose again."]
        capital.site = site
        return site

    if site["on_river"] and site["on_coast"]:
        facts.append("A river mouth — the best address on any coast.")
    elif site["on_river"]:
        facts.append("Built on a river.")
    elif site["on_coast"]:
        facts.append("A port, right on the sea.")
    if site["by_lake"]:
        facts.append("Sits on a lake shore.")
    if site["alt"] > 0.72:
        facts.append(f"High in the mountains, {U.format_height(site['alt_m'])} "
                     "up. Hard to reach, hard to attack.")
    elif site["alt"] < 0.08 and site["on_land"]:
        if site["alt_m"] < 1.0:
            facts.append("Right down at the waterline.")
        else:
            facts.append("Low-lying — only "
                         f"{U.format_height(site['alt_m'])} above the sea.")
    if not site["on_river"] and not site["on_coast"] and not site["by_lake"]:
        reach = min((d for d in (site["coast_km"], site["river_km"],
                                 site["lake_km"]) if d is not None), default=None)
        if reach is None:
            facts.append("Nowhere near water — someone will have to dig wells.")
        else:
            facts.append(f"The nearest water is {U.format_distance(reach)} off "
                         "— someone will have to dig wells.")
    if site["temp"] < 0.22:
        facts.append("Bitterly cold most of the year.")
    elif site["temp"] > 0.78 and site["rain"] < 0.3:
        facts.append("Hot and dry. Shade will be worth money.")

    site["facts"] = facts or ["An unremarkable but perfectly sensible spot."]
    capital.site = site
    return site


def describe_site(site):
    """One line under the capital's name: what it stands on, and how high."""
    if not site:
        return "\u2014"
    if not site.get("on_land", True):
        return f"{site['biome']}  ·  under water"
    return f"{site['biome']}  ·  {U.format_height(site.get('alt_m'))}"
