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


def measure(country, world):
    """Measure a country against the world.

    Stores the result on the country as well as returning it, along with where
    its name should sit, so a caller cannot end up holding a country whose
    statistics were calculated but never attached to it.
    """
    shape = world.elevation.shape
    inside = polygon_mask(country.points, shape)
    water = world.water
    land = water["land"]

    own_land = inside & land
    cells = int(own_land.sum())
    country.label_at = label_anchor(inside if cells == 0 else own_land)

    stats = {
        "cells": cells,
        "total_cells": int(inside.sum()),
        "water_cells": int((inside & ~land).sum()),
        "valid": cells >= MIN_CELLS,
    }
    if not stats["valid"]:
        stats["facts"] = ["Too small to say much about."]
        stats["biomes"] = []
        country.stats = stats
        return stats

    continent = int(land.sum())
    stats["share"] = cells / max(continent, 1)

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
    """Two or three things worth saying, picked for being distinctive."""
    candidates = []
    land = world.water["land"]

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
        candidates.append((8, "Nearly all of it is coastline."))

    if stats["has_summit"]:
        candidates.append((10, "Holds the highest ground on the continent."))
    elif stats["peak"] > 0.78:
        candidates.append((6, "Serious mountains in here."))

    if stats["river_mouths"] >= 4:
        candidates.append((8, f"{stats['river_mouths']} rivers reach the sea here."))
    elif stats["river_cells"] >= max(12, stats["cells"] * 0.03):
        candidates.append((7, "River country — well watered throughout."))
    elif stats["river_cells"] == 0:
        candidates.append((7, "Not one river crosses it."))

    if stats["lakes"] >= 6:
        candidates.append((7, f"Lake-studded — {stats['lakes']} of them."))
    elif stats["lakes"] == 1:
        candidates.append((4, "One lake sits inside its borders."))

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

    if stats["share"] > 0.33:
        candidates.append((8, "Takes up a third of the whole landmass."))
    elif stats["share"] < 0.02:
        candidates.append((5, "A small country."))

    candidates.sort(key=lambda c: -c[0])
    picked = [text for _, text in candidates[:3]]
    return picked or ["Nothing much stands out about it."]


def describe_size(stats):
    """One line on how big it is, relative to the continent."""
    if not stats.get("valid"):
        return "—"
    share = stats["share"] * 100.0
    if share >= 10:
        size = f"{share:.0f}%"
    elif share >= 1:
        size = f"{share:.1f}%"
    else:
        size = f"{share:.2f}%"
    return f"{size} of the continent  ·  {stats['cells']:,} cells"


# ------------------------------------------------------------- city sites
def _within(mask, x, y, radius):
    """Is anything in the mask within ``radius`` cells of (x, y)?"""
    h, w = mask.shape
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    return bool(mask[y0:y1, x0:x1].any())


def measure_site(capital, world):
    """What the ground is like where a city has been put.

    Same idea as a country's facts: read the site off the simulation rather
    than ask for it. A city on a river mouth should know that about itself.
    """
    h, w = world.elevation.shape
    x = int(np.clip(int(capital.pos[0]), 0, w - 1))
    y = int(np.clip(int(capital.pos[1]), 0, h - 1))
    water = world.water
    sea = float(world.params.sea_level)

    elev = float(world.elevation[y, x])
    alt = max(0.0, (elev - sea) / max(1.0 - sea, 1e-3))
    site = {
        "biome": B.NAMES.get(int(world.biomes[y, x]), "?"),
        "alt": alt,
        "temp": float(world.temperature[y, x]),
        "rain": float(world.rainfall[y, x]),
        "on_land": bool(water["land"][y, x]),
        "on_river": _within(water["river"], x, y, 1),
        "on_coast": _within(water["ocean"], x, y, 2),
        "by_lake": _within(water["lake"], x, y, 2),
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
        facts.append("High in the mountains. Hard to reach, hard to attack.")
    elif site["alt"] < 0.08 and site["on_land"]:
        facts.append("Low-lying, barely above the waterline.")
    if not site["on_river"] and not site["on_coast"] and not site["by_lake"]:
        facts.append("No water nearby — someone will have to dig wells.")
    if site["temp"] < 0.22:
        facts.append("Bitterly cold most of the year.")
    elif site["temp"] > 0.78 and site["rain"] < 0.3:
        facts.append("Hot and dry. Shade will be worth money.")

    site["facts"] = facts or ["An unremarkable but perfectly sensible spot."]
    capital.site = site
    return site


def describe_site(site):
    """One line under the capital's name."""
    if not site:
        return "—"
    return f"{site['biome']}  ·  altitude {site['alt'] * 100:.0f}%"
