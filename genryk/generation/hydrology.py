"""Water: oceans, depression filling, river networks and lakes.

The approach is the standard one from terrain analysis:
  1. find which water is ocean (connected to the map edge)
  2. fill inland depressions so every land cell has a downhill path
  3. pick each cell's steepest-descent neighbour (D8)
  4. accumulate rainfall downstream; big accumulations are rivers
  5. cells that had to be filled a long way are lakes
"""

import heapq

import numpy as np

# (dy, dx, distance)
NEIGHBOURS = (
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, 1.41421), (-1, 1, 1.41421), (1, -1, 1.41421), (1, 1, 1.41421),
)


def _dilate(mask, steps=1):
    """Grow a mask by ``steps`` cells in the four cardinal directions."""
    out = mask
    for _ in range(steps):
        p = np.pad(out, 1, mode="edge")
        out = out | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return out


def ocean_mask(elev, sea_level):
    """Water connected to the map border. Inland hollows are left out."""
    h, w = elev.shape
    below = elev < sea_level
    ocean = np.zeros_like(below)

    stack = []
    for x in range(w):
        for y in (0, h - 1):
            if below[y, x] and not ocean[y, x]:
                ocean[y, x] = True
                stack.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if below[y, x] and not ocean[y, x]:
                ocean[y, x] = True
                stack.append((y, x))

    while stack:
        y, x = stack.pop()
        for dy, dx, _ in NEIGHBOURS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and below[ny, nx] and not ocean[ny, nx]:
                ocean[ny, nx] = True
                stack.append((ny, nx))
    return ocean


def fill_depressions(elev, seeds):
    """Priority flood (Barnes et al.). Returns a surface with no interior pits."""
    h, w = elev.shape
    filled = np.array(elev, dtype=np.float64)
    closed = np.zeros((h, w), dtype=bool)

    seed = seeds.copy()
    seed[0, :] = True
    seed[-1, :] = True
    seed[:, 0] = True
    seed[:, -1] = True

    heap = []
    ys, xs = np.nonzero(seed)
    for y, x in zip(ys.tolist(), xs.tolist()):
        closed[y, x] = True
        heap.append((float(elev[y, x]), y, x))
    heapq.heapify(heap)

    eps = 1e-5
    push = heapq.heappush
    pop = heapq.heappop
    while heap:
        e, y, x = pop(heap)
        for dy, dx, _ in NEIGHBOURS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and not closed[ny, nx]:
                ne = elev[ny, nx]
                if ne < e + eps:
                    ne = e + eps
                filled[ny, nx] = ne
                closed[ny, nx] = True
                push(heap, (float(ne), ny, nx))
    return filled.astype(np.float32)


def receivers(filled):
    """D8 steepest-descent neighbour for every cell, as a flat index (-1 = sink)."""
    h, w = filled.shape
    padded = np.pad(filled, 1, mode="constant", constant_values=np.inf)
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")

    slopes = []
    indices = []
    for dy, dx, dist in NEIGHBOURS:
        nbr = padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        slopes.append((filled - nbr) / dist)
        ny = np.clip(ys + dy, 0, h - 1)
        nx = np.clip(xs + dx, 0, w - 1)
        indices.append(ny * w + nx)

    stack_s = np.stack(slopes)
    stack_i = np.stack(indices)
    best = np.argmax(stack_s, axis=0)
    best_slope = np.take_along_axis(stack_s, best[None], 0)[0]
    recv = np.take_along_axis(stack_i, best[None], 0)[0]
    return np.where(best_slope > 0.0, recv, -1).astype(np.int64)


def flow_accumulation(filled, land):
    """Rain one unit on every land cell and route it downhill."""
    h, w = filled.shape
    recv = receivers(filled).ravel()
    acc = np.where(land.ravel(), 1.0, 0.0).astype(np.float64)

    order = np.argsort(filled, axis=None)[::-1]
    for i in order.tolist():
        j = recv[i]
        if j >= 0:
            acc[j] += acc[i]
    return acc.reshape(h, w).astype(np.float32)


def _chaikin(points, passes=2):
    """Round off a polyline by corner cutting.

    River paths follow eight compass directions between cell centres, which
    reads as a staircase once magnified. Chaikin's algorithm replaces each
    corner with two points a quarter of the way along its edges, which turns
    the staircase into a meander without moving the path off its cells.
    """
    for _ in range(passes):
        if len(points) < 3:
            break
        head, tail = points[:-1], points[1:]
        q = head * 0.75 + tail * 0.25
        r = head * 0.25 + tail * 0.75
        mixed = np.empty((len(q) + len(r), points.shape[1]), dtype=np.float32)
        mixed[0::2] = q
        mixed[1::2] = r
        points = np.vstack([points[:1], mixed, points[-1:]])
    return points


def river_paths(filled, acc, river, land, lake, ocean, max_acc):
    """Trace the river network as smoothed polylines of (x, y, strength).

    Walks downstream from every headwater, stopping where another path has
    already claimed the channel - the shared point keeps tributaries visually
    joined to the trunk without redrawing it once per headwater.
    """
    h, w = filled.shape
    recv = receivers(filled).ravel()
    is_river = river.ravel()
    sink = (lake | ocean | ~land).ravel()
    flat_acc = acc.ravel()
    scale = np.log1p(max(max_acc, 2.0))

    indices = np.nonzero(is_river)[0]
    if indices.size == 0:
        return []

    # A headwater is a river cell nothing upstream drains into.
    has_donor = np.zeros(h * w, dtype=bool)
    for i in indices.tolist():
        j = recv[i]
        if j >= 0 and is_river[j]:
            has_donor[j] = True

    def point(i):
        y, x = divmod(int(i), w)
        return (x + 0.5, y + 0.5, float(np.log1p(flat_acc[i]) / scale))

    claimed = np.zeros(h * w, dtype=bool)
    paths = []
    starts = [i for i in indices.tolist() if not has_donor[i]]
    for start in starts:
        chain = []
        node = start
        while True:
            chain.append(point(node))
            claimed[node] = True
            nxt = recv[node]
            if nxt < 0:
                break
            if sink[nxt]:
                chain.append(point(nxt))      # carry the mouth into the water
                break
            if not is_river[nxt]:
                break
            if claimed[nxt]:
                chain.append(point(nxt))      # join an existing channel
                break
            node = int(nxt)
        if len(chain) >= 2:
            paths.append(_chaikin(np.asarray(chain, dtype=np.float32)))
    return paths


def paths_to_segments(paths):
    """Flatten polylines into (x0, y0, x1, y1, strength) rows for drawing."""
    rows = []
    for path in paths:
        starts = path[:-1]
        ends = path[1:]
        strength = np.maximum(starts[:, 2], ends[:, 2])
        rows.append(np.column_stack([starts[:, 0], starts[:, 1],
                                     ends[:, 0], ends[:, 1], strength]))
    if not rows:
        return np.zeros((0, 5), dtype=np.float32)
    return np.vstack(rows).astype(np.float32)


def build_water(elev, params):
    """Returns dict with ocean, lake, river, accumulation and filled surface."""
    sea = float(params.sea_level)
    ocean = ocean_mask(elev, sea)
    land = elev >= sea

    filled = fill_depressions(elev, ocean)
    acc = flow_accumulation(filled, land)

    # Lakes: hollows the fill had to raise, plus inland sub-sea-level basins.
    depth = filled - elev
    lake_thresh = 0.014 * (1.6 - float(np.clip(params.lake_amount, 0.0, 1.0)))
    lake = (depth > lake_thresh) & land
    inland_sea = (~ocean) & (elev < sea)
    lake = lake | inland_sea

    # Rivers: the wettest few percent of land by upstream area.
    density = float(np.clip(params.river_density, 0.0, 1.0))
    share = 0.005 + 0.055 * density          # fraction of land that runs wet
    land_acc = acc[land & ~lake]
    if land_acc.size > 32:
        thresh = float(np.quantile(land_acc, 1.0 - share))
    else:
        thresh = float("inf")
    thresh = max(thresh, 4.0)
    river = land & ~lake & (acc >= thresh)
    paths = river_paths(filled, acc, river, land, lake, ocean,
                        float(acc.max()) if acc.size else 1.0)

    # Where wetlands and beaches can form is a cell-scale question, so decide
    # it once here. The detail renderer samples these instead of recomputing
    # them, which keeps the zoomed-in map agreeing with the overview.
    # Only lake shores and the lower reaches of big rivers get marshy. Letting
    # every headwater stream qualify paints a wetland ribbon along the whole
    # network, which is neither realistic nor nice to look at.
    major = river & (acc >= thresh * 10.0)
    near_fresh = _dilate(lake, 1) | _dilate(major, 1)
    near_ocean = _dilate(ocean, 1)

    return {
        "river_paths": paths,
        "river_segments": paths_to_segments(paths),
        "near_fresh": near_fresh,
        "near_ocean": near_ocean,
        "ocean": ocean,
        "land": land,
        "lake": lake,
        "river": river,
        "accumulation": acc,
        # Log scale, because upstream area spans orders of magnitude and the
        # detail renderer interpolates this to draw rivers at any zoom.
        "log_accumulation": np.log1p(acc).astype(np.float32),
        "river_threshold": float(thresh),
        "log_river_threshold": float(np.log1p(thresh)),
        "lake_threshold": float(lake_thresh),
        "filled": filled,
    }
