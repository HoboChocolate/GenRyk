"""Ground-level water: river channels carved from the simulated network, lakes
as flat planes, and the blending that joins both to the surrounding ground.

Why this module exists at all
-----------------------------
Terrain detail can be invented locally: a hill does not need to know about
hills four hundred kilometres away, so hashed noise can add plausible relief at
any zoom for free. Hydrology cannot work that way. A river's course is the
result of flow accumulation over the whole grid - a global computation - so a
tributary cannot be hashed into existence and still join anything, still run
downhill. At ground level, rivers must therefore be *carved* from the courses
``genryk.generation.hydrology`` already traced, never invented.

What that means in practice is that this module owns exactly two jobs:

* turn ``world.water["river_paths"]`` - Chaikin-smoothed polylines in cell
  coordinates - into a continuous channel: a smooth cross-section cut into the
  noise field, widening downstream with upstream area, with a water surface
  that falls monotonically from source to mouth;
* turn ``world.water["lake"]`` into flat planes at the fill level, with a
  shelving shore instead of a step.

Coordinates and units
---------------------
World metres relate to the simulation grid as ``cell_x = mx / cell_m``, with
grid cell ``(i, j)`` *centred* at cell coordinate ``(i + 0.5, j + 0.5)`` - the
convention ``hydrology.river_paths`` emits and the 2-D map draws with. ``+x``
runs east (increasing column), ``+y`` runs south (increasing row). Heights are
metres above sea level, sea level being ``z = 0``; the ocean is somebody
else's problem and is ignored here.

Speed
-----
``carve`` is called with hundreds of thousands of points per ray-marching
step, so nothing here loops over points and nothing scans the segment list per
point. ``__init__`` buckets every polyline segment into the cell grid and
stores a fixed-width neighbour table - the segments nearest each cell centre
that could possibly reach into it - so a query gathers a handful of
candidates for its own cell and takes a vectorised minimum. Points whose cell
holds no candidate at all never reach the distance maths.
"""

import numpy as np

try:                                    # scipy is a hard requirement of the
    from scipy import ndimage as _ndi   # project, but lakes are optional, so
except ImportError:                     # degrade to rivers-only rather than
    _ndi = None                         # refusing to import.

try:                                    # added in scipy 1.12
    from scipy.optimize import isotonic_regression as _sp_isotonic
except ImportError:                     # pragma: no cover
    _sp_isotonic = None

__all__ = ["WaterCarver", "NO_WATER"]

NO_WATER = -1e9        # water_z sentinel: no standing water at this point

# Grid cell (i, j) sits at cell coordinate (i + CELL_CENTRE, j + CELL_CENTRE).
# Changing this moves rivers relative to the elevation grid by half a cell, so
# it must agree with whatever samples ``world.elevation``.
CELL_CENTRE = 0.5


def _smoothstep(t):
    """C1 ease curve on [0, 1]; t is assumed already clamped."""
    return t * t * (3.0 - 2.0 * t)


def _isotonic_decreasing(y):
    """Nearest non-increasing sequence to ``y`` in least squares (PAVA)."""
    if _sp_isotonic is not None:
        return _sp_isotonic(y, increasing=False).x
    # Pool adjacent violators, written out for the case scipy is too old.
    val = np.empty(len(y), dtype=np.float64)
    wgt = np.empty(len(y), dtype=np.float64)
    size = 0
    for v in np.asarray(y, dtype=np.float64):
        val[size] = v
        wgt[size] = 1.0
        size += 1
        while size > 1 and val[size - 2] < val[size - 1]:
            w = wgt[size - 2] + wgt[size - 1]
            val[size - 2] = (val[size - 2] * wgt[size - 2]
                             + val[size - 1] * wgt[size - 1]) / w
            wgt[size - 2] = w
            size -= 1
    return np.repeat(val[:size], wgt[:size].astype(np.int64))


def _cos2(t):
    """cos(pi/2 * t)^2 for t in [0, 1]: 1 at 0, 0 at 1, flat at both ends.

    This is the taper every cross-section here is built from. Its zero slope at
    both ends is the point: a channel wall that meets the surrounding ground
    with matching gradient leaves no crease for the renderer to catch the light
    on, which a linear or a bare parabolic taper both would.
    """
    c = np.cos(np.float32(np.pi * 0.5) * t)
    return c * c


class WaterCarver:
    """Cuts the simulated river network and lakes into a continuous height field.

    Construct once per world - the spatial index is built here - then call
    :meth:`carve` per ray-marching step.
    """

    # --- channel hydraulic geometry ----------------------------------------
    # Downstream hydraulic geometry: width and depth follow a power of
    # discharge, and discharge follows upstream area, which is what
    # ``accumulation`` counts. Anchored at the river threshold so the smallest
    # channel the simulation admits is a brook you could step over, whatever
    # the map size or river density.
    WIDTH_AT_THRESHOLD_M = 2.5     # water-surface width where a river starts
    WIDTH_EXPONENT = 0.70
    WIDTH_MAX_M = 260.0
    DEPTH_AT_THRESHOLD_M = 0.50    # channel depth there
    DEPTH_EXPONENT = 0.45
    DEPTH_MAX_M = 16.0

    # --- channel cross-section ---------------------------------------------
    # Half-width of the cut, as a multiple of the nominal water-surface width.
    # Bank-full is wider than the waterline, so the waterline lands near the
    # nominal width (see WATER_WIDTH_FRAC).
    CHANNEL_HALF_FACTOR = 0.72
    VALLEY_R_FACTOR = 4.0          # bank blend reaches this many half-widths
    VALLEY_DEPTH_FRAC = 0.35       # and is this deep at the thalweg
    FREEBOARD_FRAC = 0.40          # water sits this fraction of the cut below
    #                                the original ground: the rest is depth
    WATER_WIDTH_FRAC = 0.69        # where that level meets the cross-section
    PULL_STRENGTH = 1.0            # how hard the channel pulls the noisy
    #                                terrain onto the hydrology's own surface
    MAX_PULL_SLOPE = 0.15          # and the steepest grade it may use to do it
    MIN_WATER_DEPTH_M = 0.20       # floor under the waterline, so a channel
    #                                always holds water however noisy the bed
    TIE_TOL_M = 0.2                # channels this close count as one place

    # --- lakes ---------------------------------------------------------------
    LAKE_SHORE_FRAC = 0.35         # shore blend, as a fraction of a cell
    LAKE_MIN_DEPTH_M = 1.5         # so a barely-filled hollow is still wet

    # --- index -----------------------------------------------------------
    # Candidate segments stored per cell. The width is chosen at build time -
    # just wide enough that no cell has to discard a candidate - and capped, so
    # a pathological confluence cannot blow up the hot path's temporaries.
    INDEX_K_MIN = 8
    INDEX_K_MAX = 48
    INDEX_TIERS = (4, 8, 12, INDEX_K_MAX)
    MAX_INFLUENCE_FRAC = 0.25      # a channel never reaches further than this
    #                                fraction of a cell, which is what keeps a
    #                                one-cell neighbourhood a sufficient index
    #                                and keeps the quick reject tight

    def __init__(self, world, cell_m=None, max_alt_m=None):
        params = getattr(world, "params", None)
        self.cell_m = float(cell_m if cell_m is not None
                            else getattr(params, "cell_m", 2000.0))
        self.max_alt_m = float(max_alt_m if max_alt_m is not None
                               else getattr(params, "max_alt_m", 4200.0))
        self.sea_level = float(getattr(params, "sea_level", 0.32))
        self._alt_scale = self.max_alt_m / max(1.0 - self.sea_level, 1e-6)

        water = getattr(world, "water", None) or {}
        elev = np.ascontiguousarray(world.elevation, dtype=np.float32)
        self.gh, self.gw = elev.shape
        self._ncells = self.gh * self.gw

        filled = np.asarray(water.get("filled", elev), dtype=np.float32)
        # The depression-filled surface in metres, kept for query time: it is
        # what the channel pulls terrain onto, and it has to be sampled at the
        # query point rather than carried on the segments. Reading it off the
        # nearest segment puts a seam everywhere the nearest-segment choice
        # flips - on the outside of every bend, where two consecutive segments
        # project a point onto two places far apart along the river - and those
        # seams are metres high.
        self._filled_m = self._to_metres(filled)
        acc_grid = water.get("accumulation")
        if acc_grid is None:
            log_acc = np.asarray(water.get("log_accumulation",
                                           np.zeros_like(elev)), np.float32)
            acc_grid = np.expm1(log_acc.astype(np.float64))
        acc_grid = np.asarray(acc_grid, dtype=np.float32)
        self.river_threshold = float(water.get("river_threshold", 1.0)) or 1.0

        # The furthest any channel reaches from its centreline. Capped at a
        # fraction of a cell so that every segment able to touch a point is
        # guaranteed to live in that point's cell or one of its eight
        # neighbours - the assumption the index rests on.
        self.max_influence_m = self.MAX_INFLUENCE_FRAC * self.cell_m

        # Lakes first: a river's long profile needs their levels, because a
        # lake is the datum the reach above it stands on.
        self._build_lakes(water, elev, filled)
        self._build_river_index(water, filled, acc_grid)

    # ------------------------------------------------------------------ util
    def _to_metres(self, elev):
        """0..1 simulation elevation -> metres above sea level."""
        return ((np.asarray(elev, dtype=np.float32) - np.float32(self.sea_level))
                * np.float32(self._alt_scale)).astype(np.float32)

    def _bilinear(self, grid, cx, cy):
        """Smoothstep-bilinear sample at cell coordinates, cell (i, j)
        centred at (i + CELL_CENTRE, j + CELL_CENTRE).

        Smoothstep rather than plain bilinear because that is how the ground
        field interpolates the same grid, and the two have to agree: the
        channel pulls terrain onto this surface, so any disagreement between
        this interpolation and the field's shows up as a gash or a ridge along
        every river.
        """
        fx = np.clip(np.asarray(cx, np.float64) - CELL_CENTRE, 0.0, self.gw - 1.0)
        fy = np.clip(np.asarray(cy, np.float64) - CELL_CENTRE, 0.0, self.gh - 1.0)
        x0 = np.floor(fx).astype(np.int32)
        y0 = np.floor(fy).astype(np.int32)
        x1 = np.minimum(x0 + 1, self.gw - 1)
        y1 = np.minimum(y0 + 1, self.gh - 1)
        tx = _smoothstep((fx - x0).astype(np.float32))
        ty = _smoothstep((fy - y0).astype(np.float32))
        top = grid[y0, x0] + (grid[y0, x1] - grid[y0, x0]) * tx
        bot = grid[y1, x0] + (grid[y1, x1] - grid[y1, x0]) * tx
        return (top + (bot - top) * ty).astype(np.float32)

    def _nearest(self, grid, cx, cy):
        """Nearest-cell sample at cell coordinates.

        Used for upstream area, which must *not* be interpolated: accumulation
        jumps by orders of magnitude between a channel cell and the hillside
        beside it, so bilinear sampling on a path point that sits even slightly
        off centre averages a big river with dry ground and reports a brook.
        """
        i = np.clip(np.asarray(cx, np.float64).astype(np.int32), 0, self.gw - 1)
        j = np.clip(np.asarray(cy, np.float64).astype(np.int32), 0, self.gh - 1)
        return grid[j, i]

    def channel_metrics(self, acc):
        """(water-surface width, channel depth) in metres for an upstream area.

        Exposed because the 2-D map and any future boat or ford logic should
        agree with the geometry actually cut here rather than re-deriving it.
        """
        q = np.maximum(np.asarray(acc, np.float32)
                       / np.float32(self.river_threshold), np.float32(1.0))
        width = np.minimum(self.WIDTH_AT_THRESHOLD_M * q ** self.WIDTH_EXPONENT,
                           self.WIDTH_MAX_M)
        depth = np.minimum(self.DEPTH_AT_THRESHOLD_M * q ** self.DEPTH_EXPONENT,
                           self.DEPTH_MAX_M)
        return width.astype(np.float32), depth.astype(np.float32)

    # --------------------------------------------------------------- rivers
    def _build_river_index(self, water, filled, acc_grid):
        paths = [np.asarray(p, dtype=np.float32) for p in
                 (water.get("river_paths") or [])]
        paths = [p for p in paths if p.ndim == 2 and p.shape[0] >= 2]
        self.n_paths = len(paths)
        if not paths:
            self._empty_rivers()
            return

        counts = np.array([len(p) for p in paths], dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(counts)])
        pts = np.vstack([p[:, :2] for p in paths]).astype(np.float32)
        px_c, py_c = pts[:, 0], pts[:, 1]          # cell coordinates
        n_pts = len(pts)
        self.n_points = n_pts

        # Ground reference along the channel: the depression-filled surface the
        # flow routing itself used. Taking it from ``filled`` rather than from
        # the noise field is what makes the water surface independent of
        # invented detail, and so flat across the channel and stable downstream.
        #
        # Interpolated, not cell-sampled, and that choice matters more than it
        # looks. A path point sits anywhere inside its cell, so the cell's own
        # value can be a hundred metres off what the ground field interpolates
        # at the same place - and since the channel pulls the terrain onto this
        # surface, that difference would be cut into the ground as a gash.
        #
        # The cost is that the interpolated profile is not monotone where
        # corner-cutting took the line across a contour, so it is made monotone
        # below: ``_smooth_profiles`` works on the drops rather than the
        # heights, which cannot turn a descent into a climb.
        g = self._to_metres(self._bilinear(filled, px_c, py_c)).astype(np.float64)
        self._monotonise(g, counts, starts)

        # Enforce "no river runs uphill" on the whole network, not just within
        # a path. Each path is a chain; a path that ends by joining another ends
        # on a point of that other path (moved slightly by Chaikin smoothing,
        # hence a nearest-point match rather than an equality test). Relaxing
        # the running minimum downstream over that DAG, in topological order,
        # makes the result monotone by construction instead of by hope.
        nxt = np.full(n_pts, -1, dtype=np.int64)
        for k, c in enumerate(counts):
            s = starts[k]
            nxt[s:s + c - 1] = np.arange(s + 1, s + c, dtype=np.int64)
        self._link_path_ends(paths, counts, starts, pts, nxt)
        self._relax_downstream(g, nxt)

        acc = self._nearest(acc_grid, px_c, py_c)
        width, depth = self.channel_metrics(acc)
        w_half = np.maximum(width * self.CHANNEL_HALF_FACTOR,
                            0.5).astype(np.float32)
        depth = depth.astype(np.float32)

        # Water surface: a fixed fraction of the cut below the reference
        # ground, so banks stand clear of the water at every river size.
        # A traced course carries one point into whatever it drains to, which
        # for a river reaching the coast is a sea-floor cell tens or hundreds
        # of metres down. Letting the bed reference follow it there would
        # gouge a funnel into the shoreline; sea level is where a river mouth
        # belongs. Clamping from below leaves the profile non-increasing.
        g32 = np.maximum(g.astype(np.float32), np.float32(0.0))
        cut_centre = depth * np.float32(1.0 + self.VALLEY_DEPTH_FRAC)
        zw = g32 - np.float32(self.FREEBOARD_FRAC) * cut_centre
        # The backwater datum is applied last and is allowed to win: where a
        # lake backs up into the channel the water stands at the lake's level
        # even if that drowns the banks, because a surface that steps up on
        # entering a lake is the one error here nobody would forgive. Then meet
        # the sea at zero - a mouth joins the ocean, it does not dive under it.
        # Both of these are a max against a sequence that is itself
        # non-increasing downstream, so neither can undo the order above.
        zw = np.maximum(zw, self._backwater(px_c, py_c, counts, starts))
        zw = np.maximum(zw, np.float32(0.0))

        # Segments, as endpoint pairs with their endpoint attributes, so width,
        # depth and water level all interpolate along a segment and a channel
        # widens smoothly downstream rather than in steps.
        keep = np.ones(n_pts, dtype=bool)
        keep[starts[1:] - 1] = False               # last point of each path
        a_idx = np.flatnonzero(keep)
        b_idx = a_idx + 1

        s = self.cell_m
        ax = (px_c[a_idx] * s).astype(np.float32)
        ay = (py_c[a_idx] * s).astype(np.float32)
        bx = (px_c[b_idx] * s).astype(np.float32)
        by = (py_c[b_idx] * s).astype(np.float32)
        dx = bx - ax
        dy = by - ay
        len2 = dx * dx + dy * dy
        live = len2 > 1e-6                        # drop duplicate points
        a_idx, b_idx = a_idx[live], b_idx[live]
        ax, ay, bx, by = ax[live], ay[live], bx[live], by[live]
        dx, dy, len2 = dx[live], dy[live], len2[live]

        self._ax, self._ay = ax, ay
        self._dx, self._dy = dx, dy
        self._inv_len2 = (1.0 / len2).astype(np.float32)
        self._g0 = g32[a_idx]
        self._g1 = g.astype(np.float32)[b_idx]
        self._zw0, self._zw1 = zw[a_idx], zw[b_idx]
        self._dzw = self._zw1 - self._zw0
        self._w0, self._w1 = w_half[a_idx], w_half[b_idx]
        self._d0, self._d1 = depth[a_idx], depth[b_idx]
        self.n_segments = len(ax)

        self._build_cell_table(ax, ay, bx, by)
        self.has_rivers = self.n_segments > 0

    def _backwater(self, px_c, py_c, counts, starts):
        """The lake level each path point stands above, metres (-inf if none).

        A river cannot run below the lake it flows into: the lake backs up into
        the channel until the two surfaces meet. Taking a running maximum
        *upstream* from each lake the path passes through gives that backwater
        datum directly, and because the running maximum is itself
        non-increasing downstream, clamping the profile up to it cannot break
        the profile's own monotonicity. Without this the water surface drops by
        its freeboard just short of a lake and then steps back up onto the
        lake's plane - the one artefact in all of this that genuinely looks
        like a river running uphill.
        """
        out = np.full(len(px_c), -np.inf, dtype=np.float32)
        if self._lake_mask is None:
            return out
        i = np.clip(np.asarray(px_c, np.float64).astype(np.int32), 0, self.gw - 1)
        j = np.clip(np.asarray(py_c, np.float64).astype(np.int32), 0, self.gh - 1)
        on_lake = self._lake_mask[j, i]
        out[on_lake] = self._lake_level_m[j[on_lake], i[on_lake]]
        for k in range(len(counts)):
            s0 = int(starts[k])
            e0 = s0 + int(counts[k])
            out[s0:e0] = np.maximum.accumulate(out[s0:e0][::-1])[::-1]
        return out

    def _empty_rivers(self):
        z32 = np.zeros(0, dtype=np.float32)
        self.n_points = self.n_segments = 0
        self._ax = self._ay = self._dx = self._dy = z32
        self._inv_len2 = z32
        self._zw0 = self._zw1 = self._w0 = self._w1 = self._d0 = self._d1 = z32
        self._dzw = z32
        self.index_k = self.INDEX_K_MIN
        self._table = np.zeros((0, self.index_k), dtype=np.int32)
        self._cell_count = np.zeros(self._ncells, dtype=np.int16)
        self._cell_has = np.zeros(self._ncells, dtype=bool)
        self.index_overflow = 0
        self.index_max_candidates = 0
        self.has_rivers = False

    def _link_path_ends(self, paths, counts, starts, pts, nxt):
        """Point each joining path's last point at the trunk point it reaches."""
        if len(paths) < 2:
            return
        try:
            from scipy.spatial import cKDTree
        except ImportError:
            return
        path_of = np.repeat(np.arange(len(paths), dtype=np.int64), counts)
        path_of = np.asarray(path_of)
        tree = cKDTree(pts)
        ends = starts[1:] - 1
        k = min(12, len(pts))
        dist, idx = tree.query(pts[ends], k=k)
        dist = np.atleast_2d(dist)
        idx = np.atleast_2d(idx)
        own = path_of[ends]
        for row, e in enumerate(ends.tolist()):
            for col in range(k):
                j = int(idx[row, col])
                if path_of[j] != own[row] and dist[row, col] < 1.5:
                    # Link to the vertex *above* the one nearest the mouth,
                    # when there is one on the same path. The junction itself
                    # usually falls partway along a trunk segment, and lowering
                    # only the vertex below it leaves the trunk's interpolated
                    # level at the junction still above the tributary pouring
                    # into it. Starting one vertex higher puts the whole
                    # segment that contains the junction under the relaxation.
                    if j > 0 and path_of[j - 1] == path_of[j]:
                        j -= 1
                    nxt[e] = j
                    break

    @staticmethod
    def _monotonise(g, counts, starts):
        """Make each long profile non-increasing, moving it as little as it can.

        The interpolated profile climbs here and there, because Chaikin's
        corner-cutting takes the line a little way across a contour. Those are
        small and local, and the fix has to be local too: clamping the drops
        and re-integrating accumulates every correction into a drift of tens of
        metres by the mouth. Isotonic regression gives the nearest
        non-increasing sequence in least squares, so a wiggle is flattened
        where it happens and the rest of the reach does not move at all.
        """
        for k in range(len(counts)):
            c = int(counts[k])
            if c < 2:
                continue
            s0 = int(starts[k])
            g[s0:s0 + c] = _isotonic_decreasing(g[s0:s0 + c])

    @staticmethod
    def _relax_downstream(z, nxt):
        """z[next] = min(z[next], z[i]) in topological order, in place."""
        n = len(z)
        indeg = np.zeros(n, dtype=np.int32)
        has_next = nxt >= 0
        np.add.at(indeg, nxt[has_next], 1)
        stack = np.flatnonzero(indeg == 0).tolist()
        nxt_l = nxt.tolist()
        indeg_l = indeg.tolist()
        z_l = z.tolist()
        seen = 0
        while stack:
            i = stack.pop()
            seen += 1
            j = nxt_l[i]
            if j >= 0:
                if z_l[i] < z_l[j]:
                    z_l[j] = z_l[i]
                indeg_l[j] -= 1
                if indeg_l[j] == 0:
                    stack.append(j)
        if seen == n:                       # a cycle would leave nodes unvisited
            z[:] = z_l

    def _build_cell_table(self, ax, ay, bx, by):
        """Bucket segments into cells, keep the K nearest per cell.

        A segment goes into every cell its centreline crosses; the table for a
        cell then draws on that cell and its eight neighbours, which is
        sufficient because ``max_influence_m`` is under one cell. Candidates
        too far from the cell centre to reach any point inside it are dropped
        before the K cut, so the K slots go to segments that can actually
        matter.
        """
        s = self.cell_m
        gw, gh = self.gw, self.gh
        n_seg = len(ax)

        # Sample along each segment densely enough that no crossed cell is
        # skipped, however long the segment.
        seg_len_cells = np.hypot(bx - ax, by - ay) / s
        n_frac = int(np.clip(np.ceil(float(seg_len_cells.max()) * 4.0) + 2.0,
                             3.0, 96.0))
        fr = np.linspace(0.0, 1.0, n_frac, dtype=np.float32)
        sx = (ax[:, None] + (bx - ax)[:, None] * fr[None, :]) / s
        sy = (ay[:, None] + (by - ay)[:, None] * fr[None, :]) / s
        ci = np.clip(sx.astype(np.int32), 0, gw - 1).ravel()
        cj = np.clip(sy.astype(np.int32), 0, gh - 1).ravel()
        seg = np.repeat(np.arange(n_seg, dtype=np.int64), n_frac)

        cell = cj.astype(np.int64) * gw + ci
        key = np.unique(cell * n_seg + seg)
        cell = key // n_seg
        seg = (key % n_seg).astype(np.int64)
        ci = (cell % gw).astype(np.int64)
        cj = (cell // gw).astype(np.int64)

        # Spread each (cell, segment) pair over the cell's 3x3 neighbourhood:
        # a point only ever looks at its own cell's row of the table, so every
        # cell must already know about the segments just outside it.
        oi = np.array([-1, 0, 1, -1, 0, 1, -1, 0, 1], dtype=np.int64)
        oj = np.array([-1, -1, -1, 0, 0, 0, 1, 1, 1], dtype=np.int64)
        ti = (ci[None, :] + oi[:, None]).ravel()
        tj = (cj[None, :] + oj[:, None]).ravel()
        tseg = np.tile(seg, 9)
        ok = (ti >= 0) & (ti < gw) & (tj >= 0) & (tj < gh)
        ti, tj, tseg = ti[ok], tj[ok], tseg[ok]
        tcell = tj * gw + ti

        key = np.unique(tcell * n_seg + tseg)
        tcell = key // n_seg
        tseg = (key % n_seg).astype(np.int64)

        # Distance from the cell centre to each candidate, used both to prune
        # and to rank.
        qx = ((tcell % gw).astype(np.float32) + np.float32(CELL_CENTRE)) * s
        qy = ((tcell // gw).astype(np.float32) + np.float32(CELL_CENTRE)) * s
        dist = self._seg_distance(qx, qy, tseg)[0]
        reach = self.max_influence_m + 0.70711 * s + 1.0
        near = dist <= reach
        tcell, tseg, dist = tcell[near], tseg[near], dist[near]

        order = np.lexsort((dist, tcell))
        tcell, tseg = tcell[order], tseg[order]
        if len(tcell):
            new = np.ones(len(tcell), dtype=bool)
            new[1:] = tcell[1:] != tcell[:-1]
            grp_start = np.flatnonzero(new)
            grp_count = np.diff(np.append(grp_start, len(tcell)))
            rank = np.arange(len(tcell)) - np.repeat(grp_start, grp_count)
            self.index_max_candidates = int(grp_count.max())
            K = int(np.clip(self.index_max_candidates,
                            self.INDEX_K_MIN, self.INDEX_K_MAX))
            self.index_overflow = int((grp_count > K).sum())
            grp_start_cells = tcell[grp_start]
            take = rank < K
            tcell, tseg, rank = tcell[take], tseg[take], rank[take]
        else:
            self.index_overflow = 0
            self.index_max_candidates = 0
            K = self.INDEX_K_MIN
        self.index_k = K

        # uint16 where it fits: on a big map the table is the largest thing
        # this class holds, and halving it is free.
        idt = np.uint16 if n_seg <= 65535 else np.int32
        table = np.zeros((self._ncells, K), dtype=idt)
        count = np.zeros(self._ncells, dtype=np.int16)
        has = np.zeros(self._ncells, dtype=bool)
        if len(tcell):
            count[grp_start_cells] = np.minimum(grp_count, K).astype(np.int16)
            # Empty slots repeat slot 0, so the distance minimum is unaffected
            # and no masking is needed in the hot path.
            first = np.zeros(self._ncells, dtype=idt)
            first[tcell[rank == 0]] = tseg[rank == 0].astype(idt)
            table[:] = first[:, None]
            table[tcell, rank] = tseg.astype(idt)
            has[tcell] = True
        self._table = table
        self._cell_count = count
        self._cell_has = has

    def _seg_distance(self, qx, qy, seg):
        """Distance from points to their paired segments. -> (dist, t)."""
        ax = self._ax[seg]
        ay = self._ay[seg]
        dx = self._dx[seg]
        dy = self._dy[seg]
        t = ((qx - ax) * dx + (qy - ay) * dy) * self._inv_len2[seg]
        np.clip(t, 0.0, 1.0, out=t)
        ex = qx - (ax + t * dx)
        ey = qy - (ay + t * dy)
        return np.sqrt(ex * ex + ey * ey, dtype=np.float32), t

    # ---------------------------------------------------------------- lakes
    def _build_lakes(self, water, elev, filled):
        """Flat plane per lake, plus the fields needed to shelve its shore."""
        lake = water.get("lake")
        self.has_lakes = False
        self.n_lakes = 0
        self._lake_mask = None
        if lake is None or _ndi is None:
            self._lake_near = np.zeros(self._ncells, dtype=bool)
            return
        lake = np.asarray(lake, dtype=bool)
        if not lake.any():
            self._lake_near = np.zeros(self._ncells, dtype=bool)
            return

        # One level per connected basin. The priority flood raises each cell a
        # hair above its predecessor, so a basin's filled surface is not quite
        # flat; its minimum is the cell next to the spill point, which is the
        # level the basin actually stands at. Taking the minimum keeps the plane
        # flat without flooding the shallow margin the maximum would drown.
        labels, n = _ndi.label(lake, structure=np.ones((3, 3), dtype=np.int32))
        self.n_lakes = int(n)
        levels = _ndi.minimum(filled, labels, index=np.arange(1, n + 1))
        levels = np.atleast_1d(np.asarray(levels, dtype=np.float32))

        level_grid = np.zeros(lake.shape, dtype=np.float32)
        level_grid[lake] = levels[labels[lake] - 1]

        # Signed distance to the shoreline, in cells, and the level of the
        # nearest lake so the shore blend knows what it is blending towards.
        d_out, ind = _ndi.distance_transform_edt(~lake, return_indices=True)
        d_in = _ndi.distance_transform_edt(lake)
        self._lake_sd = (d_out - d_in).astype(np.float32)
        self._lake_mask = lake
        self._lake_level_m = self._to_metres(level_grid[ind[0], ind[1]])
        self._lake_bed_m = self._to_metres(elev)

        self.lake_shore_m = float(self.LAKE_SHORE_FRAC * self.cell_m)
        band = self.lake_shore_m / self.cell_m + 1.5
        self._lake_near = (self._lake_sd < band).ravel().copy()
        self.has_lakes = True

    # ---------------------------------------------------------------- carve
    def carve(self, mx, my, h, footprint):
        """Cut rivers and lakes into a height field.

        ``mx``, ``my``: float32 arrays of world metres, same shape.
        ``h``: float32 terrain height in metres at those points, as the noise
        field produced it. ``footprint``: scalar or same-shaped array, metres -
        the ground width one sample stands for, used to prefilter: a channel
        narrower than the footprint is widened and shallowed in proportion, so
        a distant river thins to a ribbon instead of aliasing into speckle.

        Returns ``(h_out, water_z)``, both float32 and shaped like ``mx``:
        ``h_out`` is ``h`` with channels cut into it, ``water_z`` the water
        surface height in metres where there is water and ``NO_WATER``
        elsewhere.
        """
        shape = np.shape(mx)
        fx = np.ascontiguousarray(np.ravel(mx), dtype=np.float32)
        fy = np.ascontiguousarray(np.ravel(my), dtype=np.float32)
        h_out = np.array(np.ravel(h), dtype=np.float32)
        n = h_out.size
        water_z = np.full(n, NO_WATER, dtype=np.float32)
        if n == 0:
            return h_out.reshape(shape), water_z.reshape(shape)

        if np.isscalar(footprint) or np.ndim(footprint) == 0:
            fp = np.float32(max(float(footprint), 0.0))
            fp_flat = None
        else:
            fp_flat = np.maximum(np.ravel(np.asarray(footprint, np.float32)),
                                 np.float32(0.0))
            fp = None

        inv = np.float32(1.0 / self.cell_m)
        ci = np.clip((fx * inv).astype(np.int32), 0, self.gw - 1)
        cj = np.clip((fy * inv).astype(np.int32), 0, self.gh - 1)
        flat_cell = cj.astype(np.int64) * self.gw + ci

        if self.has_rivers:
            # A cell's table row is sorted by distance and most rows are
            # mostly padding, so splitting the query by how many candidates the
            # cell really holds lets the common case do a fraction of the work
            # of the crowded confluence that sized the table.
            counts = self._cell_count[flat_cell]
            lo_k = 0
            for k in self.INDEX_TIERS:
                k = min(k, self.index_k)
                if k <= lo_k:
                    continue
                sel = np.flatnonzero((counts > lo_k) & (counts <= k))
                lo_k = k
                if sel.size:
                    self._carve_rivers(sel, fx, fy, flat_cell, h_out, water_z,
                                       fp if fp_flat is None else fp_flat[sel],
                                       k)
                if k >= self.index_k:
                    break
        if self.has_lakes:
            sel = np.flatnonzero(self._lake_near[flat_cell])
            if sel.size:
                self._carve_lakes(sel, fx, fy, h_out, water_z)

        return h_out.reshape(shape), water_z.reshape(shape)

    # Chunked so the (points x candidates) temporaries stay within a few tens
    # of megabytes however many points arrive at once.
    _CHUNK = 1 << 21

    def _carve_rivers(self, sel, fx, fy, flat_cell, h_out, water_z, fp, k):
        step = max(1, self._CHUNK // k)
        fp_is_array = np.ndim(fp) > 0
        for lo in range(0, sel.size, step):
            idx = sel[lo:lo + step]
            cand = self._table[flat_cell[idx], :k]          # (m, k)
            qx = fx[idx, None]
            qy = fy[idx, None]
            ax = self._ax[cand]
            ay = self._ay[cand]
            dx = self._dx[cand]
            dy = self._dy[cand]
            t = ((qx - ax) * dx + (qy - ay) * dy) * self._inv_len2[cand]
            np.clip(t, 0.0, 1.0, out=t)
            ex = qx - (ax + t * dx)
            ey = qy - (ay + t * dy)
            d2 = ex * ex + ey * ey

            # The channel geometry always comes from the nearest segment. It
            # has to: the nearest-segment choice is continuous (two consecutive
            # segments agree at the vertex they share), so the cut it drives
            # has no seam, and anything else puts a cliff wherever the choice
            # flips.
            rows = np.arange(len(idx))
            best = np.argmin(d2, axis=1)
            seg = cand[rows, best]
            tb = t[rows, best]
            dist = np.sqrt(d2[rows, best], dtype=np.float32)

            # The water *level* is chosen separately: among channels passing
            # through effectively the same point - a confluence, geometrically
            # - the lower one wins. Most of the work of keeping confluences
            # consistent is done when the profiles are built, so the tolerance
            # here only has to cover float error in the distances; widening it
            # starts borrowing the level of a neighbouring channel that merely
            # runs close by, which shows up as a notch in the water surface.
            # The comparison is each candidate's level at this point, not its
            # lowest anywhere: a trunk segment carries on downhill past the
            # junction, so its far end is lower than the junction it is being
            # judged at. A step in the water surface where a tributary meets
            # its trunk is real, so unlike the geometry this choice may jump.
            zwc = self._zw0[cand] + t * self._dzw[cand]
            thresh = dist + np.float32(self.TIE_TOL_M)
            zw = np.where(d2 <= thresh[:, None] * thresh[:, None],
                          zwc, np.float32(np.inf)).min(axis=1)

            w_half = self._w0[seg] + tb * (self._w1[seg] - self._w0[seg])
            depth = self._d0[seg] + tb * (self._d1[seg] - self._d0[seg])
            inv_c = np.float32(1.0 / self.cell_m)
            g = self._bilinear(self._filled_m, fx[idx] * inv_c, fy[idx] * inv_c)

            # Prefilter: below a footprint-wide channel, trade depth for width
            # at roughly constant cross-section.
            f = fp[lo:lo + step] if fp_is_array else fp
            w_eff = np.maximum(w_half, np.float32(0.5) * f)
            atten = (w_half / w_eff).astype(np.float32)
            r_eff = np.minimum(w_eff * np.float32(self.VALLEY_R_FACTOR),
                               np.float32(self.max_influence_m))
            w_eff = np.minimum(w_eff, r_eff)

            # Inside the channel the noisy terrain is drawn onto the
            # hydrology's own surface: without it, sub-cell noise would put
            # bumps through the water and the bed would wander relative to a
            # water level that cannot wander. How far out that pull has to
            # reach is set by how much ground it has to move, not by the width
            # of the stream. A brook two metres across can still sit under ten
            # metres of invented relief, and blending that away over a couple
            # of channel widths cuts a slot canyon round a creek. Giving the
            # blend a grade to keep to turns the same correction into a shallow
            # valley - which is what a stream in a hillside looks like anyway.
            base = h_out[idx]
            r_pull = np.clip(np.abs(g - base) * np.float32(1.0 / self.MAX_PULL_SLOPE),
                             r_eff, np.float32(self.max_influence_m))

            hit = dist < r_pull
            if not hit.any():
                continue
            idx = idx[hit]
            dist = dist[hit]
            w_eff = w_eff[hit]
            r_eff = r_eff[hit]
            r_pull = r_pull[hit]
            depth = (depth[hit] * atten[hit]).astype(np.float32)
            g = g[hit]
            zw = zw[hit]
            base = base[hit]
            w_water = np.float32(self.WATER_WIDTH_FRAC) * w_eff

            # Cross-section: a cosine-tapered channel inside w_eff plus a
            # shallower, wider taper that carries the banks out to r_eff. Both
            # meet the surrounding ground with zero slope, so there is no cliff
            # edge and no crease where the cut ends.
            wgt = _cos2(np.minimum(dist / r_eff, np.float32(1.0)))
            cut = depth * (_cos2(np.minimum(dist / w_eff, np.float32(1.0)))
                           + np.float32(self.VALLEY_DEPTH_FRAC) * wgt)

            pull = (_cos2(dist / r_pull)
                    * (np.float32(self.PULL_STRENGTH) * atten[hit]))
            carved = base + (g - base) * pull - cut

            # Guarantee water stands in the channel whatever the noise field
            # did, by holding the bed under the waterline. The clamp is faded
            # in with the same taper rather than switched on at the waterline:
            # applying it as a hard minimum inside a radius leaves a step
            # exactly the height by which the bed there missed the water level,
            # which in rough ground is a visible ledge right at the shoreline.
            inner = dist < w_water
            if inner.any():
                taper = _cos2(dist[inner] / w_water[inner])
                floor = zw[inner] - np.float32(self.MIN_WATER_DEPTH_M) * taper
                c = carved[inner]
                carved[inner] = c + (np.minimum(c, floor) - c) * taper

            h_out[idx] = carved
            # Wet exactly where the carved ground ends up under the water
            # surface. Under a wide footprint the channel is shallow but the
            # clamp above still bites at its core, so a distant river keeps a
            # footprint-wide ribbon of water instead of flickering out.
            # Only inside the channel's own reach: the pull can extend much
            # further, and a dip in the terrain out there is a hollow in the
            # valley side, not part of the river.
            wet = (carved < zw) & (dist < r_eff)
            if wet.any():
                widx = idx[wet]
                water_z[widx] = np.maximum(water_z[widx], zw[wet])

    def _carve_lakes(self, sel, fx, fy, h_out, water_z):
        cx = fx[sel] / np.float32(self.cell_m)
        cy = fy[sel] / np.float32(self.cell_m)
        sd = self._bilinear(self._lake_sd, cx, cy) * np.float32(self.cell_m)

        # Nearest-cell, not bilinear: the level must be piecewise constant or
        # the plane would tilt, and a tilted lake reads as wrong instantly.
        ii = np.clip((cx - CELL_CENTRE + 0.5).astype(np.int32), 0, self.gw - 1)
        jj = np.clip((cy - CELL_CENTRE + 0.5).astype(np.int32), 0, self.gh - 1)
        level = self._lake_level_m[jj, ii]

        in_lake = self._lake_mask[jj, ii]
        blend = np.float32(self.lake_shore_m)
        s = sd / blend
        inside = (s < 0.0) & in_lake

        h_sel = h_out[sel]
        target = h_sel.copy()

        # Outside, and in the corners of a lake cell the signed distance puts
        # on the land side: fall from the water line to the untouched ground
        # over one blend width, so the shore shelves instead of stepping.
        band = ~inside
        if band.any():
            k = _smoothstep(np.clip(s[band], 0.0, 1.0))
            target[band] = level[band] * (1.0 - k) + h_sel[band] * k

        # Inside: dive from the water line onto the simulation's own
        # bathymetry, with a floor so even a barely-filled hollow holds water.
        if inside.any():
            a = _smoothstep(np.clip(-s[inside], 0.0, 1.0))
            bed = np.minimum(self._bilinear(self._lake_bed_m,
                                            cx[inside], cy[inside]),
                             level[inside] - np.float32(self.LAKE_MIN_DEPTH_M))
            target[inside] = level[inside] + (bed - level[inside]) * a

        # A lake excavates its basin; it never builds land. Taking the lower of
        # the two keeps a channel the river pass already cut - most pointedly
        # the outlet, which by definition runs below the lake it drains - from
        # being filled back in by the shore blend.
        out = np.minimum(h_sel, target)
        h_out[sel] = out

        # Standing water only on cells the simulation actually called lake.
        # The signed distance is interpolated, so it dips below zero a little
        # way into the land around a corner; flooding on that alone would put
        # the lake's level over the outlet stream running away downhill, which
        # reads as a river flowing uphill out of the lake. Where the lake does
        # hold, it is authoritative: an inflowing river is drowned by it, not
        # laid on top of it.
        wet = in_lake & (out < level)
        if wet.any():
            water_z[sel[wet]] = level[wet]
