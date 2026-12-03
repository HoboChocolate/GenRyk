"""Draws the map into the viewport.

Resampling the visible area at screen resolution is what makes zooming in look
smooth, but it costs far too much to do on every frame of a drag. So the view
keeps three pictures:

* a cheap one at one pixel per cell, always available;
* a detailed one, rebuilt a moment after the camera stops moving;
* a composite of whichever of those apply plus the rivers, so a still frame is
  a single blit rather than a rescale of several million pixels.

The detail picture is rendered within a pixel budget that tunes itself to how
fast the machine actually is, then scaled to the area it covers. On a large
display that trades a little sharpness for a pause short enough to not feel
like a freeze.
"""

import time

import numpy as np
import pygame

from ..render import palette as P
from ..render import renderer

DETAIL_DELAY = 0.09         # seconds of stillness before upgrading the picture
DETAIL_MIN_ZOOM = 1.2       # below this, one pixel per cell is already enough
DETAIL_MARGIN = 0.10        # render a little beyond the view so small pans hold
DETAIL_TARGET_MS = 180.0    # how long a rebuild is allowed to take
DETAIL_MIN_PIXELS = 350_000
DETAIL_MAX_PIXELS = 6_000_000
POLYLINE_ZOOM = 3.0         # below this, rivers draw as whole paths
SCALED_BASE_MAX_PIXELS = 6_000_000   # cap on the pre-scaled copy of the world


def _surface_from(rgb):
    return pygame.surfarray.make_surface(np.ascontiguousarray(rgb.transpose(1, 0, 2)))


class MapView:
    def __init__(self, app):
        self.app = app
        self.base = None
        self.detail = None
        self.detail_world = None
        self.detail_zoom = None
        self.detail_layer = None
        self.detail_version = 0
        self.moved_at = 0.0
        self.last_detail_ms = 0.0
        self.pixel_budget = 1_200_000
        self._composite = None
        self._composite_key = None
        self._scaled_base = None
        self._scaled_key = None

    # ----------------------------------------------------------- lifecycle
    def invalidate(self):
        """The world or the layer changed; throw everything away."""
        self.base = None
        self.detail = None
        self.detail_world = None
        self._composite_key = None
        self._scaled_base = None
        self._scaled_key = None

    def camera_moved(self):
        self.moved_at = time.time()

    # ------------------------------------------------------------ pictures
    def _ensure_base(self):
        if self.base is None and self.app.world is not None:
            rgb = renderer.render_layer(self.app.world, self.app.layer,
                                        shaded=self.app.shaded)
            self.base = _surface_from(rgb)
        return self.base

    def _detail_covers(self, camera):
        if self.detail is None or self.detail_zoom != camera.zoom:
            return False
        if self.detail_layer != self._detail_key():
            return False
        x0, y0, x1, y1 = self.detail_world
        return (x0 <= camera.off_x and y0 <= camera.off_y
                and x1 >= camera.off_x + camera.view.w / camera.zoom
                and y1 >= camera.off_y + camera.view.h / camera.zoom)

    def _detail_key(self):
        return (self.app.layer, self.app.shaded, self.app.show_detail)

    def _note_build_cost(self, pixels, elapsed_ms):
        """Aim the next rebuild at DETAIL_TARGET_MS on whatever machine this is."""
        self.last_detail_ms = elapsed_ms
        if elapsed_ms <= 1.0:
            return
        affordable = pixels * (DETAIL_TARGET_MS / elapsed_ms)
        blended = self.pixel_budget * 0.5 + affordable * 0.5
        self.pixel_budget = int(min(max(blended, DETAIL_MIN_PIXELS),
                                    DETAIL_MAX_PIXELS))

    def _build_detail(self, camera):
        world = self.app.world
        view_w = camera.view.w / camera.zoom
        view_h = camera.view.h / camera.zoom

        x0 = camera.off_x - view_w * DETAIL_MARGIN
        y0 = camera.off_y - view_h * DETAIL_MARGIN
        span_x = view_w * (1.0 + 2.0 * DETAIL_MARGIN)
        span_y = view_h * (1.0 + 2.0 * DETAIL_MARGIN)

        # The size this picture has to end up, in screen pixels.
        full_w = max(2, int(round(span_x * camera.zoom)))
        full_h = max(2, int(round(span_y * camera.zoom)))

        # The size it is worth rendering at. Anything coarser gets scaled up to
        # full size on the way out - never blitted small, which would leave the
        # map shrunken and out of step with everything drawn over it.
        out_w, out_h = full_w, full_h
        if out_w * out_h > self.pixel_budget:
            shrink = (self.pixel_budget / float(out_w * out_h)) ** 0.5
            out_w = max(2, int(out_w * shrink))
            out_h = max(2, int(out_h * shrink))

        started = time.perf_counter()
        rgb = renderer.render_region(world, x0, y0, x0 + span_x, y0 + span_y,
                                     out_w, out_h, layer=self.app.layer,
                                     shaded=self.app.shaded,
                                     detail=self.app.show_detail)
        surface = _surface_from(rgb)
        if (out_w, out_h) != (full_w, full_h):
            surface = pygame.transform.smoothscale(surface, (full_w, full_h))
        self._note_build_cost(out_w * out_h,
                              (time.perf_counter() - started) * 1000.0)

        self.detail = surface
        self.detail_world = (x0, y0, x0 + span_x, y0 + span_y)
        self.detail_zoom = camera.zoom
        self.detail_layer = self._detail_key()
        self.detail_version += 1

    def _whole_world_scaled(self, camera, base):
        """The entire world pre-scaled to the current zoom, if that is affordable.

        Worth it zoomed out, where the alternative is rescaling millions of
        pixels on every frame of a drag. Zoomed in the full world would be
        enormous, so there we fall back to scaling just what shows.
        """
        full_w = int(round(camera.world_w * camera.zoom))
        full_h = int(round(camera.world_h * camera.zoom))
        if full_w < 1 or full_h < 1:
            return None
        if full_w * full_h > SCALED_BASE_MAX_PIXELS:
            return None
        key = (camera.zoom, full_w, full_h, id(base))
        if key != self._scaled_key:
            self._scaled_base = pygame.transform.scale(base, (full_w, full_h))
            self._scaled_key = key
        return self._scaled_base

    # ------------------------------------------------------------- drawing
    def _paint(self, target, camera, origin):
        """Draw ocean, map and rivers into ``target``, offset by ``origin``."""
        ox, oy = origin

        def to_screen(wx, wy):
            sx, sy = camera.world_to_screen(wx, wy)
            return (sx - ox, sy - oy)

        target.fill(P.OPEN_WATER)

        base = self._ensure_base()
        if base is not None:
            whole = self._whole_world_scaled(camera, base)
            if whole is not None:
                # One pre-scaled copy of the world; blitting it is clipped to
                # the target, so panning costs a blit instead of a rescale.
                sx, sy = to_screen(0.0, 0.0)
                target.blit(whole, (int(round(sx)), int(round(sy))))
            else:
                src = camera.visible_source_rect()
                if src is not None:
                    sub = base.subsurface(src)
                    dw = max(1, int(round(src.w * camera.zoom)))
                    dh = max(1, int(round(src.h * camera.zoom)))
                    sx, sy = to_screen(src.x, src.y)
                    target.blit(pygame.transform.scale(sub, (dw, dh)),
                                (int(round(sx)), int(round(sy))))

        if self.detail is not None and self.detail_zoom == camera.zoom \
                and self.detail_layer == self._detail_key():
            x0, y0, _, _ = self.detail_world
            sx, sy = to_screen(x0, y0)
            target.blit(self.detail, (int(round(sx)), int(round(sy))))

        if self.app.show_rivers:
            draw_rivers(target, self.app.world, to_screen, camera.zoom,
                        clip=target.get_rect())

    def draw(self, screen, camera):
        view = camera.view
        if self.app.world is None:
            return

        still = time.time() - self.moved_at
        if camera.zoom >= DETAIL_MIN_ZOOM:
            if not self._detail_covers(camera) and still >= DETAIL_DELAY:
                self._build_detail(camera)
                self._composite_key = None
        elif self.detail is not None:
            self.detail = None
            self.detail_world = None
            self._composite_key = None

        key = (round(camera.off_x, 3), round(camera.off_y, 3), camera.zoom,
               view.w, view.h, self.app.layer, self.app.shaded,
               self.app.show_rivers, self.app.show_detail,
               self.detail_version, id(self.base))
        if key != self._composite_key or self._composite is None:
            if self._composite is None or self._composite.get_size() != view.size:
                self._composite = pygame.Surface(view.size).convert()
            self._paint(self._composite, camera, view.topleft)
            self._composite_key = key

        screen.blit(self._composite, view.topleft)


def draw_rivers(target, world, to_screen, scale, clip=None):
    """Paint the traced river network, widening downstream."""
    if world is None:
        return
    water = world.water
    segments = water.get("river_segments")
    if segments is None or len(segments) == 0:
        return

    colour = P.RIVER_COLOUR
    sx0, sy0 = to_screen(0.0, 0.0)

    # Zoomed out, successive points on a path land on the same pixel, so drawing
    # segment by segment leaves rivers looking like dotted lines. Draw each path
    # in one go instead; the width variation along it is invisible at this size.
    if scale < POLYLINE_ZOOM:
        paths = water.get("river_paths") or []
        for path in paths:
            pts = [(int(round(sx0 + px * scale)), int(round(sy0 + py * scale)))
                   for px, py, _ in path]
            if clip is not None:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                if (max(xs) < clip.left - 8 or min(xs) > clip.right + 8
                        or max(ys) < clip.top - 8 or min(ys) > clip.bottom + 8):
                    continue
            width = int(np.clip(round(scale * (0.16 + 0.62 * float(path[-1, 2]))),
                                1, 48))
            if len(pts) >= 2:
                pygame.draw.lines(target, colour, False, pts, width)
        return

    xs0 = sx0 + segments[:, 0] * scale
    ys0 = sy0 + segments[:, 1] * scale
    xs1 = sx0 + segments[:, 2] * scale
    ys1 = sy0 + segments[:, 3] * scale
    strength = segments[:, 4]

    if clip is not None:
        pad = 32
        keep = (
            (np.maximum(xs0, xs1) >= clip.left - pad)
            & (np.minimum(xs0, xs1) <= clip.right + pad)
            & (np.maximum(ys0, ys1) >= clip.top - pad)
            & (np.minimum(ys0, ys1) <= clip.bottom + pad)
        )
        if not keep.any():
            return
        xs0, ys0, xs1, ys1 = xs0[keep], ys0[keep], xs1[keep], ys1[keep]
        strength = strength[keep]

    widths = np.clip(np.rint(scale * (0.16 + 0.62 * strength)), 1, 48).astype(int)
    line = pygame.draw.line
    circle = pygame.draw.circle
    for x0, y0, x1, y1, width in zip(xs0.tolist(), ys0.tolist(), xs1.tolist(),
                                     ys1.tolist(), widths.tolist()):
        p0 = (int(round(x0)), int(round(y0)))
        p1 = (int(round(x1)), int(round(y1)))
        line(target, colour, p0, p1, width)
        if width >= 2:
            # Round off the joints, otherwise thick rivers show notches at
            # every bend where two square-ended segments meet.
            radius = width // 2
            circle(target, colour, p0, radius)
            circle(target, colour, p1, radius)
