"""Draws the map into the viewport.

Rendering the visible area at screen resolution costs around a tenth of a
second, which is far too slow to do on every frame of a drag. So the view keeps
two pictures: a cheap one at one pixel per cell that is always available, and a
detailed one that is rebuilt a moment after the camera stops moving. Panning
shows the cheap picture (plus whatever of the detailed one still lines up), and
the crisp version arrives as soon as you let go.
"""

import time

import numpy as np
import pygame

from ..render import palette as P
from ..render import renderer

DETAIL_DELAY = 0.09      # seconds of stillness before upgrading the picture
DETAIL_MIN_ZOOM = 1.2    # below this, one pixel per cell is already enough
DETAIL_MARGIN = 0.10     # render a little beyond the view so small pans hold
MAX_DETAIL_PIXELS = 4_200_000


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
        self.moved_at = 0.0
        self.last_detail_ms = 0.0

    # ----------------------------------------------------------- lifecycle
    def invalidate(self):
        """The world or the layer changed; throw everything away."""
        self.base = None
        self.detail = None
        self.detail_world = None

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
        if self.detail_layer != (self.app.layer, self.app.shaded):
            return False
        x0, y0, x1, y1 = self.detail_world
        view_w = camera.view.w / camera.zoom
        view_h = camera.view.h / camera.zoom
        return (x0 <= camera.off_x and y0 <= camera.off_y
                and x1 >= camera.off_x + view_w and y1 >= camera.off_y + view_h)

    def _build_detail(self, camera):
        world = self.app.world
        view_w = camera.view.w / camera.zoom
        view_h = camera.view.h / camera.zoom

        x0 = camera.off_x - view_w * DETAIL_MARGIN
        y0 = camera.off_y - view_h * DETAIL_MARGIN
        span_x = view_w * (1.0 + 2.0 * DETAIL_MARGIN)
        span_y = view_h * (1.0 + 2.0 * DETAIL_MARGIN)

        out_w = int(round(span_x * camera.zoom))
        out_h = int(round(span_y * camera.zoom))
        if out_w < 2 or out_h < 2:
            return
        if out_w * out_h > MAX_DETAIL_PIXELS:
            shrink = (MAX_DETAIL_PIXELS / (out_w * out_h)) ** 0.5
            out_w = max(2, int(out_w * shrink))
            out_h = max(2, int(out_h * shrink))

        started = time.perf_counter()
        rgb = renderer.render_region(world, x0, y0, x0 + span_x, y0 + span_y,
                                     out_w, out_h, layer=self.app.layer,
                                     shaded=self.app.shaded)
        self.last_detail_ms = (time.perf_counter() - started) * 1000.0
        self.detail = _surface_from(rgb)
        self.detail_world = (x0, y0, x0 + span_x, y0 + span_y)
        self.detail_zoom = camera.zoom
        self.detail_layer = (self.app.layer, self.app.shaded)

    # ------------------------------------------------------------- drawing
    def draw(self, screen, camera):
        view = camera.view
        world = self.app.world
        if world is None:
            return

        # An endless ocean behind the map, in exactly the colour of the deep
        # water at its edge, so no backdrop shows around the coastline.
        pygame.draw.rect(screen, P.OPEN_WATER, view)

        base = self._ensure_base()
        if base is not None:
            src = camera.visible_source_rect()
            if src is not None:
                sub = base.subsurface(src)
                dw = max(1, int(round(src.w * camera.zoom)))
                dh = max(1, int(round(src.h * camera.zoom)))
                sx, sy = camera.world_to_screen(src.x, src.y)
                screen.blit(pygame.transform.scale(sub, (dw, dh)),
                            (int(round(sx)), int(round(sy))))

        still = time.time() - self.moved_at
        if camera.zoom >= DETAIL_MIN_ZOOM:
            if not self._detail_covers(camera) and still >= DETAIL_DELAY:
                self._build_detail(camera)
        elif self.detail is not None:
            self.detail = None
            self.detail_world = None

        if self.detail is not None and self.detail_zoom == camera.zoom \
                and self.detail_layer == (self.app.layer, self.app.shaded):
            x0, y0, _, _ = self.detail_world
            sx, sy = camera.world_to_screen(x0, y0)
            screen.blit(self.detail, (int(round(sx)), int(round(sy))))

        if self.app.show_rivers:
            draw_rivers(screen, world, camera.world_to_screen, camera.zoom,
                        clip=view)


def draw_rivers(target, world, to_screen, scale, clip=None):
    """Paint the traced river network, widening downstream."""
    segments = world.water.get("river_segments")
    if segments is None or len(segments) == 0:
        return

    sx0, sy0 = to_screen(0.0, 0.0)
    xs0 = sx0 + segments[:, 0] * scale
    ys0 = sy0 + segments[:, 1] * scale
    xs1 = sx0 + segments[:, 2] * scale
    ys1 = sy0 + segments[:, 3] * scale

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
        strength = segments[keep, 4]
    else:
        strength = segments[:, 4]

    widths = np.clip(np.rint(scale * (0.16 + 0.62 * strength)), 1, 48).astype(int)
    colour = P.RIVER_COLOUR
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
