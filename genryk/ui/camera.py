"""Pan / zoom transform between world cells and screen pixels."""

import pygame


class Camera:
    MIN_ZOOM = 0.4
    MAX_ZOOM = 128.0

    def __init__(self, view, world_w, world_h, on_change=None):
        self.view = pygame.Rect(view)
        self.world_w = world_w
        self.world_h = world_h
        self.zoom = 1.0
        self.off_x = 0.0
        self.off_y = 0.0
        self.on_change = on_change
        self.fit()

    def _changed(self):
        if self.on_change:
            self.on_change()

    def resize(self, view, world_w=None, world_h=None):
        self.view = pygame.Rect(view)
        if world_w:
            self.world_w = world_w
        if world_h:
            self.world_h = world_h
        self.clamp()
        self._changed()

    def fit(self):
        """Zoom so the whole continent is visible, with a little margin."""
        zx = self.view.w / max(self.world_w, 1)
        zy = self.view.h / max(self.world_h, 1)
        self.zoom = max(min(zx, zy) * 0.98, self.MIN_ZOOM)
        self.off_x = (self.world_w - self.view.w / self.zoom) / 2.0
        self.off_y = (self.world_h - self.view.h / self.zoom) / 2.0
        self._changed()

    def world_to_screen(self, wx, wy):
        return (self.view.x + (wx - self.off_x) * self.zoom,
                self.view.y + (wy - self.off_y) * self.zoom)

    def screen_to_world(self, sx, sy):
        return (self.off_x + (sx - self.view.x) / self.zoom,
                self.off_y + (sy - self.view.y) / self.zoom)

    def pan_pixels(self, dx, dy):
        self.off_x -= dx / self.zoom
        self.off_y -= dy / self.zoom
        self.clamp()
        self._changed()

    def zoom_at(self, screen_pos, factor):
        wx, wy = self.screen_to_world(*screen_pos)
        self.zoom = max(self.MIN_ZOOM, min(self.MAX_ZOOM, self.zoom * factor))
        # Keep the cell under the cursor pinned in place.
        self.off_x = wx - (screen_pos[0] - self.view.x) / self.zoom
        self.off_y = wy - (screen_pos[1] - self.view.y) / self.zoom
        self.clamp()
        self._changed()

    def clamp(self):
        """Keep at least part of the world on screen."""
        vis_w = self.view.w / self.zoom
        vis_h = self.view.h / self.zoom
        margin_x = max(vis_w * 0.5, 8)
        margin_y = max(vis_h * 0.5, 8)
        self.off_x = max(-margin_x, min(self.world_w - vis_w + margin_x, self.off_x))
        self.off_y = max(-margin_y, min(self.world_h - vis_h + margin_y, self.off_y))
        if vis_w > self.world_w + margin_x * 2:
            self.off_x = (self.world_w - vis_w) / 2.0
        if vis_h > self.world_h + margin_y * 2:
            self.off_y = (self.world_h - vis_h) / 2.0

    def visible_source_rect(self):
        """Integer world-cell rect covering the view, clipped to the world."""
        import math
        x0 = max(0, int(math.floor(self.off_x)))
        y0 = max(0, int(math.floor(self.off_y)))
        x1 = min(self.world_w, int(math.ceil(self.off_x + self.view.w / self.zoom)) + 1)
        y1 = min(self.world_h, int(math.ceil(self.off_y + self.view.h / self.zoom)) + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        return pygame.Rect(x0, y0, x1 - x0, y1 - y0)
