"""Builds the control panel. Kept apart from the app so controls are easy to add."""

import pygame

from .. import units as U
from ..config import SIZE_PRESETS
from ..render import renderer
from ..render import palette as P
from .widgets import (Heading, RadioList, SegmentedControl, Slider, Spacer,
                      TextBox, Toggle, Widget, draw_text)

PAD = 14
GAP = 7


class ScaleNote(Widget):
    """A quiet, read-only pair of lines giving the world's scale.

    Everything else in the app now talks in kilometres and metres, and this is
    where those numbers come from: how wide one cell is, and how far across the
    whole map that makes it. Reads the live params, so changing the size preset
    updates it at once - like the other controls here, it shows what the next
    world will be, not what the last one was.
    """

    ROW = 18
    height = ROW * 2 + 4

    def __init__(self, app):
        super().__init__("Scale")
        self.app = app

    def _rows(self):
        p = self.app.params
        across = U.cells_to_km(p.width(), p)
        down = U.cells_to_km(p.height(), p)
        return [
            ("One cell", U.format_distance(U.cell_m(p) / 1000.0)),
            ("Map", f"{U.format_distance(across)}  \u00d7  "
                    f"{U.format_distance(down)}"),
        ]

    def draw(self, surf, fonts, mouse):
        for i, (label, value) in enumerate(self._rows()):
            y = self.rect.y + 2 + i * self.ROW
            draw_text(surf, fonts.small, label, (self.rect.x, y), P.UI_TEXT_DIM)
            draw_text(surf, fonts.small, value, (self.rect.right, y),
                      P.UI_TEXT_DIM, right=True)


def build(app):
    """Return the ordered widget list for the sidebar."""
    p = app.params

    def setter(name):
        def _set(value):
            setattr(app.params, name, float(value))
            app.mark_dirty()
        return _set

    def getter(name):
        return lambda: getattr(app.params, name)

    layer_hints = {name: str(i + 1) for i, name in enumerate(renderer.LAYERS)}

    widgets = [
        Heading("World"),
        TextBox("Seed", lambda: app.params.seed, app.set_seed, numeric=True),
        SegmentedControl("Size", list(SIZE_PRESETS.keys()),
                         lambda: app.params.size, app.set_size),
        ScaleNote(app),
        Spacer(4),

        Heading("Land"),
        Slider("Sea level", getter("sea_level"), setter("sea_level"), 0.10, 0.70),
        Slider("Continent size", getter("continent_size"), setter("continent_size"), 0.30, 1.00),
        Slider("Roughness", getter("roughness"), setter("roughness")),
        Slider("Mountains", getter("mountain_strength"), setter("mountain_strength")),
        Slider("Islands", getter("island_chance"), setter("island_chance")),
        Spacer(4),

        Heading("Climate"),
        Slider("Temperature", getter("world_temp"), setter("world_temp")),
        Slider("Rainfall", getter("rainfall"), setter("rainfall")),
        Spacer(4),

        Heading("Water"),
        Slider("Rivers", getter("river_density"), setter("river_density")),
        Slider("Lakes", getter("lake_amount"), setter("lake_amount")),
        Spacer(4),

        Heading("Layer"),
        RadioList("Layer", list(renderer.LAYERS), lambda: app.layer,
                  app.set_layer, labeller=lambda v: renderer.LAYER_LABELS[v],
                  hints=layer_hints),
        Spacer(6),

        Heading("Overlays"),
        Toggle("Rivers", lambda: app.show_rivers, app.set_show_rivers),
        Toggle("Shaded relief", lambda: app.shaded, app.set_shaded),
        Toggle("Fine detail", lambda: app.show_detail, app.set_show_detail),
        Toggle("Grid", lambda: app.show_grid, app.set_show_grid),
        Toggle("Annotations", lambda: app.show_annotations, app.set_show_annotations),
    ]
    return widgets


class Sidebar:
    def __init__(self, app, rect):
        self.app = app
        self.rect = pygame.Rect(rect)
        self.widgets = build(app)
        self._canvas = None   # scratch surface, rebuilt only on resize
        self.scroll = 0.0
        self.content_h = 0
        self._layout()

    def _layout(self):
        y = PAD
        width = self.rect.w - PAD * 2
        for w in self.widgets:
            y += w.layout(PAD, y, width) + GAP
        self.content_h = y + PAD

    def resize(self, rect):
        self.rect = pygame.Rect(rect)
        self._layout()
        self.clamp_scroll()

    def clamp_scroll(self):
        limit = max(0, self.content_h - self.rect.h)
        self.scroll = max(0.0, min(float(limit), self.scroll))

    def local_mouse(self, mouse):
        return (mouse[0] - self.rect.x, mouse[1] - self.rect.y + int(self.scroll))

    def handle(self, event, mouse):
        """Returns True if the sidebar consumed the event."""
        over = self.rect.collidepoint(mouse)
        if event.type == pygame.MOUSEWHEEL and over:
            self.scroll -= event.y * 48
            self.clamp_scroll()
            return True

        local = self.local_mouse(mouse)
        consumed = False
        for w in self.widgets:
            if w.handle(event, local):
                consumed = True
                break
        if event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP) and over:
            consumed = True
        return consumed

    def active_textbox(self):
        for w in self.widgets:
            if isinstance(w, TextBox) and w.active:
                return w
        return None

    def draw(self, screen, fonts, mouse):
        pygame.draw.rect(screen, P.UI_PANEL, self.rect)
        pygame.draw.line(screen, P.UI_LINE, (self.rect.right - 1, self.rect.y),
                         (self.rect.right - 1, self.rect.bottom), 1)

        # Reuse one scratch surface. The contents change every frame (hover
        # states), but the allocation does not have to: a fresh full-height
        # Surface per frame was the largest per-frame allocation in the UI.
        size = (self.rect.w, max(self.content_h, self.rect.h))
        if self._canvas is None or self._canvas.get_size() != size:
            self._canvas = pygame.Surface(size)
        canvas = self._canvas
        canvas.fill(P.UI_PANEL)
        local = self.local_mouse(mouse)
        for w in self.widgets:
            w.draw(canvas, fonts, local)

        screen.blit(canvas, self.rect, pygame.Rect(0, int(self.scroll),
                                                   self.rect.w, self.rect.h))

        if self.content_h > self.rect.h:
            track_h = self.rect.h
            frac = self.rect.h / self.content_h
            bar_h = max(30, int(track_h * frac))
            limit = max(1, self.content_h - self.rect.h)
            bar_y = self.rect.y + int((track_h - bar_h) * (self.scroll / limit))
            pygame.draw.rect(screen, P.UI_LINE_HI,
                             pygame.Rect(self.rect.right - 5, bar_y, 3, bar_h),
                             border_radius=2)
