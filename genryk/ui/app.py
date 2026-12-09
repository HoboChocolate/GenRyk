"""Application shell: window, main loop, tools and file I/O."""

import json
import os
import random
import time

import numpy as np
import pygame

from .. import config
from ..config import Annotations, GenParams
from ..countries import Country
from ..generation.world import generate
from ..render import palette as P
from ..render import renderer
from . import toolbar as tb
from .camera import Camera
from .country_panel import CountryPanel
from .mapview import MapView, draw_rivers
from .sidebar import Sidebar
from .toolbar import Toolbar
from .widgets import Fonts, draw_text

STATUS_H = 26

HELP_LINES = [
    ("Drag / arrow keys", "pan the map"),
    ("Mouse wheel", "zoom at the cursor"),
    ("F", "fit the continent to the window"),
    ("F11", "full screen on or off"),
    ("G", "regenerate with a new seed"),
    ("R", "regenerate with the current settings"),
    ("1 - 5", "switch layer"),
    ("P / B / L", "pan, country or label tool"),
    ("Country tool", "click round a region, Enter to close it, Backspace undoes a point"),
    ("Click a country", "open it again to rename or read its facts"),
    ("Label tool", "click, type the name, Enter to place"),
    ("Ctrl+S / Ctrl+O", "save or load a map"),
    ("Ctrl+E", "export a PNG"),
    ("H", "show or hide this help"),
]


class App:
    def __init__(self, params=None):
        pygame.display.init()
        pygame.font.init()

        # Ask the desktop how much room there is before making the
        # window, so it never opens larger than the screen.
        config.fit_to_screen()

        self.screen = pygame.display.set_mode(
            (config.WINDOW_W, config.WINDOW_H), pygame.RESIZABLE)
        pygame.display.set_caption(config.APP_TITLE)
        self.fonts = Fonts()
        self.clock = pygame.time.Clock()

        self.params = params or GenParams()
        self.annotations = Annotations()
        self.layer = "biomes"
        self.show_rivers = True
        self.shaded = True
        self.show_detail = True
        self.show_grid = False
        self.show_annotations = True
        self.mode = "pan"
        self.show_help = False
        self.fullscreen = False
        self._windowed_size = (config.WINDOW_W, config.WINDOW_H)

        self.world = None
        self.needs_regen = False
        self.status = "Ready."
        self.toast = ""
        self.toast_until = 0.0

        self.current_border = None
        self.pending_label = None
        self.country_panel = None
        self._wash = None
        self._wash_dirty = None
        self.history = []
        self.border_colour_index = 0
        self.dragging = False
        self.drag_from = None
        self.drag_moved = False

        self.view = MapView(self)
        self.camera = Camera(self._view_rect(), self.params.width(),
                             self.params.height(),
                             on_change=self.view.camera_moved)
        self.toolbar = Toolbar(self, self._toolbar_rect())
        self.sidebar = Sidebar(self, self._sidebar_rect())
        self._relayout()

        self.regenerate()

    # ---------------------------------------------------------------- layout
    def _toolbar_rect(self):
        w, _ = self.screen.get_size()
        return pygame.Rect(0, 0, w, tb.HEIGHT)

    def _sidebar_rect(self):
        _, h = self.screen.get_size()
        return pygame.Rect(0, tb.HEIGHT, config.SIDEBAR_W,
                           max(h - tb.HEIGHT - STATUS_H, 1))

    def _view_rect(self):
        w, h = self.screen.get_size()
        return pygame.Rect(config.SIDEBAR_W, tb.HEIGHT,
                           max(w - config.SIDEBAR_W, 1),
                           max(h - tb.HEIGHT - STATUS_H, 1))

    def _relayout(self):
        self.toolbar.rect = self._toolbar_rect()
        self.toolbar.layout(self.fonts)
        self.sidebar.resize(self._sidebar_rect())
        self.camera.resize(self._view_rect())

    def _on_resize(self, size):
        # While full screen the window manager owns the size. Re-setting the
        # mode here would quietly drop back out of it.
        if not self.fullscreen:
            self.screen = pygame.display.set_mode(
                (max(size[0], config.MIN_WINDOW_W),
                 max(size[1], config.MIN_WINDOW_H)), pygame.RESIZABLE)
        self._relayout()

    def toggle_fullscreen(self):
        if self.fullscreen:
            size = self._windowed_size
            self.screen = pygame.display.set_mode(size, pygame.RESIZABLE)
            self.fullscreen = False
        else:
            self._windowed_size = self.screen.get_size()
            # (0, 0) asks SDL for the current desktop resolution.
            self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
            self.fullscreen = True
        self._relayout()
        self.notify("Full screen - F11 or Esc to leave" if self.fullscreen
                    else "Windowed")

    def fit_view(self):
        self.camera.fit()

    def toggle_help(self):
        self.show_help = not self.show_help

    # ------------------------------------------------------------ generation
    def mark_dirty(self):
        """A parameter changed; the map is stale until regenerated."""
        self.needs_regen = True

    def set_seed(self, value):
        self.params.seed = int(value)
        self.regenerate()

    def randomise_seed(self):
        self.params.seed = random.randrange(1, 10_000_000)
        self.regenerate()

    def set_size(self, value):
        if value != self.params.size:
            self.params.size = value
            self.regenerate(refit=True)

    def set_layer(self, value):
        self.layer = value
        self.invalidate_surface()

    def set_show_rivers(self, value):
        # Rivers are drawn over the top of the map, so nothing needs redrawing.
        self.show_rivers = bool(value)

    def set_shaded(self, value):
        self.shaded = bool(value)
        self.invalidate_surface()

    def set_show_detail(self, value):
        self.show_detail = bool(value)
        self.invalidate_surface()

    def set_show_grid(self, value):
        self.show_grid = bool(value)

    def set_show_annotations(self, value):
        self.show_annotations = bool(value)

    def set_mode(self, value):
        self.mode = value
        if value != "country":
            self.current_border = None
        if value != "label":
            self.pending_label = None

    def invalidate_surface(self):
        self.view.invalidate()

    def regenerate(self, refit=False):
        self._draw_busy("Generating world...")
        start = time.perf_counter()
        self.world = generate(self.params)
        elapsed = time.perf_counter() - start

        first = self.view.base is None
        self.camera.resize(self._view_rect(), self.world.width, self.world.height)
        if refit or first:
            self.camera.fit()
        self.invalidate_surface()
        self.needs_regen = False

        self.refresh_countries()

        stats = self.world.stats
        self.status = (
            f"seed {self.params.seed}  |  {self.world.width}x{self.world.height}"
            f"  |  land {stats['land_fraction'] * 100:.0f}%"
            f"  |  {stats['river_cells']} river cells"
            f"  |  generated in {elapsed:.2f}s"
        )

    # ----------------------------------------------------------- annotations
    def _next_border_colour(self):
        colour = P.BORDER_COLOURS[self.border_colour_index % len(P.BORDER_COLOURS)]
        self.border_colour_index += 1
        return colour

    def finish_border(self):
        """Close the outline being drawn. Three points or more make a country."""
        if not self.current_border:
            return
        points = self.current_border["points"]
        if len(points) >= 3:
            country = Country(points=list(points),
                              colour=self.current_border["color"])
            self.annotations.countries.append(country)
            self.history.append("country")
            self.current_border = None
            self.open_country(country, is_new=True)
            return
        if len(points) == 2:
            self.current_border["closed"] = False
            self.annotations.borders.append(self.current_border)
            self.history.append("border")
            self.notify("Line placed")
        self.current_border = None

    # ------------------------------------------------------------- countries
    def open_country(self, country, is_new=False):
        if self.world is None:
            return
        self.pending_label = None
        self.country_panel = CountryPanel(self, country, self.world, is_new=is_new)

    def commit_country(self, country, is_new):
        self.notify(f"{country.name or 'Country'} saved")

    def refresh_countries(self):
        """Re-measure every country against the current world.

        Their outlines are fixed, but what is inside them is not: a new seed
        puts different ground under the same border, and a loaded country has
        never been measured at all, so it has nowhere to put its name yet.
        """
        if self.world is None:
            return
        from ..countries import measure
        for country in self.annotations.countries:
            try:
                country.stats = measure(country, self.world)
            except Exception:
                country.stats = {}

    def remove_country(self, country):
        if country in self.annotations.countries:
            self.annotations.countries.remove(country)
            if "country" in self.history:
                self.history.remove("country")
            self.notify("Country removed")

    def country_at(self, wx, wy):
        """The last country drawn whose outline contains this point."""
        from ..countries import polygon_mask
        for country in reversed(self.annotations.countries):
            pts = country.points
            if len(pts) < 3:
                continue
            inside = False
            n = len(pts)
            for i in range(n):
                ax, ay = pts[i]
                bx, by = pts[(i + 1) % n]
                if (ay > wy) != (by > wy):
                    if wx < (bx - ax) * (wy - ay) / (by - ay) + ax:
                        inside = not inside
            if inside:
                return country
        return None

    def commit_label(self):
        if self.pending_label and self.pending_label["text"].strip():
            self.annotations.labels.append({
                "pos": self.pending_label["pos"],
                "text": self.pending_label["text"].strip(),
                "size": 24,
            })
            self.history.append("label")
            self.notify("Label placed")
        self.pending_label = None

    def undo_annotation(self):
        if self.current_border and self.current_border["points"]:
            self.current_border["points"].pop()
            return
        if not self.history:
            self.notify("Nothing to undo")
            return
        kind = self.history.pop()
        if kind == "border" and self.annotations.borders:
            self.annotations.borders.pop()
        elif kind == "label" and self.annotations.labels:
            self.annotations.labels.pop()
        elif kind == "country" and self.annotations.countries:
            self.annotations.countries.pop()
        self.notify("Undone")

    def clear_annotations(self):
        self.annotations = Annotations()
        self.history.clear()
        self.current_border = None
        self.pending_label = None
        self.country_panel = None
        self.notify("Annotations cleared")

    # -------------------------------------------------------------- file I/O
    def _project_dir(self, name):
        base = os.path.join(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))), name)
        os.makedirs(base, exist_ok=True)
        return base

    def save_project(self):
        path = os.path.join(self._project_dir("maps"),
                            f"genryk_{self.params.seed}_{int(time.time())}.json")
        payload = {
            "version": 2,
            "params": self.params.__dict__,
            "borders": self.annotations.borders,
            "labels": self.annotations.labels,
            "countries": [c.to_dict() for c in self.annotations.countries],
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        self.notify(f"Saved {os.path.basename(path)}")

    def load_project(self):
        folder = self._project_dir("maps")
        files = sorted(
            (f for f in os.listdir(folder) if f.endswith(".json")),
            key=lambda f: os.path.getmtime(os.path.join(folder, f)),
        )
        if not files:
            self.notify("No saved maps in maps/")
            return
        path = os.path.join(folder, files[-1])
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        self.params = GenParams(**payload.get("params", {}))
        self.annotations = Annotations(
            borders=[{**b, "points": [tuple(p) for p in b["points"]],
                      "color": tuple(b["color"])} for b in payload.get("borders", [])],
            labels=[{**l, "pos": tuple(l["pos"])} for l in payload.get("labels", [])],
            countries=[Country.from_dict(c) for c in payload.get("countries", [])],
        )
        self.history = (["border"] * len(self.annotations.borders)
                        + ["label"] * len(self.annotations.labels)
                        + ["country"] * len(self.annotations.countries))
        self.sidebar = Sidebar(self, self._sidebar_rect())
        self._relayout()
        self.regenerate(refit=True)
        self.notify(f"Loaded {os.path.basename(path)}")

    def export_png(self, scale=3):
        if self.world is None:
            return
        self._draw_busy("Exporting PNG...")
        out_w = self.world.width * scale
        out_h = self.world.height * scale
        rgb = renderer.render_region(self.world, 0, 0, self.world.width,
                                     self.world.height, out_w, out_h,
                                     layer=self.layer, shaded=self.shaded,
                                     detail=self.show_detail)
        big = pygame.surfarray.make_surface(
            np.ascontiguousarray(rgb.transpose(1, 0, 2)))
        if self.show_rivers:
            draw_rivers(big, self.world,
                        lambda wx, wy: (wx * scale, wy * scale), scale)
        if self.show_annotations:
            self._draw_annotations(big, scale=scale, origin=(0, 0), world_space=True)
        path = os.path.join(self._project_dir("exports"),
                            f"genryk_{self.params.seed}.png")
        pygame.image.save(big, path)
        self.notify(f"Exported {os.path.basename(path)}")

    def notify(self, message, seconds=2.5):
        self.toast = message
        self.toast_until = time.time() + seconds

    # --------------------------------------------------------------- drawing
    def _draw_busy(self, message):
        if not pygame.display.get_init():
            return
        self.screen.fill(P.UI_BG)
        w, h = self.screen.get_size()
        draw_text(self.screen, self.fonts.title, message, (w // 2, h // 2 - 16),
                  P.UI_TEXT, centre=True)
        pygame.display.flip()

    def _draw_map(self):
        view = self._view_rect()
        if view != self.camera.view:
            self.camera.resize(view)
        self.screen.set_clip(view)
        self.view.draw(self.screen, self.camera)

        if self.show_grid:
            self._draw_grid(view)
        if self.show_annotations:
            self._draw_annotations(self.screen, scale=self.camera.zoom,
                                   origin=(view.x, view.y), world_space=False)
        self.screen.set_clip(None)
        pygame.draw.rect(self.screen, P.UI_LINE, view, 1)

    def _draw_grid(self, view):
        step = 10
        while step * self.camera.zoom < 48:
            step *= 2
        colour = (255, 255, 255, 40)
        overlay = pygame.Surface(view.size, pygame.SRCALPHA)
        x = int(self.camera.off_x // step * step)
        while True:
            sx, _ = self.camera.world_to_screen(x, 0)
            if sx > view.right:
                break
            if sx >= view.x:
                pygame.draw.line(overlay, colour, (sx - view.x, 0),
                                 (sx - view.x, view.h), 1)
            x += step
        y = int(self.camera.off_y // step * step)
        while True:
            _, sy = self.camera.world_to_screen(0, y)
            if sy > view.bottom:
                break
            if sy >= view.y:
                pygame.draw.line(overlay, colour, (0, sy - view.y),
                                 (view.w, sy - view.y), 1)
            y += step
        self.screen.blit(overlay, view.topleft)

    def _draw_annotations(self, target, scale, origin, world_space):
        def to_px(point):
            if world_space:
                return (int(point[0] * scale), int(point[1] * scale))
            sx, sy = self.camera.world_to_screen(point[0], point[1])
            return (int(round(sx)), int(round(sy)))

        # Countries first: a translucent wash so the map still reads through it,
        # then the outline, then the name at the point furthest from the edge.
        if self.annotations.countries:
            # The wash needs per-pixel alpha, and allocating a screen-sized
            # surface every frame is far too expensive, so one is kept and
            # cleared. Only the area the countries actually cover is touched.
            size = target.get_size()
            if self._wash is None or self._wash.get_size() != size:
                self._wash = pygame.Surface(size, pygame.SRCALPHA)
                self._wash_dirty = None
            if self._wash_dirty is not None:
                self._wash.fill((0, 0, 0, 0), self._wash_dirty)

            covered = None
            for country in self.annotations.countries:
                if len(country.points) < 3:
                    continue
                pts = [to_px(p) for p in country.points]
                box = pygame.draw.polygon(self._wash, (*country.colour, 46), pts)
                covered = box if covered is None else covered.union(box)
            self._wash_dirty = covered
            if covered is not None:
                target.blit(self._wash, covered.topleft, covered)

            for country in self.annotations.countries:
                if len(country.points) < 3:
                    continue
                pts = [to_px(p) for p in country.points]
                pygame.draw.lines(target, (18, 18, 22), True, pts,
                                  max(4, int(scale * 0.5)))
                pygame.draw.lines(target, country.colour, True, pts,
                                  max(2, int(scale * 0.3)))

        borders = list(self.annotations.borders)
        if self.current_border:
            borders.append(self.current_border)

        for border in borders:
            pts = [to_px(p) for p in border["points"]]
            if len(pts) >= 2:
                pygame.draw.lines(target, (20, 20, 24), border.get("closed", False),
                                  pts, max(4, int(scale * 0.5)))
                pygame.draw.lines(target, border["color"], border.get("closed", False),
                                  pts, max(2, int(scale * 0.3)))
            for pt in pts:
                pygame.draw.circle(target, border["color"], pt, max(2, int(scale * 0.4)))

        font = (pygame.font.Font(None, max(14, int(24 * (scale / 3.0))))
                if world_space else self.fonts.map_label)
        def stamp(text, pos, use_font, colour=(255, 255, 255)):
            img = use_font.render(text, True, colour)
            shadow = use_font.render(text, True, (10, 12, 18))
            rect = img.get_rect(center=pos)
            for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                target.blit(shadow, rect.move(dx, dy))
            target.blit(img, rect)

        country_font = (pygame.font.Font(None, max(18, int(30 * (scale / 3.0))))
                        if world_space else self.fonts.country_label)
        for country in self.annotations.countries:
            if not country.name or not country.label_at:
                continue
            stamp(country.name.upper(), to_px(country.label_at), country_font)

        for label in self.annotations.labels:
            stamp(label["text"], to_px(label["pos"]), font)

        if self.pending_label and not world_space:
            pos = to_px(self.pending_label["pos"])
            text = self.pending_label["text"] + "_"
            img = self.fonts.map_label.render(text, True, P.UI_TEXT)
            box = img.get_rect(midleft=(pos[0] + 10, pos[1]))
            box.inflate_ip(14, 10)
            pygame.draw.rect(target, P.UI_PANEL, box, border_radius=4)
            pygame.draw.rect(target, P.UI_ACCENT, box, 1, border_radius=4)
            target.blit(img, img.get_rect(center=box.center))
            pygame.draw.circle(target, P.UI_ACCENT, pos, 4)

    def _draw_status(self):
        w, h = self.screen.get_size()
        bar = pygame.Rect(0, h - STATUS_H, w, STATUS_H)
        pygame.draw.rect(self.screen, P.UI_PANEL_ALT, bar)
        pygame.draw.line(self.screen, P.UI_LINE, (0, bar.y), (w, bar.y), 1)

        mouse = pygame.mouse.get_pos()
        view = self._view_rect()
        text = self.status
        if self.world and view.collidepoint(mouse):
            wx, wy = self.camera.screen_to_world(*mouse)
            described = self.world.describe(int(wx), int(wy))
            if described:
                text = described
        draw_text(self.screen, self.fonts.small, text, (12, bar.y + 5))

        right = w - 12
        draw_text(self.screen, self.fonts.small, f"zoom {self.camera.zoom:.1f}x",
                  (right, bar.y + 5), P.UI_TEXT_DIM, right=True)
        right -= self.fonts.small.size("zoom 00.0x")[0] + 18

        if self.needs_regen:
            label = "settings changed - press R"
            draw_text(self.screen, self.fonts.small, label, (right, bar.y + 5),
                      P.UI_WARN, right=True)
            right -= self.fonts.small.size(label)[0] + 18

        hint = {
            "pan": "Drag to move, wheel to zoom",
            "country": "Click round a region, Enter to close it into a country",
            "label": "Click the map, type a name, Enter to place",
        }[self.mode]
        draw_text(self.screen, self.fonts.small, hint, (right, bar.y + 5),
                  P.UI_ACCENT, right=True)

    def _draw_toast(self):
        if time.time() > self.toast_until or not self.toast:
            return
        view = self._view_rect()
        img = self.fonts.body.render(self.toast, True, P.UI_TEXT)
        box = img.get_rect(midbottom=(view.centerx, view.bottom - 18))
        box.inflate_ip(28, 18)
        panel = pygame.Surface(box.size, pygame.SRCALPHA)
        panel.fill((28, 32, 40, 235))
        self.screen.blit(panel, box)
        pygame.draw.rect(self.screen, P.UI_LINE, box, 1, border_radius=5)
        self.screen.blit(img, img.get_rect(center=box.center))

    def _draw_help(self):
        view = self._view_rect()
        panel = pygame.Rect(0, 0, 560, 42 + len(HELP_LINES) * 26)
        panel.center = view.center
        back = pygame.Surface(panel.size, pygame.SRCALPHA)
        back.fill((22, 25, 32, 242))
        self.screen.blit(back, panel)
        pygame.draw.rect(self.screen, P.UI_ACCENT_DIM, panel, 1, border_radius=6)
        draw_text(self.screen, self.fonts.head, "Keys and tools",
                  (panel.x + 20, panel.y + 12))
        y = panel.y + 44
        for key, meaning in HELP_LINES:
            draw_text(self.screen, self.fonts.small, key, (panel.x + 20, y), P.UI_ACCENT)
            draw_text(self.screen, self.fonts.small, meaning, (panel.x + 200, y))
            y += 26

    def draw(self):
        mouse = pygame.mouse.get_pos()
        self.screen.fill(P.UI_BG)
        self._draw_map()
        self.toolbar.draw(self.screen, self.fonts, mouse)
        self.sidebar.draw(self.screen, self.fonts, mouse)
        self._draw_status()
        if self.country_panel is not None:
            self.country_panel.draw(self.screen, self.fonts, mouse,
                                    self._view_rect())
        self._draw_toast()
        if self.show_help:
            self._draw_help()
        pygame.display.flip()

    # ---------------------------------------------------------------- events
    def _typing(self):
        return (self.pending_label is not None
                or self.country_panel is not None
                or self.sidebar.active_textbox() is not None)

    def _handle_map_event(self, event, mouse):
        view = self._view_rect()
        if event.type == pygame.MOUSEWHEEL:
            if view.collidepoint(mouse):
                self.camera.zoom_at(mouse, 1.15 ** event.y)
            return

        if event.type == pygame.MOUSEBUTTONDOWN and view.collidepoint(mouse):
            wx, wy = self.camera.screen_to_world(*mouse)
            if event.button == 1:
                if self.mode == "country":
                    if self.current_border is None:
                        self.current_border = {"points": [], "color": self._next_border_colour(),
                                               "closed": False}
                    self.current_border["points"].append((wx, wy))
                elif self.mode == "label":
                    self.commit_label()
                    self.pending_label = {"pos": (wx, wy), "text": ""}
                else:
                    self.dragging = True
                    self.drag_from = mouse
                    self.drag_moved = False
            elif event.button == 2:
                self.dragging = True
                self.drag_from = mouse
            elif event.button == 3:
                if self.mode == "country":
                    self.finish_border()

        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1 and self.mode == "pan" and not self.drag_moved \
                    and view.collidepoint(mouse) and self.show_annotations:
                wx, wy = self.camera.screen_to_world(*mouse)
                country = self.country_at(wx, wy)
                if country is not None:
                    self.open_country(country)
            if event.button in (1, 2):
                self.dragging = False
                self.drag_from = None

        elif event.type == pygame.MOUSEMOTION and self.dragging and self.drag_from:
            dx = mouse[0] - self.drag_from[0]
            dy = mouse[1] - self.drag_from[1]
            if dx or dy:
                self.camera.pan_pixels(dx, dy)
                self.drag_from = mouse
                self.drag_moved = True

    def _handle_key(self, event):
        mods = pygame.key.get_mods()
        ctrl = mods & pygame.KMOD_CTRL

        if self.pending_label is not None:
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.commit_label()
            elif event.key == pygame.K_ESCAPE:
                self.pending_label = None
            elif event.key == pygame.K_BACKSPACE:
                self.pending_label["text"] = self.pending_label["text"][:-1]
            else:
                char = getattr(event, "unicode", "")
                if char and char.isprintable() and len(self.pending_label["text"]) < 40:
                    self.pending_label["text"] += char
            return

        if ctrl and event.key == pygame.K_s:
            self.save_project()
            return
        if ctrl and event.key == pygame.K_o:
            self.load_project()
            return
        if ctrl and event.key == pygame.K_e:
            self.export_png()
            return
        if ctrl and event.key == pygame.K_z:
            self.undo_annotation()
            return

        if event.key == pygame.K_F11:
            self.toggle_fullscreen()
        elif event.key == pygame.K_ESCAPE:
            if self.show_help:
                self.show_help = False
            elif self.current_border:
                self.current_border = None
            elif self.fullscreen:
                self.toggle_fullscreen()
        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.finish_border()
        elif event.key == pygame.K_BACKSPACE:
            self.undo_annotation()
        elif event.key == pygame.K_f:
            self.fit_view()
        elif event.key == pygame.K_g:
            self.randomise_seed()
        elif event.key == pygame.K_r:
            self.regenerate()
        elif event.key == pygame.K_h or event.key == pygame.K_F1:
            self.toggle_help()
        elif event.key == pygame.K_p:
            self.set_mode("pan")
        elif event.key == pygame.K_b:
            self.set_mode("country")
        elif event.key == pygame.K_l:
            self.set_mode("label")
        elif pygame.K_1 <= event.key <= pygame.K_5:
            index = event.key - pygame.K_1
            if index < len(renderer.LAYERS):
                self.set_layer(renderer.LAYERS[index])

    def run(self):
        running = True
        while running:
            mouse = pygame.mouse.get_pos()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    continue
                if event.type == pygame.VIDEORESIZE:
                    self._on_resize(event.size)
                    continue
                if self.country_panel is not None:
                    self.country_panel.handle(event, mouse)
                    if self.country_panel.closed:
                        self.country_panel = None
                    continue
                if event.type == pygame.KEYDOWN and not self.sidebar.active_textbox():
                    self._handle_key(event)
                    if self.pending_label is not None:
                        continue
                if self.toolbar.handle(event, mouse):
                    continue
                if self.sidebar.handle(event, mouse):
                    continue
                if not self._typing() or event.type != pygame.KEYDOWN:
                    self._handle_map_event(event, mouse)

            keys = pygame.key.get_pressed()
            if not self._typing() and self.country_panel is None:
                speed = 12
                dx = (keys[pygame.K_LEFT] - keys[pygame.K_RIGHT]) * speed
                dy = (keys[pygame.K_UP] - keys[pygame.K_DOWN]) * speed
                if dx or dy:
                    self.camera.pan_pixels(dx, dy)

            self.draw()
            self.clock.tick(60)

        pygame.quit()
