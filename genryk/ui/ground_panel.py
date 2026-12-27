"""The ground view: a 360 degree panorama rendered from a spot on the map.

The country and capital panels are forms, so they share :mod:`genryk.ui.panel`.
This one is a picture with furniture round it - nothing to type, a viewport that
wants every pixel it can get, and three quite different states (rendering,
ready, nowhere to stand). So it is a sibling of ``PanelBase`` rather than a
subclass: same protocol (``handle``, ``draw``, ``closed``), same furniture from
:mod:`genryk.ui.widgets`, different middle.

The panorama is equirectangular, which is what makes looking around cheap:

* x is linear in azimuth - the whole width is one full turn, so panning left and
  right is an exact crop with a wrap at the seam;
* y is linear in elevation - the middle row is the horizon, the top and bottom
  rows are straight up and straight down.

So a frame is one or two blits out of a pre-scaled copy of the panorama. The
copy is built once per zoom level and cached: rescaling a million-pixel image
every frame would make dragging crawl.

Nothing in here touches the world or starts work. The app owns the render
thread and feeds this panel progress, then either a Surface or a message.
"""

import math
import os
import time

import pygame

from ..render import palette as P
from .panel import ellipsise
from .widgets import (R_CARD, R_INNER, Button, blit_shadow, draw_surface,
                      draw_text, draw_text_in, fit_font, spaced_text)

# --- geometry ---------------------------------------------------------------
# The one convention this panel has to agree with: where north sits in the
# picture and which way the bearing runs across it. Held as constants so a
# disagreement with genryk.ground is a one-line fix, not a hunt.
NORTH_AT_U = 0.0        # fraction across the image that is bearing 0
BEARING_SIGN = 1.0      # +1: bearing grows to the right (clockwise)

# genryk.ground.march sweeps clockwise: north at the left edge, then east,
# south, west. That is the panel's own convention above, so the picture is
# shown exactly as it arrives. This flag existed because march.py once swept
# the other way and came out left-right mirrored; it is kept as the one place
# to flip if that convention ever changes again.
FLIP_INCOMING = False

# Horizontal field of view, widest first. Zooming picks one of these; the
# effective value is re-derived from the scale actually used, so a level that
# would need an unreasonably large scaled copy quietly stops at the cap.
FOVS = (170.0, 140.0, 110.0, 85.0, 65.0, 55.0)
DEFAULT_FOV = 3
# How far a level may be scaled up. Past this a copy costs more memory than a
# panorama of this resolution can repay in sharpness, so zooming stops there.
MAX_SCALED_PIXELS = 30_000_000
# The previous level is kept so zooming back out is instant, but only while the
# two together fit in this much memory. At a deep zoom, one copy is the lot.
MAX_CACHE_BYTES = 120 * 1024 * 1024

PITCH_LIMIT = 80.0      # degrees up or down, so the crop never runs off an edge
# Letting go mid-drag carries the view on for a moment. Held in degrees per
# second and decayed over time rather than per frame, so it feels the same
# whatever the frame rate; TAU is roughly how long the glide lasts.
THROW_TAU = 0.11
THROW_MAX = 300.0       # degrees per second, so a hard flick cannot spin away
THROW_SMOOTH = 0.5      # weight of the newest sample in the speed estimate
THROW_MIN = 8.0         # below this it has stopped

# --- furniture --------------------------------------------------------------
PAD = 18
HEADER_H = 58
FOOTER_H = 56
BUTTON_H = 34
RIBBON_H = 34           # the compass strip across the top of the picture
MAX_W = 1180
MAX_H = 820

POINTS = ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
          "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW")


def bearing_name(degrees):
    """The 16-point compass name for a bearing: N, NNE, NE, ..."""
    index = int((degrees % 360.0) / 22.5 + 0.5) % 16
    return POINTS[index]


def _clamp(value, low, high):
    return low if value < low else (high if value > high else value)


def _wrap180(degrees):
    """Signed shortest way round to an angle, in -180..180."""
    return (degrees + 180.0) % 360.0 - 180.0


class GroundPanel:
    """A modal panel showing the view from one cell of the world.

    The app drives the three states::

        panel = GroundPanel(app, info)      # starts out rendering
        panel.set_progress(0.4)             # ... from the main loop
        panel.set_panorama(surface)         # done
        panel.set_error("...")              # or it went wrong
        panel.set_no_ground("...")          # or there was nowhere to stand
    """

    def __init__(self, app, info=None, accent=None):
        self.app = app
        self.info = dict(info or {})
        self.accent = accent or P.UI_ACCENT
        self.closed = False
        self.rect = pygame.Rect(0, 0, 0, 0)

        self.state = "rendering"            # rendering | ready | error | water
        self.message = "Marching the ground..."
        self.detail = ""
        self.progress = 0.0

        self.pano = None                    # the full-resolution Surface
        self.yaw = float(self.info.get("bearing", 0.0))
        self.pitch = 0.0
        self._fov = DEFAULT_FOV

        self._cache = {}                    # (level, w, h) -> (Surface, scale)
        self._order = []
        self._shade = None
        self._scrim = None
        self._scrim_size = None
        self._image = pygame.Rect(0, 0, 0, 0)

        self._dragging = False
        self._grab = None                   # (mouse, yaw, pitch) at press
        self._throw = [0.0, 0.0]            # degrees per second
        self._last_mouse = None
        self._last_motion = 0.0
        self._last_frame = time.monotonic()
        self._cursor = None
        self._saved_to = None
        self._cross = pygame.Rect(0, 0, 0, 0)

        self.close_button = Button("Close", self.close)
        self.save_button = Button("Save image", self.save_image, primary=True)
        self.cancel_button = Button("Cancel render", self.close)
        self.reset_button = Button("Face north", self.face_north)

    # ------------------------------------------------------------ app feed
    def set_progress(self, value, message=None):
        if self.state != "rendering":
            return
        self.progress = _clamp(float(value), 0.0, 1.0)
        if message:
            self.message = message

    def set_panorama(self, surface):
        """Hand over the finished picture. Must be a Surface, made on the main
        thread - the worker only ever produces numpy."""
        if FLIP_INCOMING and surface is not None:
            # Once, here, rather than per frame: see FLIP_INCOMING above.
            surface = pygame.transform.flip(surface, True, False)
        self.pano = surface
        self.state = "ready"
        self.progress = 1.0
        self._cache.clear()
        self._order.clear()
        self.clamp_pitch()

    def set_error(self, message, detail=""):
        self.state = "error"
        self.message = message
        self.detail = detail

    def set_no_ground(self, message="That spot is under water.",
                      detail="Pick somewhere on dry land - a coast, a valley, "
                             "a ridge - and the view will be rendered from "
                             "eye height there."):
        self.state = "water"
        self.message = message
        self.detail = detail

    # ------------------------------------------------------------- actions
    def close(self):
        self.closed = True

    def face_north(self):
        self.yaw = 0.0
        self.pitch = 0.0
        self._throw = [0.0, 0.0]

    def settle(self):
        """Stop any glide. Used by tests that want a fixed view."""
        self._throw = [0.0, 0.0]

    def save_image(self):
        if self.pano is None:
            return
        try:
            path = self.app.ground_image_path(self.info.get("cell", (0, 0)))
            pygame.image.save(self.pano, path)
        except Exception as exc:                      # pragma: no cover - I/O
            self.app.notify(f"Could not save the panorama: {exc}")
            return
        self._saved_to = os.path.basename(path)
        self.app.notify(f"Saved {self._saved_to}")

    # -------------------------------------------------------------- zoom
    def _pano_size(self):
        return self.pano.get_size() if self.pano is not None else (1440, 720)

    def _scale_for(self, level):
        """Scale factor for a zoom level, and whether it had to be capped."""
        pw, ph = self._pano_size()
        img = self._image
        want = img.w * 360.0 / (FOVS[level] * max(pw, 1))
        # Never smaller than fills the viewport: the crop has to come out of
        # the copy whole, horizontally (one wrap at most) and vertically.
        floor = max(img.w / max(pw, 1), img.h / max(ph, 1), 0.05)
        ceiling = math.sqrt(MAX_SCALED_PIXELS / max(pw * ph, 1))
        scale = _clamp(want, floor, ceiling)
        return scale, want > ceiling + 1e-6

    def _scaled(self):
        """The pre-scaled panorama for this zoom level: (Surface, scale)."""
        img = self._image
        key = (self._fov, img.w, img.h)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        scale, _ = self._scale_for(self._fov)
        pw, ph = self._pano_size()
        size = (max(int(round(pw * scale)), img.w),
                max(int(round(ph * scale)), img.h))
        surface = pygame.transform.smoothscale(self.pano, size)
        entry = (surface, size[0] / float(pw))
        self._cache[key] = entry
        self._order.append(key)
        while len(self._order) > 1 and self._cache_bytes() > MAX_CACHE_BYTES:
            self._cache.pop(self._order.pop(0), None)
        return entry

    def _cache_bytes(self):
        return sum(surf.get_width() * surf.get_height() * surf.get_bytesize()
                   for surf, _ in self._cache.values())

    def fov(self):
        """Degrees across the viewport, as actually drawn."""
        pw, _ = self._pano_size()
        if self.pano is None or not self._image.w:
            return FOVS[self._fov]
        _, scale = self._scaled()
        return self._image.w * 360.0 / max(pw * scale, 1e-6)

    def _degrees_per_pixel(self):
        return self.fov() / max(self._image.w, 1)

    def zoom(self, steps):
        """Zoom in (positive) or out, one listed field of view at a time."""
        level = _clamp(self._fov + steps, 0, len(FOVS) - 1)
        if level == self._fov:
            return
        if steps > 0:
            # Refuse a level the scale cap would not actually deliver, rather
            # than pretending to zoom and changing nothing.
            scale, capped = self._scale_for(level)
            if capped:
                return
        self._fov = int(level)
        self.clamp_pitch()

    def clamp_pitch(self):
        limit = PITCH_LIMIT
        if self.pano is not None and self._image.h:
            # Half the vertical field of view has to stay inside the image.
            half = self._degrees_per_pixel() * self._image.h / 2.0
            limit = max(0.0, 90.0 - half)
        self.pitch = _clamp(self.pitch, -limit, limit)

    # ------------------------------------------------------------- layout
    def layout(self, view, fonts):
        # A margin of map is left showing all the way round, so the marker and
        # the view wedge on the map are not completely hidden by the picture.
        width = min(MAX_W, max(view.w - 88, 320))
        height = min(MAX_H, max(view.h - 64, 260))
        self.rect = pygame.Rect(0, 0, width, height)
        self.rect.center = view.center

        self._image = pygame.Rect(
            self.rect.x + PAD, self.rect.y + HEADER_H,
            max(self.rect.w - PAD * 2, 16),
            max(self.rect.h - HEADER_H - FOOTER_H, 16))

        self._cross = pygame.Rect(self.rect.right - PAD - 26, self.rect.y + 16,
                                  26, 26)

        y = self.rect.bottom - FOOTER_H + (FOOTER_H - BUTTON_H) // 2
        right = self.rect.right - PAD
        for button in self._buttons():
            label_w = max(fonts.body.size(button.label)[0] + 28, 92)
            button.height = BUTTON_H
            button.rect = pygame.Rect(right - label_w, y, label_w, BUTTON_H)
            right -= label_w + 8

    def _buttons(self):
        if self.state == "rendering":
            return [self.cancel_button]
        if self.state == "ready":
            return [self.close_button, self.save_button, self.reset_button]
        return [self.close_button]

    # ------------------------------------------------------------- events
    def handle(self, event, mouse):
        """Modal: every event is consumed while the panel is open."""
        for button in self._buttons():
            if button.handle(event, mouse):
                return True

        if event.type == pygame.KEYDOWN:
            self._handle_key(event)
            return True

        if (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                and self._cross.collidepoint(mouse)):
            self.close()
            return True

        if self.state != "ready":
            return True

        if event.type == pygame.MOUSEWHEEL:
            if self._image.collidepoint(mouse):
                self.zoom(event.y)
            return True

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self._image.collidepoint(mouse):
                self._dragging = True
                self._grab = (mouse, self.yaw, self.pitch)
                self._throw = [0.0, 0.0]
                self._last_mouse = mouse
                self._last_motion = time.monotonic()
            elif not self.rect.collidepoint(mouse):
                self.close()
            return True

        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self._dragging = False
            self._grab = None
            return True

        if event.type == pygame.MOUSEMOTION and self._dragging and self._grab:
            start, yaw0, pitch0 = self._grab
            dpp = self._degrees_per_pixel()
            # The picture follows the hand, so dragging right turns left and
            # dragging down tips the view upwards.
            self.yaw = (yaw0 - (mouse[0] - start[0]) * dpp) % 360.0
            self.pitch = pitch0 + (mouse[1] - start[1]) * dpp
            self.clamp_pitch()
            if self._last_mouse:
                now = time.monotonic()
                # Smoothed over the last few samples: one short gap between
                # two events that happened to arrive together would otherwise
                # read as an enormous speed and fling the view away.
                gap = _clamp(now - self._last_motion, 1.0 / 120.0, 0.1)
                for axis, delta in ((0, -(mouse[0] - self._last_mouse[0])),
                                    (1, mouse[1] - self._last_mouse[1])):
                    speed = _clamp(delta * dpp / gap, -THROW_MAX, THROW_MAX)
                    self._throw[axis] = (self._throw[axis] * (1 - THROW_SMOOTH)
                                         + speed * THROW_SMOOTH)
                self._last_motion = now
            self._last_mouse = mouse
            return True

        return True

    def _handle_key(self, event):
        if event.key == pygame.K_ESCAPE:
            self.close()
            return
        if self.state != "ready":
            return
        step = max(self.fov() / 12.0, 1.0)
        if event.key == pygame.K_LEFT:
            self.yaw = (self.yaw - step) % 360.0
        elif event.key == pygame.K_RIGHT:
            self.yaw = (self.yaw + step) % 360.0
        elif event.key == pygame.K_UP:
            self.pitch += step
            self.clamp_pitch()
        elif event.key == pygame.K_DOWN:
            self.pitch -= step
            self.clamp_pitch()
        elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
            self.zoom(1)
        elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.zoom(-1)
        elif event.key in (pygame.K_HOME, pygame.K_n):
            self.face_north()
        elif event.key == pygame.K_s and pygame.key.get_mods() & pygame.KMOD_CTRL:
            self.save_image()

    def _advance(self):
        """Carry a flung view on for a moment after the mouse lets go."""
        now = time.monotonic()
        step = _clamp(now - self._last_frame, 0.0, 0.05)
        self._last_frame = now
        if self._dragging or self.state != "ready":
            return
        tx, ty = self._throw
        if abs(tx) < THROW_MIN and abs(ty) < THROW_MIN:
            self._throw = [0.0, 0.0]
            return
        self.yaw = (self.yaw + tx * step) % 360.0
        self.pitch += ty * step
        self.clamp_pitch()
        decay = math.exp(-step / THROW_TAU)
        self._throw = [tx * decay, ty * decay]

    def _set_cursor(self, name):
        if name == self._cursor:
            return
        self._cursor = name
        try:
            lookup = {
                "hand": pygame.SYSTEM_CURSOR_HAND,
                "grab": getattr(pygame, "SYSTEM_CURSOR_SIZEALL",
                                pygame.SYSTEM_CURSOR_HAND),
                "arrow": pygame.SYSTEM_CURSOR_ARROW,
            }
            pygame.mouse.set_cursor(lookup[name])
        except Exception:
            pass        # a cursor is a nicety; never a reason to fall over

    def release_cursor(self):
        self._set_cursor("arrow")

    # ------------------------------------------------------------ drawing
    def draw(self, screen, fonts, mouse, view):
        self.layout(view, fonts)
        self._advance()

        if self._shade is None or self._shade.get_size() != view.size:
            self._shade = pygame.Surface(view.size, pygame.SRCALPHA)
            self._shade.fill((*P.UI_SHADOW, 180))
        screen.blit(self._shade, view.topleft)

        self._draw_card(screen, fonts, mouse)

        # The picture sits in a well, so it reads as something set into the
        # card rather than painted on it.
        draw_surface(screen, self._image, P.UI_WELL, R_INNER)
        clip = screen.get_clip()
        screen.set_clip(self._image)
        if self.state == "ready" and self.pano is not None:
            self._draw_panorama(screen, fonts)
        elif self.state == "rendering":
            self._draw_rendering(screen, fonts)
        else:
            self._draw_notice(screen, fonts)
        screen.set_clip(clip)
        pygame.draw.rect(screen, P.UI_LINE, self._image, 1,
                         border_radius=R_INNER)

        if self.state == "ready" and self._dragging:
            self._set_cursor("grab")
        elif self.state == "ready" and self._image.collidepoint(mouse):
            self._set_cursor("hand")
        else:
            self._set_cursor("arrow")

        self._draw_footer(screen, fonts, mouse)

    # -- the card ----------------------------------------------------------
    def _draw_card(self, screen, fonts, mouse):
        """Shadow, body, accent edge and the header band - as PanelBase does."""
        blit_shadow(screen, self.rect, R_CARD, 22, 170, 12)
        pygame.draw.rect(screen, P.UI_PANEL, self.rect, border_radius=R_CARD)

        header = pygame.Rect(self.rect.x, self.rect.y, self.rect.w, HEADER_H - 6)
        pygame.draw.rect(screen, P.UI_PANEL_ALT, header,
                         border_top_left_radius=R_CARD,
                         border_top_right_radius=R_CARD)
        pygame.draw.rect(screen, self.accent,
                         pygame.Rect(self.rect.x, self.rect.y, self.rect.w, 5),
                         border_top_left_radius=R_CARD,
                         border_top_right_radius=R_CARD)
        pygame.draw.line(screen, P.UI_LINE, (self.rect.x, header.bottom),
                         (self.rect.right - 1, header.bottom), 1)
        pygame.draw.rect(screen, P.UI_LINE, self.rect, 1, border_radius=R_CARD)

        x = self.rect.x + PAD
        img = fonts.title.render("Ground view", True, P.UI_TEXT)
        screen.blit(img, (x, header.y + 12))
        after = x + img.get_width() + 14

        bits = []
        cell = self.info.get("cell")
        if cell:
            bits.append(f"{int(cell[0])}, {int(cell[1])}")
        for key in ("biome", "altitude"):
            if self.info.get(key):
                bits.append(str(self.info[key]))
        if self.info.get("eye"):
            bits.append(f"eye {self.info['eye']}")
        if bits:
            text = "   \u00b7   ".join(bits)
            room = max(self._cross.x - 16 - after, 40)
            font = fit_font(fonts, text, room, (fonts.body, fonts.small,
                                                fonts.tiny))
            draw_text(screen, font, ellipsise(font, text, room),
                      (after, header.y + 20), P.UI_TEXT_DIM)

        # The close cross. The footer has a labelled button too; this is the
        # one the hand goes to.
        hot = self._cross.collidepoint(mouse)
        if hot:
            draw_surface(screen, self._cross, P.UI_RAISED_HI, R_INNER,
                         P.UI_LINE_HI)
        colour = P.UI_TEXT if hot else P.UI_TEXT_DIM
        inset = self._cross.inflate(-14, -14)
        pygame.draw.line(screen, colour, inset.topleft, inset.bottomright, 2)
        pygame.draw.line(screen, colour, inset.bottomleft, inset.topright, 2)

    # -- the picture -------------------------------------------------------
    def _crop(self):
        """Where in the scaled copy the viewport looks: (surface, left, top)."""
        surface, scale = self._scaled()
        cw, ch = surface.get_size()
        img = self._image
        centre_u = (NORTH_AT_U + BEARING_SIGN * self.yaw / 360.0) % 1.0
        left = centre_u * cw - img.w / 2.0
        top = ch * (0.5 - self.pitch / 180.0) - img.h / 2.0
        top = _clamp(top, 0.0, max(ch - img.h, 0))
        return surface, left % cw, top

    def _draw_panorama(self, screen, fonts):
        img = self._image
        surface, left, top = self._crop()
        cw = surface.get_width()
        left_i, top_i = int(round(left)), int(round(top))
        if left_i >= cw:
            left_i -= cw
        first = min(img.w, cw - left_i)
        screen.blit(surface, img.topleft,
                    pygame.Rect(left_i, top_i, first, img.h))
        if first < img.w:
            # Across the seam: the rest comes from the start of the copy, which
            # is what lets the view turn a full circle.
            screen.blit(surface, (img.x + first, img.y),
                        pygame.Rect(0, top_i, img.w - first, img.h))

        self._draw_scrim(screen)
        self._draw_horizon(screen, top, surface.get_height())
        self._draw_ribbon(screen, fonts)
        self._draw_readout(screen, fonts)

    def _draw_scrim(self, screen):
        """Washes top and bottom and a soft edge, so the overlays stay legible.

        Built once per viewport size: per-pixel alpha on every frame would cost
        more than the panorama blit itself.
        """
        img = self._image
        if self._scrim is None or self._scrim_size != img.size:
            scrim = pygame.Surface(img.size, pygame.SRCALPHA)
            # Flat and dark behind the compass strip, because its ticks have
            # to read over a bright sky, then a long fade so the band has no
            # visible edge.
            fade = 34
            for i in range(RIBBON_H + fade):
                over = i - RIBBON_H
                alpha = 178 if over < 0 else int(178 * (1.0 - over / float(fade)) ** 1.6)
                pygame.draw.line(scrim, (*P.UI_SHADOW, alpha), (0, i),
                                 (img.w, i))
            for i in range(78):
                alpha = int(150 * (1.0 - i / 78.0) ** 1.3)
                y = img.h - 1 - i
                pygame.draw.line(scrim, (*P.UI_SHADOW, alpha), (0, y),
                                 (img.w, y))
            # The sides go on a surface of their own and are then blitted,
            # because pygame.draw writes alpha rather than blending it: drawn
            # straight onto the scrim they would punch holes in the band above.
            edges = pygame.Surface(img.size, pygame.SRCALPHA)
            for i in range(46):
                alpha = int(64 * (1.0 - i / 46.0) ** 2)
                pygame.draw.line(edges, (*P.UI_SHADOW, alpha), (i, 0),
                                 (i, img.h))
                pygame.draw.line(edges, (*P.UI_SHADOW, alpha),
                                 (img.w - 1 - i, 0), (img.w - 1 - i, img.h))
            scrim.blit(edges, (0, 0))
            self._scrim = scrim
            self._scrim_size = img.size
        screen.blit(self._scrim, img.topleft)

    def _draw_horizon(self, screen, top, cached_h):
        """A hairline where the ground meets the sky, when it is on screen."""
        img = self._image
        y = img.y + cached_h * 0.5 - top
        if not (img.y + 2 <= y <= img.bottom - 2):
            return
        y = int(y)
        line = pygame.Surface((img.w, 1), pygame.SRCALPHA)
        line.fill((*P.UI_TEXT, 42))
        screen.blit(line, (img.x, y))
        for side in (-1, 1):
            cx = img.centerx + side * 15
            pygame.draw.line(screen, P.UI_TEXT, (cx, y), (cx + side * 13, y), 1)
        pygame.draw.circle(screen, P.UI_TEXT, (img.centerx, y), 3, 1)

    def _draw_ribbon(self, screen, fonts):
        """The compass strip: ticks every 5 degrees, the named points labelled."""
        img = self._image
        band = pygame.Rect(img.x, img.y, img.w, RIBBON_H)
        rule_y = band.bottom - 1
        px_per_deg = img.w / max(self.fov(), 1e-6)

        pygame.draw.line(screen, (*P.UI_TEXT, 90), (band.x, rule_y),
                         (band.right, rule_y), 1)

        for bearing in range(0, 360, 5):
            delta = _wrap180(bearing - self.yaw)
            x = img.centerx + delta * px_per_deg
            if not (img.x - 2 <= x <= img.right + 2):
                continue
            x = int(x)
            if bearing % 45 == 0:
                cardinal = bearing % 90 == 0
                pygame.draw.line(screen, P.UI_TEXT if cardinal else P.UI_TEXT_DIM,
                                 (x, rule_y - 13), (x, rule_y), 2 if cardinal else 1)
                name = bearing_name(bearing)
                label = spaced_text(fonts.small if cardinal else fonts.tiny,
                                    name,
                                    P.UI_TEXT if cardinal else P.UI_TEXT_HEAD, 2)
                screen.blit(label, label.get_rect(midtop=(x, band.y + 2)))
            elif bearing % 15 == 0:
                pygame.draw.line(screen, (*P.UI_TEXT_DIM, 210),
                                 (x, rule_y - 8), (x, rule_y), 1)
                if px_per_deg > 11:     # room for the number as well
                    img_n = fonts.num_tiny.render(str(bearing), True,
                                                  P.UI_TEXT_DIM)
                    screen.blit(img_n, img_n.get_rect(midtop=(x, band.y + 5)))
            else:
                pygame.draw.line(screen, (*P.UI_TEXT_MUTE, 150),
                                 (x, rule_y - 4), (x, rule_y), 1)

        # The needle: where the panel is actually pointing.
        cx = img.centerx
        pygame.draw.polygon(screen, self.accent,
                            [(cx, rule_y + 8), (cx - 7, rule_y - 3),
                             (cx + 7, rule_y - 3)])
        # Only below the labels: a line through the letter N would spoil it.
        pygame.draw.line(screen, self.accent, (cx, rule_y - 16), (cx, rule_y - 3), 2)

    def _chip(self, screen, fonts, rect, label, value, accent=False):
        """One of the small readouts laid over the picture."""
        face = pygame.Surface(rect.size, pygame.SRCALPHA)
        face.fill((*P.UI_PANEL, 196))
        screen.blit(face, rect.topleft)
        pygame.draw.rect(screen, P.UI_ACCENT_SOFT if accent else P.UI_LINE,
                         rect, 1, border_radius=R_INNER)
        cap = spaced_text(fonts.tiny, label, P.UI_TEXT_MUTE, 2)
        screen.blit(cap, cap.get_rect(midtop=(rect.centerx, rect.y + 5)))
        draw_text(screen, fonts.num, str(value), (rect.centerx, rect.y + 19),
                  self.accent if accent else P.UI_TEXT, centre=True)

    def _draw_readout(self, screen, fonts):
        """Bearing bottom left, the measurements bottom right."""
        img = self._image
        name = bearing_name(self.yaw)
        degrees = f"{self.yaw % 360.0:.1f}\u00b0"

        plate = pygame.Rect(img.x + 14, img.bottom - 62, 0, 48)
        letters = spaced_text(fonts.title, name, P.UI_TEXT, 3)
        number = fonts.num.render(degrees, True, self.accent)
        plate.w = 22 + letters.get_width() + 12 + number.get_width() + 14
        face = pygame.Surface(plate.size, pygame.SRCALPHA)
        face.fill((*P.UI_PANEL, 196))
        screen.blit(face, plate.topleft)
        pygame.draw.rect(screen, P.UI_LINE, plate, 1, border_radius=R_INNER)
        pygame.draw.rect(screen, self.accent,
                         pygame.Rect(plate.x + 1, plate.y + 8, 3, plate.h - 16),
                         border_radius=2)
        screen.blit(letters, letters.get_rect(
            midleft=(plate.x + 16, plate.centery - 1)))
        screen.blit(number, number.get_rect(
            midleft=(plate.x + 16 + letters.get_width() + 12, plate.centery)))

        pitch = f"{self.pitch:+.0f}\u00b0" if abs(self.pitch) >= 0.5 else "level"
        chips = [("ALT", self.info.get("altitude", "\u2014"), True),
                 ("PITCH", pitch, False),
                 ("FOV", f"{self.fov():.0f}\u00b0", False)]
        x = img.right - 14
        for label, value, accent in reversed(chips):
            width = max(fonts.num.size(str(value))[0],
                        fonts.tiny.size(label)[0] + 8) + 24
            rect = pygame.Rect(x - width, img.bottom - 58, width, 44)
            self._chip(screen, fonts, rect, label, value, accent)
            x -= width + 8

    # -- the other two states ---------------------------------------------
    def _notice_card(self, screen, height):
        """The centred card both the waiting and the message states sit in."""
        card = pygame.Rect(0, 0, min(self._image.w - 80, 520), height)
        card.center = (self._image.centerx, self._image.centery)
        blit_shadow(screen, card, R_CARD, 18, 150, 8)
        draw_surface(screen, card, P.UI_PANEL_ALT, R_CARD, P.UI_LINE, 1,
                     P.UI_LINE_HI)
        return card

    def _draw_rendering(self, screen, fonts):
        img = self._image
        ticks = pygame.time.get_ticks()

        # A slow sweep of light across the empty well, so a long march still
        # looks like something is happening.
        band_w = max(img.w // 3, 80)
        phase = (ticks / 2800.0) % 1.0
        bx = int(img.x - band_w + phase * (img.w + band_w * 2))
        sweep = pygame.Surface((band_w, img.h), pygame.SRCALPHA)
        for i in range(0, band_w, 2):
            a = int(22 * math.sin(math.pi * i / band_w) ** 2)
            pygame.draw.line(sweep, (*self.accent, a), (i, 0), (i, img.h), 2)
        screen.blit(sweep, (bx, img.y))

        card = self._notice_card(screen, 150)

        # A ring that turns while the fraction creeps, so the panel never looks
        # stuck between two progress calls.
        centre = (card.x + 40, card.y + 44)
        pygame.draw.circle(screen, P.UI_TRACK, centre, 15, 3)
        start = (ticks / 520.0) % (math.pi * 2)
        pygame.draw.arc(screen, self.accent,
                        pygame.Rect(centre[0] - 15, centre[1] - 15, 30, 30),
                        start, start + 1.9, 3)

        draw_text(screen, fonts.head, self.message, (card.x + 70, card.y + 24))
        where = self.info.get("cell")
        under = "Casting rays from eye height in every direction."
        if where:
            under = (f"From {int(where[0])}, {int(where[1])}  \u00b7  "
                     f"{self.info.get('biome', 'the ground')}")
        draw_text(screen, fonts.small, under, (card.x + 70, card.y + 48),
                  P.UI_TEXT_DIM)

        track = pygame.Rect(card.x + 24, card.bottom - 52, card.w - 48, 10)
        draw_surface(screen, track, P.UI_TRACK, 5, P.UI_LINE_SOFT)
        filled = int(track.w * self.progress)
        if filled > 3:
            bar = pygame.Rect(track.x, track.y, filled, track.h)
            pygame.draw.rect(screen, self.accent, bar, border_radius=5)
            head = pygame.Rect(bar.right - 10, track.y, 10, track.h)
            pygame.draw.rect(screen, P.UI_ACCENT_HI, head.clip(bar),
                             border_radius=5)

        cap = spaced_text(fonts.tiny, "RENDERING", P.UI_TEXT_MUTE, 2)
        screen.blit(cap, (track.x, track.bottom + 11))
        draw_text(screen, fonts.num, f"{self.progress * 100:.0f}%",
                  (track.right, track.bottom + 7), P.UI_TEXT, right=True)

    def _draw_notice(self, screen, fonts):
        img = self._image
        water = self.state == "water"
        tint = P.UI_ACCENT if water else P.UI_DANGER

        if water:
            self._draw_swell(screen)

        lines = self._wrap(fonts.small, self.detail, min(img.w - 150, 440))
        card = self._notice_card(screen, 132 + 22 * len(lines))

        centre = (card.centerx, card.y + 52)
        pygame.draw.circle(screen, P.UI_WELL, centre, 28)
        pygame.draw.circle(screen, tint, centre, 28, 2)
        if water:
            for dy in (-7, 1, 9):
                box = pygame.Rect(centre[0] - 15, centre[1] + dy - 6, 15, 12)
                pygame.draw.arc(screen, tint, box, 0.25, 2.9, 2)
                pygame.draw.arc(screen, tint, box.move(14, 0), 3.4, 6.05, 2)
        else:
            draw_text_in(screen, fonts.title, "!",
                         pygame.Rect(centre[0] - 10, centre[1] - 15, 20, 30),
                         tint)

        draw_text(screen, fonts.head, self.message,
                  (card.centerx, card.y + 90), P.UI_TEXT, centre=True)
        y = card.y + 118
        for text in lines[:5]:
            draw_text(screen, fonts.small, text, (card.centerx, y),
                      P.UI_TEXT_DIM, centre=True)
            y += 22

    def _draw_swell(self, screen):
        """A slow swell across the well, behind the under-water message."""
        img = self._image
        phase = pygame.time.get_ticks() / 2400.0
        for row in range(7):
            y0 = img.y + img.h * (0.46 + row * 0.075)
            amplitude = 3.0 + row * 1.6
            points = [
                (img.x + i * img.w / 48.0,
                 y0 + math.sin(phase + i / 6.0 + row * 0.8) * amplitude)
                for i in range(49)
            ]
            pygame.draw.lines(screen, P.mix(P.UI_WELL, P.UI_ACCENT,
                                            0.10 + row * 0.02),
                              False, points, 1)

    @staticmethod
    def _wrap(font, text, width):
        """Break a line of prose to a width, by words."""
        lines, line = [], ""
        for word in str(text or "").split():
            trial = f"{line} {word}".strip()
            if font.size(trial)[0] > width and line:
                lines.append(line)
                line = word
            else:
                line = trial
        if line:
            lines.append(line)
        return lines

    # -- footer ------------------------------------------------------------
    def _draw_footer(self, screen, fonts, mouse):
        bar = pygame.Rect(self.rect.x, self.rect.bottom - FOOTER_H,
                          self.rect.w, FOOTER_H)
        pygame.draw.rect(screen, P.UI_PANEL_ALT, bar,
                         border_bottom_left_radius=R_CARD,
                         border_bottom_right_radius=R_CARD)
        pygame.draw.line(screen, P.UI_LINE, (bar.x + 1, bar.y),
                         (bar.right - 2, bar.y), 1)
        pygame.draw.rect(screen, P.UI_LINE, self.rect, 1, border_radius=R_CARD)

        if self.state == "ready":
            hint = ("Drag to look round  \u00b7  wheel to zoom  "
                    "\u00b7  N faces north  \u00b7  Esc closes")
        elif self.state == "rendering":
            hint = "Cancel stops the march where it is  \u00b7  Esc closes"
        else:
            hint = "Esc closes"
        if self._saved_to:
            hint = f"Saved {self._saved_to}  \u00b7  {hint}"
        # The buttons are laid out from the right, so the leftmost of them is
        # the last in the list and marks where the hint has to stop.
        buttons = self._buttons()
        room = max((buttons[-1].rect.x - 14 - (bar.x + PAD)) if buttons
                   else bar.w, 40)
        font = fit_font(fonts, hint, room, (fonts.small, fonts.tiny))
        draw_text(screen, font, ellipsise(font, hint, room),
                  (bar.x + PAD, bar.centery - 8), P.UI_TEXT_DIM)
        for button in buttons:
            button.draw(screen, fonts, mouse)
