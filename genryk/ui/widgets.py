"""A small hand-rolled widget set. Keeps pygame as the only UI dependency.

Everything here is drawn with ``pygame.draw`` on whatever surface it is given,
so the sidebar can render into its scrolling canvas and the toolbar straight
onto the screen. Shadows, glows and letter-spaced headings are the only things
that need a surface of their own; those are built once and cached by size, and
never per frame - see ``shadow_surface``, ``focus_glow`` and ``spaced_text``.

The look is set entirely by the ``UI_*`` chrome names in ``render.palette``.
No widget invents a colour of its own.
"""

import pygame

from ..render import palette as P

# Geometry, shared so controls agree with one another.
R_CARD = 10      # panels and other floating surfaces
R_CTRL = 7       # buttons, fields, segment containers
R_INNER = 5      # something nested inside a control
FOCUS_SPREAD = 6


class Fonts:
    """Lazily built font set, so callers never touch pygame.font directly."""

    def __init__(self):
        self.tiny = pygame.font.Font(None, 16)
        self.small = pygame.font.Font(None, 19)
        self.body = pygame.font.Font(None, 22)
        self.head = pygame.font.Font(None, 26)
        self.title = pygame.font.Font(None, 32)
        self.map_label = pygame.font.Font(None, 24)
        self.country_label = pygame.font.Font(None, 30)
        # Numbers read better when the digits line up, so values and keycaps
        # get a monospaced face where the system has one. Falling back to the
        # default font keeps this safe on a machine without DejaVu.
        self.num = _mono(19) or self.small
        self.num_tiny = _mono(15) or self.tiny


def _mono(size):
    try:
        path = pygame.font.match_font("dejavusansmono")
        return pygame.font.Font(path, size) if path else None
    except Exception:          # pragma: no cover - font lookup is best effort
        return None


# --------------------------------------------------------------- text helpers

def draw_text_in(surf, font, text, rect, colour=P.UI_TEXT):
    """Centre text inside a rect, horizontally and vertically."""
    img = font.render(str(text), True, colour)
    surf.blit(img, img.get_rect(center=rect.center))


def fit_font(fonts, text, width, candidates=None):
    """Largest of the given fonts whose rendering of ``text`` fits ``width``."""
    for font in (candidates or (fonts.body, fonts.small, fonts.tiny)):
        if font.size(str(text))[0] <= width:
            return font
    return fonts.tiny


def draw_text(surf, font, text, pos, colour=P.UI_TEXT, centre=False, right=False):
    img = font.render(str(text), True, colour)
    rect = img.get_rect()
    if centre:
        rect.midtop = pos
    elif right:
        rect.topright = pos
    else:
        rect.topleft = pos
    surf.blit(img, rect)
    return rect


_TEXT_CACHE = {}


def spaced_text(font, text, colour, tracking=1):
    """A surface of ``text`` with extra space between the letters.

    Small capitals need tracking to stop them looking cramped, but rendering
    character by character is far too slow to do every frame. Section labels
    never change, so the finished surface is cached and simply blitted.
    """
    key = (id(font), text, tuple(colour[:3]), tracking)
    img = _TEXT_CACHE.get(key)
    if img is not None:
        return img
    glyphs = [font.render(ch, True, colour) for ch in text]
    width = sum(g.get_width() for g in glyphs) + tracking * max(len(glyphs) - 1, 0)
    img = pygame.Surface((max(width, 1), font.get_height()), pygame.SRCALPHA)
    x = 0
    for g in glyphs:
        img.blit(g, (x, 0))
        x += g.get_width() + tracking
    if len(_TEXT_CACHE) > 256:
        _TEXT_CACHE.clear()
    _TEXT_CACHE[key] = img
    return img


# ------------------------------------------------------------ cached effects

_SHADOW_CACHE = {}
_GLOW_CACHE = {}


def _trim(cache, limit=48):
    """Caches are keyed by size; a resize leaves the old sizes behind."""
    if len(cache) > limit:
        cache.clear()


def shadow_surface(size, radius=R_CARD, spread=16, opacity=150, offset=6):
    """A soft drop shadow for a floating surface of ``size``.

    Built from concentric rounded rectangles, faint at the outside and solid
    at the middle: a real blur would cost milliseconds every frame. Cached on
    every parameter, so a resize simply builds a new one and the stale entries
    are dropped once the cache grows past its limit.
    """
    key = (tuple(size), radius, spread, opacity, offset)
    surf = _SHADOW_CACHE.get(key)
    if surf is not None:
        return surf
    w, h = int(size[0]), int(size[1])
    surf = pygame.Surface((w + spread * 2, h + spread * 2 + offset), pygame.SRCALPHA)
    for d in range(spread, 0, -1):
        t = 1.0 - d / float(spread)
        alpha = int(opacity * t * t)
        rect = pygame.Rect(spread - d, spread - d + offset, w + d * 2, h + d * 2)
        pygame.draw.rect(surf, (*P.UI_SHADOW, alpha), rect,
                         border_radius=radius + d)
    pygame.draw.rect(surf, (*P.UI_SHADOW, opacity),
                     pygame.Rect(spread, spread + offset, w, h),
                     border_radius=radius)
    _trim(_SHADOW_CACHE)
    _SHADOW_CACHE[key] = surf
    return surf


def blit_shadow(surf, rect, radius=R_CARD, spread=16, opacity=150, offset=6):
    """Lay a cached shadow under ``rect``."""
    img = shadow_surface(rect.size, radius, spread, opacity, offset)
    surf.blit(img, (rect.x - spread, rect.y - spread))


def focus_glow(size, radius=R_CTRL, colour=P.UI_FOCUS, spread=FOCUS_SPREAD,
               opacity=110):
    """A soft accent halo for the focused control, cached by size."""
    key = (tuple(size), radius, tuple(colour[:3]), spread, opacity)
    surf = _GLOW_CACHE.get(key)
    if surf is not None:
        return surf
    w, h = int(size[0]), int(size[1])
    surf = pygame.Surface((w + spread * 2, h + spread * 2), pygame.SRCALPHA)
    for d in range(spread, 0, -1):
        t = 1.0 - d / float(spread)
        alpha = int(opacity * t * t)
        rect = pygame.Rect(spread - d, spread - d, w + d * 2, h + d * 2)
        pygame.draw.rect(surf, (*colour[:3], alpha), rect, 2,
                         border_radius=radius + d)
    _trim(_GLOW_CACHE)
    _GLOW_CACHE[key] = surf
    return surf


def blit_glow(surf, rect, radius=R_CTRL, colour=P.UI_FOCUS, spread=FOCUS_SPREAD,
              opacity=110):
    img = focus_glow(rect.size, radius, colour, spread, opacity)
    surf.blit(img, (rect.x - spread, rect.y - spread))


# ----------------------------------------------------------- shared painting

def draw_surface(surf, rect, fill, radius=R_CTRL, border=None, width=1,
                 top_light=None):
    """A rounded control face, optionally with a lit top edge.

    The one-pixel highlight along the top is what makes a flat rectangle read
    as something raised towards the light. It is a single ``draw.line``.
    """
    pygame.draw.rect(surf, fill, rect, border_radius=radius)
    if top_light is not None and rect.h > 6:
        pygame.draw.line(surf, top_light, (rect.x + radius, rect.y + 1),
                         (rect.right - radius - 1, rect.y + 1), 1)
    if border is not None:
        pygame.draw.rect(surf, border, rect, width, border_radius=radius)


def keycap(surf, font, text, right, centery, colour=P.UI_TEXT_DIM):
    """A small key legend, as used for the sidebar's shortcut hints."""
    img = font.render(str(text), True, colour)
    box = pygame.Rect(0, 0, max(img.get_width() + 10, 18), 16)
    box.midright = (right, centery)
    draw_surface(surf, box, P.UI_WELL, 4, P.UI_LINE_SOFT)
    surf.blit(img, img.get_rect(center=(box.centerx, box.centery - 1)))
    return box


# ------------------------------------------------------------------- widgets

class Widget:
    height = 30

    def __init__(self, label=""):
        self.label = label
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.enabled = True
        self.focused = False

    def layout(self, x, y, width):
        self.rect = pygame.Rect(x, y, width, self.height)
        return self.height

    def handle(self, event, mouse):
        return False

    def draw(self, surf, fonts, mouse):
        pass

    # Shared by every control that reacts to the pointer.
    def _hovered(self, mouse):
        return self.enabled and self.rect.collidepoint(mouse)


class Heading(Widget):
    """A section label: small capitals with a hairline running off to the right."""

    height = 34

    def draw(self, surf, fonts, mouse):
        img = spaced_text(fonts.small, self.label.upper(), P.UI_TEXT_HEAD, 1)
        y = self.rect.y + 11
        tick = pygame.Rect(self.rect.x, y + 2, 3, img.get_height() - 5)
        pygame.draw.rect(surf, P.UI_ACCENT, tick, border_radius=2)
        surf.blit(img, (self.rect.x + 11, y))
        # A single rule, running from the label to the far edge. Two rules
        # (one under, one beside) made every section look boxed in.
        start = self.rect.x + 11 + img.get_width() + 12
        mid = y + img.get_height() // 2
        if start < self.rect.right - 6:
            pygame.draw.line(surf, P.UI_LINE_SOFT, (start, mid),
                             (self.rect.right, mid), 1)


class Spacer(Widget):
    def __init__(self, height=10):
        super().__init__("")
        self.height = height


class Button(Widget):
    """A push button in one of three weights.

    ``primary`` fills with the accent and so dominates a row. Setting the
    ``danger`` attribute makes a button read as destructive, without
    borrowing ``UI_WARN``, which only ever advises:

        button = Button("Delete", self.delete)
        button.danger = True

    It is an attribute rather than a constructor argument so that the
    constructor's signature stays exactly as every caller already writes it.
    """

    height = 34
    #: Set True on an instance for a destructive action.
    danger = False

    def __init__(self, label, on_click, primary=False):
        super().__init__(label)
        self.on_click = on_click
        self.primary = primary
        self._down = False

    def handle(self, event, mouse):
        if not self.enabled:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(mouse):
                self._down = True
                return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            was = self._down
            self._down = False
            if was and self.rect.collidepoint(mouse):
                self.on_click()
                return True
        return False

    def _palette(self, hover, down):
        """(fill, border, text, top highlight) for the current state."""
        if not self.enabled:
            return P.UI_RAISED_LO, P.UI_LINE_SOFT, P.UI_TEXT_MUTE, None
        if self.primary:
            if down:
                return P.UI_ACCENT_SOFT, P.UI_ACCENT, P.UI_TEXT, None
            if hover:
                return P.UI_ACCENT_HI, P.UI_ACCENT_HI, P.UI_ACCENT_INK, None
            return P.UI_ACCENT, P.UI_ACCENT_HI, P.UI_ACCENT_INK, None
        if self.danger:
            if down:
                return P.UI_DANGER_DIM, P.UI_DANGER, P.UI_TEXT, None
            if hover:
                return P.UI_DANGER_DIM, P.UI_DANGER, P.UI_TEXT, None
            return P.UI_RAISED, P.UI_DANGER_DIM, P.UI_DANGER, None
        if down:
            return P.UI_RAISED_LO, P.UI_LINE, P.UI_TEXT, None
        if hover:
            return P.UI_RAISED_HI, P.UI_TEXT_DIM, P.UI_TEXT, P.UI_LINE_HI
        return P.UI_RAISED, P.UI_LINE_HI, P.UI_TEXT, P.UI_LINE

    def draw(self, surf, fonts, mouse):
        hover = self._hovered(mouse)
        down = self._down and self.enabled
        fill, border, fg, lit = self._palette(hover, down)
        if self.focused and self.enabled:
            blit_glow(surf, self.rect, R_CTRL)
        draw_surface(surf, self.rect, fill, R_CTRL, border, 1, lit)
        font = fit_font(fonts, self.label, self.rect.w - 12)
        rect = self.rect.move(0, 1 if down else 0)
        draw_text_in(surf, font, self.label, rect, fg)


class Toggle(Widget):
    """A sliding pill switch with its label beside it."""

    height = 32
    TRACK_W = 38
    TRACK_H = 20

    def __init__(self, label, get_value, on_toggle):
        super().__init__(label)
        self.get_value = get_value
        self.on_toggle = on_toggle
        self._t = None          # animated knob position, 0 off .. 1 on
        self._last = 0

    def _track(self):
        return pygame.Rect(self.rect.x, self.rect.centery - self.TRACK_H // 2,
                           self.TRACK_W, self.TRACK_H)

    def handle(self, event, mouse):
        if (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                and self.rect.collidepoint(mouse)):
            self.on_toggle(not self.get_value())
            return True
        return False

    def _animate(self, target):
        """Ease the knob towards its end stop. No allocation, just a float."""
        now = pygame.time.get_ticks()
        if self._t is None:
            self._t = target
            self._last = now
            return self._t
        dt = min(max(now - self._last, 0), 100) / 1000.0
        self._last = now
        self._t += (target - self._t) * min(dt * 14.0, 1.0)
        if abs(self._t - target) < 0.01:
            self._t = target
        return self._t

    def draw(self, surf, fonts, mouse):
        on = bool(self.get_value())
        hover = self._hovered(mouse)
        t = self._animate(1.0 if on else 0.0)
        track = self._track()
        radius = track.h // 2

        if not self.enabled:
            fill, edge = P.UI_RAISED_LO, P.UI_LINE_SOFT
            knob = P.UI_TEXT_MUTE
            fg = P.UI_TEXT_MUTE
            if on:                       # still reads as on, just inert
                fill, edge = P.UI_ACCENT_MUTE, P.UI_ACCENT_DIM
        elif on:
            fill = P.UI_ACCENT_HI if hover else P.UI_ACCENT
            edge, knob, fg = fill, P.UI_ACCENT_INK, P.UI_TEXT
        else:
            fill = P.UI_RAISED_HI if hover else P.UI_RAISED
            edge = P.UI_TEXT_DIM if hover else P.UI_LINE_HI
            knob = P.UI_TEXT if hover else P.UI_TEXT_HEAD
            fg = P.UI_TEXT if hover else P.UI_TEXT_DIM

        if self.focused and self.enabled:
            blit_glow(surf, track, radius)
        pygame.draw.rect(surf, fill, track, border_radius=radius)
        pygame.draw.rect(surf, edge, track, 1, border_radius=radius)

        kr = radius - 3
        left = track.x + radius
        cx = int(left + (track.w - radius * 2) * t)
        lit = on and self.enabled
        if lit:
            # A pale knob on the accent track is only 1.66:1, so the knob is
            # given a dark rim: that edge is what makes it a distinct part.
            pygame.draw.circle(surf, P.UI_KNOB, (cx, track.centery), kr + 1)
            pygame.draw.circle(surf, P.UI_ACCENT_INK, (cx, track.centery),
                               kr + 1, 1)
        else:
            pygame.draw.circle(surf, knob, (cx, track.centery), kr)

        draw_text(surf, fonts.body, self.label,
                  (track.right + 12, self.rect.centery - 9), fg)


class Slider(Widget):
    """Label and value on one line, a filled track and a grab handle below."""

    height = 44
    TRACK_H = 6

    def __init__(self, label, get_value, on_change, lo=0.0, hi=1.0, fmt="{:.2f}"):
        super().__init__(label)
        self.get_value = get_value
        self.on_change = on_change
        self.lo = lo
        self.hi = hi
        self.fmt = fmt
        self.dragging = False

    def _track(self):
        return pygame.Rect(self.rect.x, self.rect.y + 27, self.rect.w, self.TRACK_H)

    def _set_from_mouse(self, mouse):
        track = self._track()
        t = (mouse[0] - track.x) / max(track.w, 1)
        t = min(max(t, 0.0), 1.0)
        self.on_change(self.lo + t * (self.hi - self.lo))

    def handle(self, event, mouse):
        hit = pygame.Rect(self.rect.x, self.rect.y + 18, self.rect.w, 24)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if hit.collidepoint(mouse):
                self.dragging = True
                self._set_from_mouse(mouse)
                return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.dragging:
                self.dragging = False
                return True
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self._set_from_mouse(mouse)
            return True
        return False

    def draw(self, surf, fonts, mouse):
        value = float(self.get_value())
        t = (value - self.lo) / max(self.hi - self.lo, 1e-9)
        t = min(max(t, 0.0), 1.0)
        track = self._track()
        hot = pygame.Rect(self.rect.x, self.rect.y + 18, self.rect.w, 24)
        hover = self.enabled and (hot.collidepoint(mouse)
                                  or self.rect.collidepoint(mouse))
        live = self.dragging or hover

        # Label, then the value in its own well so the digits stay scannable.
        label_fg = P.UI_TEXT if self.enabled else P.UI_TEXT_MUTE
        draw_text(surf, fonts.body, self.label, (self.rect.x, self.rect.y + 1),
                  label_fg)
        text = self.fmt.format(value)
        img = fonts.num.render(text, True,
                               P.UI_ACCENT if self.dragging else
                               (P.UI_TEXT if live else P.UI_TEXT_DIM))
        pill = pygame.Rect(0, 0, img.get_width() + 14, 20)
        pill.topright = (self.rect.right, self.rect.y)
        draw_surface(surf, pill, P.UI_WELL, R_INNER,
                     P.UI_ACCENT_DIM if self.dragging else P.UI_LINE)
        surf.blit(img, img.get_rect(center=(pill.centerx, pill.centery - 1)))

        # Track: filled to the handle, muted beyond it.
        radius = self.TRACK_H // 2
        pygame.draw.rect(surf, P.UI_TRACK, track, border_radius=radius)
        cx = track.x + int(track.w * t)
        fill_w = max(0, cx - track.x)
        if fill_w > 1:
            filled = pygame.Rect(track.x, track.y, fill_w, track.h)
            pygame.draw.rect(surf, P.UI_ACCENT if self.enabled else P.UI_TEXT_MUTE,
                             filled, border_radius=radius)

        if not self.enabled:
            pygame.draw.circle(surf, P.UI_RAISED, (cx, track.centery), 6)
            pygame.draw.circle(surf, P.UI_LINE_SOFT, (cx, track.centery), 6, 1)
            return

        r = 9 if self.dragging else (8 if hover else 7)
        if self.dragging or self.focused:
            blit_glow(surf, pygame.Rect(cx - r, track.centery - r, r * 2, r * 2), r)
        pygame.draw.circle(surf, P.UI_BG, (cx, track.centery), r + 1)
        pygame.draw.circle(surf, P.UI_KNOB, (cx, track.centery), r)
        pygame.draw.circle(surf, P.UI_ACCENT_HI if self.dragging else P.UI_ACCENT,
                           (cx, track.centery), r, 2)


class TextBox(Widget):
    """A labelled single-line input. Editing starts on click."""

    height = 50

    def __init__(self, label, get_value, on_commit, numeric=False, max_len=18):
        super().__init__(label)
        self.get_value = get_value
        self.on_commit = on_commit
        self.numeric = numeric
        self.max_len = max_len
        self.active = False
        self.buffer = ""

    def _field(self):
        return pygame.Rect(self.rect.x, self.rect.y + 22, self.rect.w, 28)

    def handle(self, event, mouse):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            inside = self._field().collidepoint(mouse)
            if inside and not self.active:
                self.active = True
                self.buffer = str(self.get_value())
                return True
            if not inside and self.active:
                self._commit()
                return False
        elif event.type == pygame.KEYDOWN and self.active:
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self._commit()
            elif event.key == pygame.K_ESCAPE:
                self.active = False
            elif event.key == pygame.K_BACKSPACE:
                self.buffer = self.buffer[:-1]
            elif getattr(event, "unicode", "") and len(self.buffer) < self.max_len:
                ch = event.unicode
                if not self.numeric or ch.isdigit() or (ch == "-" and not self.buffer):
                    self.buffer += ch
            return True
        return False

    def _commit(self):
        self.active = False
        text = self.buffer.strip()
        if self.numeric:
            try:
                self.on_commit(int(text))
            except ValueError:
                pass
        elif text:
            self.on_commit(text)

    def draw(self, surf, fonts, mouse):
        field = self._field()
        hover = self.enabled and field.collidepoint(mouse)
        surf.blit(spaced_text(fonts.small, self.label.upper(),
                              P.UI_ACCENT if self.active else P.UI_TEXT_DIM, 1),
                  (self.rect.x, self.rect.y + 1))

        if self.active:
            blit_glow(surf, field, R_CTRL)
            border, width = P.UI_ACCENT, 2
        elif hover:
            border, width = P.UI_TEXT_DIM, 1
        elif self.enabled:
            border, width = P.UI_LINE_HI, 1
        else:
            border, width = P.UI_LINE_SOFT, 1
        draw_surface(surf, field, P.UI_WELL, R_CTRL, border, width)

        text = self.buffer if self.active else str(self.get_value())
        font = fonts.num if self.numeric else fonts.body
        colour = P.UI_TEXT if self.enabled else P.UI_TEXT_MUTE
        img = font.render(str(text), True, colour)
        surf.blit(img, (field.x + 10, field.centery - img.get_height() // 2))
        if self.active and pygame.time.get_ticks() // 500 % 2 == 0:
            cx = field.x + 11 + img.get_width()
            pygame.draw.line(surf, P.UI_ACCENT, (cx, field.y + 6),
                             (cx, field.bottom - 6), 2)


class SegmentedControl(Widget):
    """A row of mutually exclusive options, drawn as pills in one well."""

    height = 34

    def __init__(self, label, options, get_value, on_change, labeller=None):
        super().__init__(label)
        self.options = list(options)
        self.get_value = get_value
        self.on_change = on_change
        self.labeller = labeller or (lambda v: str(v).title())

    def _cells(self):
        n = max(len(self.options), 1)
        w = self.rect.w / n
        return [
            (self.options[i], pygame.Rect(int(self.rect.x + i * w), self.rect.y,
                                          int(w) - 2, self.rect.h))
            for i in range(n)
        ]

    def handle(self, event, mouse):
        if not self.enabled:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for value, rect in self._cells():
                if rect.collidepoint(mouse):
                    self.on_change(value)
                    return True
        return False

    def draw(self, surf, fonts, mouse):
        current = self.get_value()
        cells = self._cells()
        if not cells:
            return
        # The whole row sits in one recessed well; the selection is a raised
        # pill inside it. That reads as "one of these" at a glance.
        draw_surface(surf, self.rect, P.UI_WELL, R_CTRL,
                     P.UI_LINE_HI if self.enabled else P.UI_LINE_SOFT)

        # One font for the whole control, sized so the longest label fits its
        # cell. Picking per cell would leave the row looking ragged.
        widest = max((self.labeller(v) for v, _ in cells),
                     key=lambda t: fonts.body.size(t)[0], default="")
        font = fit_font(fonts, widest, cells[0][1].w - 8)
        for value, rect in cells:
            active = value == current
            hover = self.enabled and rect.collidepoint(mouse)
            pill = rect.inflate(-4, -6)
            pill.x = rect.x + 2
            if not self.enabled:
                if active:
                    draw_surface(surf, pill, P.UI_RAISED_LO, R_INNER, P.UI_LINE_SOFT)
                fg = P.UI_TEXT_MUTE
            elif active:
                if self.focused:
                    blit_glow(surf, pill, R_INNER)
                draw_surface(surf, pill, P.UI_ACCENT, R_INNER, P.UI_ACCENT_HI)
                fg = P.UI_ACCENT_INK
            elif hover:
                draw_surface(surf, pill, P.UI_RAISED_HI, R_INNER, None, 1,
                             P.UI_LINE_HI)
                fg = P.UI_TEXT
            else:
                fg = P.UI_TEXT_DIM
            draw_text_in(surf, font, self.labeller(value), pill, fg)


class RadioList(Widget):
    """One option per row. Used where a segmented row would squash the labels."""

    ROW = 30

    def __init__(self, label, options, get_value, on_change, labeller=None,
                 hints=None):
        super().__init__(label)
        self.options = list(options)
        self.get_value = get_value
        self.on_change = on_change
        self.labeller = labeller or (lambda v: str(v).title())
        self.hints = hints or {}
        self.height = self.ROW * len(self.options)

    def _rows(self):
        return [
            (value, pygame.Rect(self.rect.x, self.rect.y + i * self.ROW,
                                self.rect.w, self.ROW - 2))
            for i, value in enumerate(self.options)
        ]

    def handle(self, event, mouse):
        if not self.enabled:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for value, rect in self._rows():
                if rect.collidepoint(mouse):
                    self.on_change(value)
                    return True
        return False

    def draw(self, surf, fonts, mouse):
        current = self.get_value()
        for value, rect in self._rows():
            active = value == current
            hover = self.enabled and rect.collidepoint(mouse)
            if active and not self.enabled:
                draw_surface(surf, rect, P.UI_RAISED_LO, R_INNER)
            elif active:
                draw_surface(surf, rect, P.UI_ACCENT_SOFT, R_INNER)
                # A bar down the selected edge, so the choice is obvious even
                # at the edge of vision.
                pygame.draw.rect(surf, P.UI_ACCENT,
                                 pygame.Rect(rect.x, rect.y + 3, 3, rect.h - 6),
                                 border_radius=2)
            elif hover:
                draw_surface(surf, rect, P.UI_RAISED, R_INNER)

            cx = rect.x + 17
            if active and not self.enabled:
                pygame.draw.circle(surf, P.UI_TEXT_MUTE, (cx, rect.centery), 7, 2)
            elif active:
                pygame.draw.circle(surf, P.UI_ACCENT, (cx, rect.centery), 7)
                pygame.draw.circle(surf, P.UI_ACCENT_INK, (cx, rect.centery), 2)
            else:
                pygame.draw.circle(surf, P.UI_TEXT_DIM if hover else P.UI_LINE_HI,
                                   (cx, rect.centery), 7, 2)

            if not self.enabled:
                fg = P.UI_TEXT_MUTE
            elif active or hover:
                fg = P.UI_TEXT
            else:
                fg = P.UI_TEXT_DIM
            label = self.labeller(value)
            right = rect.right - 10
            hint = self.hints.get(value)
            img = fonts.body.render(str(label), True, fg)
            surf.blit(img, (rect.x + 32, rect.centery - img.get_height() // 2))
            if hint:
                keycap(surf, fonts.num_tiny, hint, right, rect.centery,
                       P.UI_ACCENT if (active and self.enabled) else fg)
