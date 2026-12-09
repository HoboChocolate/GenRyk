"""A small hand-rolled widget set. Keeps pygame as the only UI dependency."""

import pygame

from ..render import palette as P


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


class Widget:
    height = 30

    def __init__(self, label=""):
        self.label = label
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.enabled = True

    def layout(self, x, y, width):
        self.rect = pygame.Rect(x, y, width, self.height)
        return self.height

    def handle(self, event, mouse):
        return False

    def draw(self, surf, fonts, mouse):
        pass


class Heading(Widget):
    height = 34

    def draw(self, surf, fonts, mouse):
        y = self.rect.bottom - 13
        draw_text(surf, fonts.small, self.label.upper(),
                  (self.rect.x, self.rect.y + 8), P.UI_TEXT_DIM)
        pygame.draw.line(surf, P.UI_LINE, (self.rect.x, y + 14),
                         (self.rect.right, y + 14), 1)


class Spacer(Widget):
    def __init__(self, height=10):
        super().__init__("")
        self.height = height


class Button(Widget):
    height = 34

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

    def draw(self, surf, fonts, mouse):
        hover = self.rect.collidepoint(mouse) and self.enabled
        if self.primary:
            bg = P.UI_ACCENT if hover else P.UI_ACCENT_DIM
            fg = (18, 22, 28) if hover else P.UI_TEXT
        else:
            bg = P.UI_PANEL_ALT if hover else P.UI_PANEL
            fg = P.UI_TEXT if self.enabled else P.UI_TEXT_DIM
        if self._down:
            bg = P.UI_ACCENT_DIM
        pygame.draw.rect(surf, bg, self.rect, border_radius=5)
        pygame.draw.rect(surf, P.UI_LINE, self.rect, 1, border_radius=5)
        font = fit_font(fonts, self.label, self.rect.w - 12)
        draw_text_in(surf, font, self.label, self.rect, fg)


class Toggle(Widget):
    height = 30

    def __init__(self, label, get_value, on_toggle):
        super().__init__(label)
        self.get_value = get_value
        self.on_toggle = on_toggle

    def handle(self, event, mouse):
        if (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                and self.rect.collidepoint(mouse)):
            self.on_toggle(not self.get_value())
            return True
        return False

    def draw(self, surf, fonts, mouse):
        on = bool(self.get_value())
        box = pygame.Rect(self.rect.x, self.rect.y + 5, 34, 19)
        pygame.draw.rect(surf, P.UI_ACCENT_DIM if on else P.UI_PANEL_ALT, box,
                         border_radius=10)
        pygame.draw.rect(surf, P.UI_LINE, box, 1, border_radius=10)
        knob_x = box.right - 9 if on else box.x + 9
        pygame.draw.circle(surf, P.UI_ACCENT if on else P.UI_TEXT_DIM,
                           (knob_x, box.centery), 7)
        draw_text(surf, fonts.body, self.label, (box.right + 12, self.rect.y + 5))


class Slider(Widget):
    height = 44

    def __init__(self, label, get_value, on_change, lo=0.0, hi=1.0, fmt="{:.2f}"):
        super().__init__(label)
        self.get_value = get_value
        self.on_change = on_change
        self.lo = lo
        self.hi = hi
        self.fmt = fmt
        self.dragging = False

    def _track(self):
        return pygame.Rect(self.rect.x, self.rect.y + 27, self.rect.w, 6)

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
        draw_text(surf, fonts.body, self.label, (self.rect.x, self.rect.y + 2))
        draw_text(surf, fonts.small, self.fmt.format(value),
                  (self.rect.right, self.rect.y + 5), P.UI_TEXT_DIM, right=True)
        track = self._track()
        pygame.draw.rect(surf, P.UI_PANEL_ALT, track, border_radius=3)
        filled = pygame.Rect(track.x, track.y, int(track.w * t), track.h)
        pygame.draw.rect(surf, P.UI_ACCENT_DIM, filled, border_radius=3)
        cx = track.x + int(track.w * t)
        pygame.draw.circle(surf, P.UI_ACCENT, (cx, track.centery), 8)
        pygame.draw.circle(surf, (18, 20, 26), (cx, track.centery), 8, 1)


class TextBox(Widget):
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
        return pygame.Rect(self.rect.x, self.rect.y + 22, self.rect.w, 26)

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
        draw_text(surf, fonts.body, self.label, (self.rect.x, self.rect.y))
        field = self._field()
        pygame.draw.rect(surf, P.UI_BG, field, border_radius=4)
        pygame.draw.rect(surf, P.UI_ACCENT if self.active else P.UI_LINE,
                         field, 1, border_radius=4)
        text = self.buffer if self.active else str(self.get_value())
        if self.active and pygame.time.get_ticks() // 500 % 2 == 0:
            text += "|"
        draw_text(surf, fonts.body, text, (field.x + 7, field.y + 4))


class SegmentedControl(Widget):
    """A row of mutually exclusive options."""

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
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for value, rect in self._cells():
                if rect.collidepoint(mouse):
                    self.on_change(value)
                    return True
        return False

    def draw(self, surf, fonts, mouse):
        current = self.get_value()
        cells = self._cells()
        # One font for the whole control, sized so the longest label fits its
        # cell. Picking per cell would leave the row looking ragged.
        widest = max((self.labeller(v) for v, _ in cells),
                     key=lambda t: fonts.body.size(t)[0], default="")
        font = fit_font(fonts, widest, cells[0][1].w - 8) if cells else fonts.body
        for value, rect in cells:
            active = value == current
            hover = rect.collidepoint(mouse)
            bg = P.UI_ACCENT_DIM if active else (P.UI_PANEL_ALT if hover else P.UI_PANEL)
            pygame.draw.rect(surf, bg, rect, border_radius=5)
            pygame.draw.rect(surf, P.UI_LINE, rect, 1, border_radius=5)
            draw_text_in(surf, font, self.labeller(value), rect,
                         P.UI_TEXT if active else P.UI_TEXT_DIM)


class RadioList(Widget):
    """One option per row. Used where a segmented row would squash the labels."""

    ROW = 27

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
            hover = rect.collidepoint(mouse)
            if active or hover:
                pygame.draw.rect(surf, P.UI_ACCENT_DIM if active else P.UI_PANEL_ALT,
                                 rect, border_radius=4)
            cx = rect.x + 13
            pygame.draw.circle(surf, P.UI_ACCENT if active else P.UI_LINE,
                               (cx, rect.centery), 6, 0 if active else 1)
            if active:
                pygame.draw.circle(surf, P.UI_PANEL, (cx, rect.centery), 2)
            draw_text(surf, fonts.body, self.labeller(value),
                      (rect.x + 28, rect.centery - 8),
                      P.UI_TEXT if active else P.UI_TEXT_DIM)
            hint = self.hints.get(value)
            if hint:
                draw_text(surf, fonts.tiny, hint, (rect.right - 8, rect.centery - 6),
                          P.UI_TEXT_DIM, right=True)
