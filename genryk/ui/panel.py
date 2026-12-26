"""Shared furniture for the modal detail panels.

The country panel and the capital panel are the same shape: a title, a name to
fill in, a line of summary, a body of measured facts, somewhere to write notes,
and three buttons. Only the body differs, so everything else lives here and a
panel subclasses this to supply its own middle.
"""

import pygame

from ..render import palette as P
from .widgets import Button, draw_text

PAD = 20
FIELD_H = 34
BUTTON_H = 34
HINT_H = 24
MAX_W = 560
MAX_H = 660


def ellipsise(font, text, width):
    """Trim text to fit a width, ending in an ellipsis rather than mid-word."""
    if font.size(text)[0] <= width:
        return text
    while text and font.size(text + "...")[0] > width:
        text = text[:-1]
    return text.rstrip() + "..."


class Field:
    """A one-line text box that is edited while it has focus."""

    multiline = False

    def __init__(self, label, value="", max_len=40, placeholder=""):
        self.label = label
        self.value = value
        self.max_len = max_len
        self.placeholder = placeholder
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.focused = False

    def insert(self, char):
        if len(self.value) < self.max_len:
            self.value += char

    def backspace(self):
        self.value = self.value[:-1]

    def draw(self, surf, fonts, mouse):
        draw_text(surf, fonts.small, self.label.upper(),
                  (self.rect.x, self.rect.y - 18), P.UI_TEXT_DIM)
        pygame.draw.rect(surf, P.UI_BG, self.rect, border_radius=5)
        pygame.draw.rect(surf, P.UI_ACCENT if self.focused else P.UI_LINE,
                         self.rect, 2 if self.focused else 1, border_radius=5)
        text = self.value
        colour = P.UI_TEXT
        if not text and not self.focused:
            text, colour = self.placeholder, P.UI_TEXT_DIM
        if self.focused and pygame.time.get_ticks() // 500 % 2 == 0:
            text += "|"
        draw_text(surf, fonts.body, text, (self.rect.x + 10, self.rect.y + 7), colour)


class Area(Field):
    """A small multi-line notes box."""

    multiline = True

    def __init__(self, label, value="", max_len=400, rows=3, placeholder=""):
        super().__init__(label, value, max_len, placeholder)
        self.rows = rows

    def newline(self):
        if len(self.value) < self.max_len:
            self.value += "\n"

    def draw(self, surf, fonts, mouse):
        draw_text(surf, fonts.small, self.label.upper(),
                  (self.rect.x, self.rect.y - 18), P.UI_TEXT_DIM)
        pygame.draw.rect(surf, P.UI_BG, self.rect, border_radius=5)
        pygame.draw.rect(surf, P.UI_ACCENT if self.focused else P.UI_LINE,
                         self.rect, 2 if self.focused else 1, border_radius=5)
        if not self.value and not self.focused:
            draw_text(surf, fonts.small, self.placeholder,
                      (self.rect.x + 10, self.rect.y + 8), P.UI_TEXT_DIM)
            return
        rows = self.value.split("\n")[-self.rows:]
        y = self.rect.y + 8
        for i, line in enumerate(rows):
            shown = line
            if i == len(rows) - 1 and self.focused \
                    and pygame.time.get_ticks() // 500 % 2 == 0:
                shown += "|"
            draw_text(surf, fonts.small, shown, (self.rect.x + 10, y))
            y += 20


class PanelBase:
    """A modal panel. Subclasses supply the title, summary line and body."""

    notes_rows = 3

    def __init__(self, app, accent, name_value="", notes_value="",
                 name_placeholder="", notes_placeholder=""):
        self.app = app
        self.accent = accent
        self.closed = False
        self.rect = pygame.Rect(0, 0, 0, 0)
        self._shade = None

        self.name = Field("Name", name_value, placeholder=name_placeholder)
        self.notes = Area("Notes", notes_value, rows=self.notes_rows,
                          placeholder=notes_placeholder)
        self.fields = [self.name, self.notes]
        self.name.focused = True
        self.buttons = []

    # -------------------------------------------------------- for subclasses
    def title(self):
        return ""

    def subtitle(self):
        return ""

    def body_height(self, fonts):
        return 0

    def layout_body(self, x, y, inner, fonts):
        pass

    def draw_body(self, screen, fonts, mouse):
        pass

    def save(self):
        self.closed = True

    def cancel(self):
        self.closed = True

    # ----------------------------------------------------------------- layout
    def layout(self, view, fonts):
        width = min(MAX_W, view.w - 60)
        notes_h = 20 * self.notes.rows + 12
        height = (PAD * 2 + 34                 # title
                  + 22 + FIELD_H + 20          # name
                  + 26                         # summary line
                  + self.body_height(fonts)
                  + 22 + notes_h               # notes
                  + HINT_H + BUTTON_H)
        height = min(height, min(MAX_H, view.h - 40))
        self.rect = pygame.Rect(0, 0, width, height)
        self.rect.center = view.center

        x = self.rect.x + PAD
        inner = width - PAD * 2

        # Buttons, hint and notes are placed from the bottom up so a growing
        # body can never push them over one another.
        button_y = self.rect.bottom - PAD - BUTTON_H
        self._hint_y = button_y - HINT_H
        self.notes.rect = pygame.Rect(x, self._hint_y - 6 - notes_h, inner, notes_h)

        y = self.rect.y + PAD + 34 + 22
        self.name.rect = pygame.Rect(x, y, inner, FIELD_H)
        y += FIELD_H + 20
        self._sub_y = y
        y += 26
        self.layout_body(x, y, inner, fonts)

        count = max(len(self.buttons), 1)
        bw = (inner - 8 * (count - 1)) // count
        for i, b in enumerate(self.buttons):
            b.height = BUTTON_H
            b.rect = pygame.Rect(x + i * (bw + 8), button_y, bw, BUTTON_H)

    # ----------------------------------------------------------------- events
    def _focus(self, field):
        for f in self.fields:
            f.focused = f is field

    def handle(self, event, mouse):
        """Modal: every event is consumed while the panel is open."""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for f in self.fields:
                if f.rect.collidepoint(mouse):
                    self._focus(f)
                    break
        for b in self.buttons:
            if b.handle(event, mouse):
                return True

        if event.type == pygame.KEYDOWN:
            focused = next((f for f in self.fields if f.focused), None)
            if event.key == pygame.K_ESCAPE:
                self.cancel()
            elif event.key == pygame.K_TAB:
                idx = self.fields.index(focused) if focused else -1
                self._focus(self.fields[(idx + 1) % len(self.fields)])
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                if focused is not None and focused.multiline:
                    focused.newline()
                else:
                    self.save()
            elif event.key == pygame.K_BACKSPACE:
                if focused:
                    focused.backspace()
            elif focused:
                char = getattr(event, "unicode", "")
                if char and char.isprintable():
                    focused.insert(char)
        return True

    # ---------------------------------------------------------------- drawing
    def draw(self, screen, fonts, mouse, view):
        self.layout(view, fonts)

        # Built once per size: a fresh per-pixel-alpha surface every frame is
        # megabytes of allocation for a wash that never changes.
        if self._shade is None or self._shade.get_size() != view.size:
            self._shade = pygame.Surface(view.size, pygame.SRCALPHA)
            self._shade.fill((10, 12, 16, 170))
        screen.blit(self._shade, view.topleft)

        pygame.draw.rect(screen, P.UI_PANEL, self.rect, border_radius=8)
        pygame.draw.rect(screen, self.accent, self.rect, 2, border_radius=8)

        x = self.rect.x + PAD
        swatch = pygame.Rect(x, self.rect.y + PAD + 6, 14, 14)
        pygame.draw.rect(screen, self.accent, swatch, border_radius=3)
        draw_text(screen, fonts.head, self.title(), (x + 24, self.rect.y + PAD))

        self.name.draw(screen, fonts, mouse)
        draw_text(screen, fonts.body, self.subtitle(), (x, self._sub_y), P.UI_ACCENT)
        self.draw_body(screen, fonts, mouse)
        self.notes.draw(screen, fonts, mouse)
        for b in self.buttons:
            b.draw(screen, fonts, mouse)

        draw_text(screen, fonts.tiny,
                  "Tab switches field  ·  Enter saves  ·  Esc cancels",
                  (self.rect.centerx, self._hint_y + 6), P.UI_TEXT_DIM, centre=True)
