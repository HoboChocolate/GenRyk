"""The panel that opens when you close a border and make a country.

Everything shown here is measured from the world, not stored on the country:
the biome mix, the size relative to the continent and the facts are all read
off the simulation when the panel opens. Only the name and the notes are
really the user's, and only those get saved.
"""

import pygame

from .. import countries as C
from ..render import palette as P
from .widgets import Button, draw_text, draw_text_in

PAD = 20
FIELD_H = 34
BUTTON_H = 34
HINT_H = 24
ROW = 26
BIOME_LABEL_W = 196
MAX_W = 560
MAX_H = 640


def _ellipsise(font, text, width):
    """Trim text to fit a width, ending in an ellipsis rather than mid-word."""
    if font.size(text)[0] <= width:
        return text
    while text and font.size(text + "...")[0] > width:
        text = text[:-1]
    return text.rstrip() + "..."


class _Field:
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

    def lines(self):
        return [self.value]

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


class _Area(_Field):
    """A small multi-line notes box."""

    multiline = True

    def __init__(self, label, value="", max_len=400, rows=4, placeholder=""):
        super().__init__(label, value, max_len, placeholder)
        self.rows = rows

    def newline(self):
        if len(self.value) < self.max_len:
            self.value += "\n"

    def lines(self):
        return self.value.split("\n")

    def draw(self, surf, fonts, mouse):
        draw_text(surf, fonts.small, self.label.upper(),
                  (self.rect.x, self.rect.y - 18), P.UI_TEXT_DIM)
        pygame.draw.rect(surf, P.UI_BG, self.rect, border_radius=5)
        pygame.draw.rect(surf, P.UI_ACCENT if self.focused else P.UI_LINE,
                         self.rect, 2 if self.focused else 1, border_radius=5)

        rows = self.lines()
        if not self.value and not self.focused:
            draw_text(surf, fonts.small, self.placeholder,
                      (self.rect.x + 10, self.rect.y + 8), P.UI_TEXT_DIM)
            return
        y = self.rect.y + 8
        for i, line in enumerate(rows[-self.rows:]):
            shown = line
            if i == len(rows[-self.rows:]) - 1 and self.focused \
                    and pygame.time.get_ticks() // 500 % 2 == 0:
                shown += "|"
            draw_text(surf, fonts.small, shown, (self.rect.x + 10, y))
            y += 20


class CountryPanel:
    def __init__(self, app, country, world, is_new=False):
        self.app = app
        self.country = country
        self.is_new = is_new
        self.stats = C.measure(country, world)

        self.name = _Field("Name", country.name, placeholder="Name this country")
        self.notes = _Area("Notes", country.notes, rows=4,
                           placeholder="Anything you want to remember about it")
        self.fields = [self.name, self.notes]
        self.name.focused = True

        self.buttons = [
            Button("Save", self.save, primary=True),
            Button("Delete", self.delete),
            Button("Cancel", self.cancel),
        ]
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.closed = False
        self._shade = None

    # ---------------------------------------------------------------- layout
    def layout(self, view):
        width = min(MAX_W, view.w - 60)
        facts = self.stats.get("facts", [])
        biomes = self.stats.get("biomes", [])[:5]
        notes_h = 20 * self.notes.rows + 12

        height = (PAD * 2 + 34                   # title
                  + 22 + FIELD_H + 18            # name
                  + 26                           # size line
                  + 22 + len(biomes) * ROW + 12  # biome bars
                  + len(facts) * 22 + 16         # facts
                  + 22 + notes_h                 # notes
                  + HINT_H + BUTTON_H)           # hint and buttons
        height = min(height, min(MAX_H, view.h - 40))
        self.rect = pygame.Rect(0, 0, width, height)
        self.rect.center = view.center

        x = self.rect.x + PAD
        inner = width - PAD * 2

        # Buttons, hint and notes are placed from the bottom up, so the hint
        # can never end up drawn over the notes box when content above grows.
        button_y = self.rect.bottom - PAD - BUTTON_H
        self._hint_y = button_y - HINT_H
        self.notes.rect = pygame.Rect(x, self._hint_y - 6 - notes_h, inner, notes_h)

        y = self.rect.y + PAD + 34 + 22
        self.name.rect = pygame.Rect(x, y, inner, FIELD_H)
        y += FIELD_H + 20

        self._size_y = y
        y += 26

        self._biome_y = y + 22
        y = self._biome_y + len(biomes) * ROW + 12
        self._facts_y = y

        bw = (inner - 16) // 3
        for i, b in enumerate(self.buttons):
            b.height = BUTTON_H
            b.rect = pygame.Rect(x + i * (bw + 8), button_y, bw, BUTTON_H)

    # ---------------------------------------------------------------- actions
    def _focus(self, field):
        for f in self.fields:
            f.focused = f is field

    def save(self):
        self.country.name = self.name.value.strip()
        self.country.notes = self.notes.value.strip()
        self.app.commit_country(self.country, self.is_new)
        self.closed = True

    def delete(self):
        self.app.remove_country(self.country)
        self.closed = True

    def cancel(self):
        if self.is_new:
            # A country that was never named is just an abandoned outline.
            self.app.remove_country(self.country)
        self.closed = True

    # ----------------------------------------------------------------- events
    def handle(self, event, mouse):
        """The panel is modal: it consumes every event while it is open."""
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
                if focused is self.notes:
                    self.notes.newline()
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
        self.layout(view)

        # Built once per size: the dim is constant, and a fresh per-pixel-alpha
        # surface every frame is megabytes of allocation for an unchanging wash.
        if self._shade is None or self._shade.get_size() != view.size:
            self._shade = pygame.Surface(view.size, pygame.SRCALPHA)
            self._shade.fill((10, 12, 16, 170))
        screen.blit(self._shade, view.topleft)

        pygame.draw.rect(screen, P.UI_PANEL, self.rect, border_radius=8)
        pygame.draw.rect(screen, self.country.colour, self.rect, 2, border_radius=8)

        x = self.rect.x + PAD
        inner = self.rect.w - PAD * 2

        swatch = pygame.Rect(x, self.rect.y + PAD + 6, 14, 14)
        pygame.draw.rect(screen, self.country.colour, swatch, border_radius=3)
        title = self.country.name or ("New country" if self.is_new else "Country")
        draw_text(screen, fonts.head, title, (x + 24, self.rect.y + PAD))

        self.name.draw(screen, fonts, mouse)

        draw_text(screen, fonts.body, C.describe_size(self.stats),
                  (x, self._size_y), P.UI_ACCENT)

        biomes = self.stats.get("biomes", [])[:5]
        if biomes:
            draw_text(screen, fonts.small, "MADE OF",
                      (x, self._biome_y - 18), P.UI_TEXT_DIM)
        bar_x = x + BIOME_LABEL_W
        bar_w = inner - BIOME_LABEL_W - 48
        for i, (name, bid, share) in enumerate(biomes):
            y = self._biome_y + i * ROW
            draw_text(screen, fonts.small, _ellipsise(fonts.small, name,
                                                      BIOME_LABEL_W - 12),
                      (x, y + 3))
            track = pygame.Rect(bar_x, y + 6, bar_w, 10)
            pygame.draw.rect(screen, P.UI_PANEL_ALT, track, border_radius=5)
            fill = pygame.Rect(bar_x, y + 6, max(2, int(bar_w * share)), 10)
            pygame.draw.rect(screen, P.BIOME_COLOURS.get(bid, P.UI_ACCENT),
                             fill, border_radius=5)
            draw_text(screen, fonts.small, f"{share * 100:.0f}%",
                      (self.rect.right - PAD, y + 3), P.UI_TEXT_DIM, right=True)

        for i, fact in enumerate(self.stats.get("facts", [])):
            y = self._facts_y + i * 22
            pygame.draw.circle(screen, self.country.colour, (x + 4, y + 9), 3)
            draw_text(screen, fonts.small, fact, (x + 16, y + 1))

        self.notes.draw(screen, fonts, mouse)
        for b in self.buttons:
            b.draw(screen, fonts, mouse)

        hint = "Tab switches field  ·  Enter saves  ·  Esc cancels"
        draw_text(screen, fonts.tiny, hint, (self.rect.centerx, self._hint_y + 6),
                  P.UI_TEXT_DIM, centre=True)
