"""Shared furniture for the modal detail panels.

The country panel and the capital panel are the same shape: a title, a name to
fill in, a line of summary, a body of measured facts, somewhere to write notes,
and three buttons. Only the body differs, so everything else lives here and a
panel subclasses this to supply its own middle.

The panel is a floating card: a cached drop shadow underneath, a header band
with the country's colour across its top edge, a hairline under the header and
generous padding throughout. Both the shadow and the dimming wash behind it
are built once per size and reused - neither is rebuilt per frame.
"""

import pygame

from ..render import palette as P
from .widgets import (R_CARD, R_CTRL, Button, blit_glow, draw_surface,
                      draw_text, shadow_surface, spaced_text)

PAD = 20
FIELD_H = 34
BUTTON_H = 34
HINT_H = 24
MAX_W = 600
MAX_H = 720

#: The header band's height below the top padding. This is the old literal 34
#: given a name - the chrome's vertical cost is unchanged by the restyle, so a
#: panel laid out against the old numbers still lands on the same pixels.
HEADER_H = 34
#: Buttons whose label says they take something away. They are styled as
#: destructive so they cannot be mistaken for the save button beside them.
DESTRUCTIVE = {"delete", "remove", "clear", "discard", "reset"}
#: How much wider the primary button is than the rest of the row.
PRIMARY_WEIGHT = 1.4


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

    # The label and the well look the same for a field and a notes area, so
    # both are drawn here and the area only overrides its contents.
    def _draw_frame(self, surf, fonts, mouse):
        hover = self.rect.collidepoint(mouse)
        surf.blit(spaced_text(fonts.small, self.label.upper(),
                              P.UI_ACCENT if self.focused else P.UI_TEXT_DIM, 1),
                  (self.rect.x, self.rect.y - 21))
        if self.focused:
            blit_glow(surf, self.rect, R_CTRL)
            border, width = P.UI_ACCENT, 2
        else:
            border, width = (P.UI_TEXT_DIM if hover else P.UI_LINE_HI), 1
        draw_surface(surf, self.rect, P.UI_WELL, R_CTRL, border, width)

    def _caret(self, surf, x, top, bottom):
        if self.focused and pygame.time.get_ticks() // 500 % 2 == 0:
            pygame.draw.line(surf, P.UI_ACCENT, (x, top), (x, bottom), 2)

    def draw(self, surf, fonts, mouse):
        self._draw_frame(surf, fonts, mouse)
        text, colour = self.value, P.UI_TEXT
        if not text and not self.focused:
            text, colour = self.placeholder, P.UI_TEXT_MUTE
        img = fonts.body.render(str(text), True, colour)
        surf.blit(img, (self.rect.x + 11,
                        self.rect.centery - img.get_height() // 2))
        self._caret(surf, self.rect.x + 12 + (img.get_width() if self.value else 0),
                    self.rect.y + 7, self.rect.bottom - 7)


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
        self._draw_frame(surf, fonts, mouse)
        if not self.value and not self.focused:
            draw_text(surf, fonts.small, self.placeholder,
                      (self.rect.x + 11, self.rect.y + 8), P.UI_TEXT_MUTE)
            return
        rows = self.value.split("\n")[-self.rows:]
        y = self.rect.y + 8
        for i, line in enumerate(rows):
            img = fonts.small.render(line, True, P.UI_TEXT)
            surf.blit(img, (self.rect.x + 11, y))
            if i == len(rows) - 1:
                self._caret(surf, self.rect.x + 12 + img.get_width(), y + 1, y + 17)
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
        self._shade_key = None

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
    def _layout_buttons(self, x, inner, button_y):
        """Lay the row out, giving the primary action the most room.

        A button whose label says it destroys something is marked as such, so
        Save and Delete can never be confused for one another.
        """
        if not self.buttons:
            return
        for b in self.buttons:
            b.height = BUTTON_H
            if b.label.strip().lower() in DESTRUCTIVE:
                b.danger = True
        weights = [PRIMARY_WEIGHT if b.primary else 1.0 for b in self.buttons]
        gap = 8
        space = inner - gap * (len(self.buttons) - 1)
        total = sum(weights)
        widths = [int(space * w / total) for w in weights]
        widths[-1] = space - sum(widths[:-1])     # absorb the rounding
        bx = x
        for b, w in zip(self.buttons, widths):
            b.rect = pygame.Rect(bx, button_y, w, BUTTON_H)
            bx += w + gap

    def layout(self, view, fonts):
        width = min(MAX_W, view.w - 60)
        notes_h = 20 * self.notes.rows + 12
        height = (PAD * 2 + HEADER_H            # title
                  + 22 + FIELD_H + 20           # name
                  + 26                          # summary line
                  + self.body_height(fonts)
                  + 22 + notes_h                # notes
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

        self._head_bottom = self.rect.y + PAD + HEADER_H - 4
        y = self.rect.y + PAD + HEADER_H + 22
        self.name.rect = pygame.Rect(x, y, inner, FIELD_H)
        y += FIELD_H + 20
        self._sub_y = y
        y += 26
        self.layout_body(x, y, inner, fonts)

        self._layout_buttons(x, inner, button_y)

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
    def _backdrop(self, view):
        """The dimming wash with the card's shadow already baked into it.

        Both parts are fixed for a given window size and card size, so they
        are composed once and kept. Blitting one surface a frame instead of
        two halves what a modal panel costs to draw, and nothing per-pixel is
        built while the panel is open.
        """
        key = (tuple(view.size), tuple(self.rect.size),
               self.rect.x - view.x, self.rect.y - view.y)
        if self._shade is None or self._shade_key != key:
            shade = pygame.Surface(view.size, pygame.SRCALPHA)
            shade.fill((*P.UI_SHADOW, 162))
            spread = 20
            shade.blit(shadow_surface(self.rect.size, R_CARD, spread, 165, 10),
                       (self.rect.x - view.x - spread,
                        self.rect.y - view.y - spread))
            self._shade = shade
            self._shade_key = key
        return self._shade

    def _draw_card(self, screen, fonts):
        """The card itself: body, header band and accent edge."""
        pygame.draw.rect(screen, P.UI_PANEL, self.rect, border_radius=R_CARD)

        header = pygame.Rect(self.rect.x, self.rect.y, self.rect.w,
                             PAD + HEADER_H - 4)
        pygame.draw.rect(screen, P.UI_PANEL_ALT, header,
                         border_top_left_radius=R_CARD,
                         border_top_right_radius=R_CARD)
        # The country's own colour, as a strip along the top of the card.
        pygame.draw.rect(screen, self.accent,
                         pygame.Rect(self.rect.x, self.rect.y, self.rect.w, 5),
                         border_top_left_radius=R_CARD,
                         border_top_right_radius=R_CARD)
        pygame.draw.line(screen, P.UI_LINE, (self.rect.x, header.bottom),
                         (self.rect.right - 1, header.bottom), 1)
        pygame.draw.rect(screen, P.UI_LINE, self.rect, 1, border_radius=R_CARD)

        x = self.rect.x + PAD
        swatch = pygame.Rect(x, 0, 12, 12)
        swatch.centery = header.centery + 3
        pygame.draw.rect(screen, self.accent, swatch, border_radius=3)
        img = fonts.head.render(str(self.title()), True, P.UI_TEXT)
        screen.blit(img, (x + 22, swatch.centery - img.get_height() // 2))

    def draw(self, screen, fonts, mouse, view):
        self.layout(view, fonts)

        # Built once per size: a fresh per-pixel-alpha surface every frame is
        # megabytes of allocation for a wash that never changes.
        screen.blit(self._backdrop(view), view.topleft)

        self._draw_card(screen, fonts)

        x = self.rect.x + PAD
        self.name.draw(screen, fonts, mouse)

        # The summary line, set in the accent and preceded by a small rule so
        # it reads as a caption on the name above it rather than stray text.
        sub = str(self.subtitle())
        if sub:
            img = fonts.body.render(sub, True, P.UI_ACCENT)
            pygame.draw.rect(screen, P.UI_ACCENT,
                             pygame.Rect(x, self._sub_y + 3, 3,
                                         img.get_height() - 5), border_radius=2)
            screen.blit(img, (x + 11, self._sub_y))

        # A subclass sizes its own body through body_height(). If one ever
        # asks for more room than the card can give - the height is clamped to
        # MAX_H and to the window - clip it to its band so it is cut off
        # cleanly instead of printing over the notes box below.
        # The band runs to exactly where layout() reserves the notes label,
        # so a body that fits is never touched.
        top = self._sub_y - 4
        band = pygame.Rect(self.rect.x + 1, top, self.rect.w - 2,
                           max(0, self.notes.rect.y - 22 - top))
        previous = screen.get_clip()
        screen.set_clip(band.clip(previous) if previous else band)
        self.draw_body(screen, fonts, mouse)
        screen.set_clip(previous)
        self.notes.draw(screen, fonts, mouse)
        for b in self.buttons:
            b.draw(screen, fonts, mouse)

        hint = "Tab switches field  ·  Enter saves  ·  Esc cancels"
        draw_text(screen, fonts.tiny, hint,
                  (self.rect.centerx, self._hint_y + 4), P.UI_TEXT_DIM,
                  centre=True)
