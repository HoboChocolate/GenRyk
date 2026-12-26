"""The panel for a country's capital city.

Same shape as the country panel, and for the same reason: the interesting part
is what the simulation already knows about the spot that was picked. Whether a
city sits on a river mouth, high in the mountains or miles from any water is
not something worth asking the user for - the map knows.
"""

import pygame

from .. import countries as C
from ..render import palette as P
from .panel import PAD, PanelBase
from .widgets import Button, draw_text


class CapitalPanel(PanelBase):
    def __init__(self, app, country, capital, world, is_new=False):
        super().__init__(
            app, country.colour,
            name_value=capital.name, notes_value=capital.notes,
            name_placeholder="Name this city",
            notes_placeholder="Who lives here, what it is known for")
        self.country = country
        self.capital = capital
        self.is_new = is_new
        self.site = C.measure_site(capital, world)
        self.buttons = [
            Button("Save", self.save, primary=True),
            Button("Remove", self.remove),
            Button("Cancel", self.cancel),
        ]

    # ------------------------------------------------------------- contents
    def title(self):
        if self.capital.name:
            return self.capital.name
        return "New capital" if self.is_new else "Capital"

    def subtitle(self):
        return C.describe_site(self.site)

    def body_height(self, fonts):
        return 24 + len(self.site.get("facts", [])) * 22 + 16

    def layout_body(self, x, y, inner, fonts):
        self._of_y = y
        self._facts_y = y + 24

    # --------------------------------------------------------------- actions
    def save(self):
        self.capital.name = self.name.value.strip()
        self.capital.notes = self.notes.value.strip()
        self.app.commit_capital(self.country)
        self.closed = True

    def remove(self):
        self.app.remove_capital(self.country)
        self.closed = True

    def cancel(self):
        if self.is_new:
            # Placed but never named: treat it as not placed at all.
            self.app.remove_capital(self.country, quiet=True)
        self.closed = True

    # --------------------------------------------------------------- drawing
    def draw_body(self, screen, fonts, mouse):
        x = self.rect.x + PAD
        owner = self.country.name or "an unnamed country"
        draw_text(screen, fonts.small, f"Capital of {owner}",
                  (x, self._of_y), P.UI_TEXT_DIM)
        for i, fact in enumerate(self.site.get("facts", [])):
            y = self._facts_y + i * 22
            pygame.draw.circle(screen, self.accent, (x + 4, y + 9), 3)
            draw_text(screen, fonts.small, fact, (x + 16, y + 1))
