"""The panel for a country's capital city.

Same shape as the country panel, and for the same reason: the interesting part
is what the simulation already knows about the spot that was picked. Whether a
city sits on a river mouth, high in the mountains or miles from any water is
not something worth asking the user for - the map knows.
"""

import pygame

from .. import countries as C
from .. import units as U
from ..render import palette as P
from .panel import PAD, PanelBase, ellipsise
from .widgets import Button, draw_text

STAT_ROW = 20          # one line of the site figures
STAT_GAP = 24          # between the two columns of them
STAT_COLS = 2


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

    def _measurements(self):
        """The site's figures as (label, value) pairs, two to a row.

        Distances are to the nearest water of each kind. "here" means the city
        stands on it; a dash means there is none within reach of the town, not
        that the distance is zero.
        """
        site = self.site
        if not site:
            return []

        def distance(km):
            if km is None:
                return "\u2014"
            if km <= 0:
                return "here"
            return U.format_distance(km)

        alt_m = site.get("alt_m") or 0.0
        if site.get("on_land", True):
            height = ("Elevation", U.format_height(site.get("alt_m")))
        else:
            # Below the waterline a height in metres is really a depth.
            height = ("Depth", U.format_distance(abs(alt_m) / 1000.0))
        left = [height, ("River", distance(site.get("river_km")))]
        right = [("Sea", distance(site.get("coast_km"))),
                 ("Lake", distance(site.get("lake_km")))]
        return list(zip(left, right))

    def body_height(self, fonts):
        return (24 + len(self._measurements()) * STAT_ROW + 10
                + len(self.site.get("facts", [])) * 22 + 16)

    def layout_body(self, x, y, inner, fonts):
        self._of_y = y
        self._stat_y = y + 24
        self._facts_y = (self._stat_y
                         + len(self._measurements()) * STAT_ROW + 10)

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
        inner = self.rect.w - PAD * 2
        owner = self.country.name or "an unnamed country"
        draw_text(screen, fonts.small,
                  ellipsise(fonts.small, f"Capital of {owner}", inner),
                  (x, self._of_y), P.UI_TEXT_DIM)

        col_w = (inner - STAT_GAP * (STAT_COLS - 1)) // STAT_COLS
        for row, pair in enumerate(self._measurements()):
            y = self._stat_y + row * STAT_ROW
            for col, (label, value) in enumerate(pair):
                cx = x + col * (col_w + STAT_GAP)
                value = ellipsise(fonts.small, value, col_w - 8)
                used = fonts.small.size(value)[0]
                draw_text(screen, fonts.small,
                          ellipsise(fonts.small, label, col_w - used - 14),
                          (cx, y), P.UI_TEXT_DIM)
                draw_text(screen, fonts.small, value, (cx + col_w, y),
                          P.UI_TEXT, right=True)

        for i, fact in enumerate(self.site.get("facts", [])):
            y = self._facts_y + i * 22
            pygame.draw.circle(screen, self.accent, (x + 4, y + 9), 3)
            draw_text(screen, fonts.small, fact, (x + 16, y + 1))
