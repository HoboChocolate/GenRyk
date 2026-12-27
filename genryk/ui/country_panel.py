"""The panel that opens when you close a border and make a country.

Everything shown here is measured from the world, not stored on the country:
the biome mix, the size relative to the continent and the facts are all read
off the simulation when the panel opens. Only the name and the notes are
really the user's, and only those get saved.
"""

import pygame

from .. import countries as C
from .. import units as U
from ..render import palette as P
from .panel import PAD, PanelBase, ellipsise
from .widgets import Button, draw_text

ROW = 26
BIOME_LABEL_W = 196
MAX_BIOMES = 4

STAT_ROW = 20          # one line of the measurements grid
STAT_GAP = 24          # between the two columns of it
STAT_COLS = 2


class CountryPanel(PanelBase):
    def __init__(self, app, country, world, is_new=False):
        super().__init__(
            app, country.colour,
            name_value=country.name, notes_value=country.notes,
            name_placeholder="Name this country",
            notes_placeholder="Anything you want to remember about it")
        self.country = country
        self.is_new = is_new
        self.stats = C.measure(country, world)
        self.buttons = [
            Button("Save", self.save, primary=True),
            Button("Capital", self.place_capital),
            Button("Delete", self.delete),
            Button("Cancel", self.cancel),
        ]

    # ------------------------------------------------------------- contents
    def title(self):
        return self.country.name or ("New country" if self.is_new else "Country")

    def subtitle(self):
        return C.describe_size(self.stats)

    def _biomes(self):
        return self.stats.get("biomes", [])[:MAX_BIOMES]

    def _measurements(self):
        """The grid of real-world figures, as (label, value) pairs.

        Read down the left column then the right, two to a row. Anything the
        world could not answer - a border with no dry land in it - is left out
        rather than shown as a zero that means "unmeasured".
        """
        s = self.stats
        if not s.get("cells"):
            return []

        coast = s.get("coast_km")
        extent = s.get("extent_km")
        left = [("Land", U.format_area(s.get("land_km2")))]
        right = []
        if s.get("total_cells", 0) > s.get("cells", 0):
            left.append(("With water", U.format_area(s.get("total_km2"))))
        if coast is not None:
            left.append(("Coastline",
                         "none" if coast <= 0 else U.format_distance(coast)))
        if s.get("high_m") is not None:
            right.append(("Highest", U.format_height(s["high_m"])))
            right.append(("Lowest", U.format_height(s["low_m"])))
        if extent:
            right.append(("Across", f"{U.format_distance(extent[0])}"
                                    f"  \u00d7  {U.format_distance(extent[1])}"))

        # Pair the columns up row by row, padding the shorter one.
        rows = []
        for i in range(max(len(left), len(right))):
            rows.append((left[i] if i < len(left) else None,
                         right[i] if i < len(right) else None))
        return rows

    def body_height(self, fonts):
        facts = self.stats.get("facts", [])
        return (len(self._measurements()) * STAT_ROW + 12
                + 22 + len(self._biomes()) * ROW + 12
                + len(facts) * 22 + 16 + 24)

    def layout_body(self, x, y, inner, fonts):
        self._stat_y = y
        y += len(self._measurements()) * STAT_ROW + 12
        self._biome_y = y + 22
        y = self._biome_y + len(self._biomes()) * ROW + 12
        self._facts_y = y
        y += len(self.stats.get("facts", [])) * 22 + 10
        self._cap_y = y

    # --------------------------------------------------------------- actions
    def _commit_fields(self):
        self.country.name = self.name.value.strip()
        self.country.notes = self.notes.value.strip()

    def save(self):
        self._commit_fields()
        self.app.commit_country(self.country, self.is_new)
        self.closed = True

    def place_capital(self):
        """Keep what's typed, then go on to placing or editing the capital."""
        self._commit_fields()
        self.app.commit_country(self.country, self.is_new)
        self.closed = True
        self.app.begin_capital(self.country)

    def delete(self):
        self.app.remove_country(self.country)
        self.closed = True

    def cancel(self):
        if self.is_new:
            # A country that was never named is just an abandoned outline.
            self.app.remove_country(self.country)
        self.closed = True

    # --------------------------------------------------------------- drawing
    def _draw_measurements(self, screen, fonts, x, inner):
        """Two columns of label-and-figure, the figure right-aligned so the
        numbers line up down the column."""
        col_w = (inner - STAT_GAP * (STAT_COLS - 1)) // STAT_COLS
        for row, pair in enumerate(self._measurements()):
            y = self._stat_y + row * STAT_ROW
            for col, cell in enumerate(pair):
                if cell is None:
                    continue
                label, value = cell
                cx = x + col * (col_w + STAT_GAP)
                value = ellipsise(fonts.small, value, col_w - 8)
                used = fonts.small.size(value)[0]
                draw_text(screen, fonts.small,
                          ellipsise(fonts.small, label, col_w - used - 14),
                          (cx, y), P.UI_TEXT_DIM)
                draw_text(screen, fonts.small, value, (cx + col_w, y), P.UI_TEXT,
                          right=True)

    def draw_body(self, screen, fonts, mouse):
        x = self.rect.x + PAD
        inner = self.rect.w - PAD * 2
        biomes = self._biomes()

        self._draw_measurements(screen, fonts, x, inner)

        if biomes:
            draw_text(screen, fonts.small, "MADE OF",
                      (x, self._biome_y - 18), P.UI_TEXT_DIM)
        bar_x = x + BIOME_LABEL_W
        bar_w = inner - BIOME_LABEL_W - 48
        for i, (name, bid, share) in enumerate(biomes):
            y = self._biome_y + i * ROW
            draw_text(screen, fonts.small,
                      ellipsise(fonts.small, name, BIOME_LABEL_W - 12), (x, y + 3))
            track = pygame.Rect(bar_x, y + 6, bar_w, 10)
            pygame.draw.rect(screen, P.UI_TRACK, track, border_radius=5)
            fill = pygame.Rect(bar_x, y + 6, max(2, int(bar_w * share)), 10)
            pygame.draw.rect(screen, P.BIOME_COLOURS.get(bid, P.UI_ACCENT),
                             fill, border_radius=5)
            draw_text(screen, fonts.small, f"{share * 100:.0f}%",
                      (self.rect.right - PAD, y + 3), P.UI_TEXT_DIM, right=True)

        for i, fact in enumerate(self.stats.get("facts", [])):
            y = self._facts_y + i * 22
            pygame.draw.circle(screen, self.accent, (x + 4, y + 9), 3)
            draw_text(screen, fonts.small, fact, (x + 16, y + 1))

        cap = self.country.capital
        if cap is not None and cap.name:
            text = f"Capital: {cap.name}"
        elif cap is not None:
            text = "Capital placed, not yet named"
        else:
            text = "No capital yet - the Capital button places one"
        draw_text(screen, fonts.small, text, (x, self._cap_y),
                  P.UI_TEXT if cap is not None else P.UI_TEXT_DIM)
