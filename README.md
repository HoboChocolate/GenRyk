# GenRyk

A sandbox continent generator. Roll a seed and it builds a whole landmass —
coastlines, mountain ranges, rivers, lakes and biomes — then lets you pan
around it, draw borders and name places.

*Working title. Original idea by Ryker.*

## Quick start

```bash
cd ~/genryk
pip install --user -r requirements.txt     # numpy + pygame
python3 main.py
```

Options: `python3 main.py --seed 4242 --size large`

## Putting it in the menu

```bash
./install.sh
```

Adds GenRyk to the applications menu with its own icon, for your user only -
no root, nothing outside `~/.local/share`. It writes a desktop entry pointing
at wherever this folder happens to live, installs the icon at every size the
theme might ask for, and refreshes the icon cache. `./uninstall.sh` takes it
back out and leaves the code alone.

`bin/genryk` is the launcher itself and works from a terminal too. Started
from the menu there is no terminal to print to, so if numpy or pygame are
missing it says so in a dialog rather than failing silently.

## The icon

The icon is a real continent. Seed 44, traced out of the generator rather than
drawn: the coastline and each elevation band were pulled from the actual
simulation as vectors, simplified, and laid down as nested shapes.

Legibility set the limits. A traced coastline on its own is a green blob by
the time it is 48 pixels wide, so the bands inside it do the work - the shape
is still readable at 16. The higher bands are only drawn when they cover a
small enough share of the land to read as peaks; left in unconditionally they
sprawl across a plateau and look like a grey lake. `assets/genryk.svg` is the
source, and `devtools` in the repo history has the script that built it.

## Interface

The **toolbar** across the top holds the things you *do*: regenerate, pick a
tool, save, load, export. The **sidebar** holds the things you *set*: the seed
and size, the land, climate and water sliders, which layer to show and which
overlays. If the window is too narrow for every toolbar group, the least
important ones drop out from the right - everything there has a keyboard
shortcut too, so nothing becomes unreachable.

## Controls

| Input | Does |
| --- | --- |
| Drag, or arrow keys | Pan the map |
| Mouse wheel | Zoom at the cursor |
| `F` | Fit the continent to the window |
| `F11` | Full screen on or off (`Esc` also leaves) |
| `G` | New random seed |
| `R` | Regenerate with the current settings |
| `1`–`5` | Switch layer (biomes, elevation, temperature, rainfall, relief) |
| `P` / `B` / `E` / `C` / `L` | Pan, Country, Edit, Capital or Label tool |
| `Delete` | Remove the country selected in the Edit tool |
| `H` | Help overlay |
| `Ctrl+S` / `Ctrl+O` | Save / load a map |
| `Ctrl+E` | Export a PNG |

**Country tool** — click round a region to drop points, `Enter` or right-click
to close it. Three points or more becomes a country and opens its panel; two
points stays a plain line. `Backspace` removes the last point, `Esc` abandons
the outline. Each country gets its own colour. Click a country with the Pan
tool to open it again.

**Edit tool** — click a country to select it. Solid handles are its corners:
drag one to move it, right-click one to remove it. The hollow handles sit
between corners and make a new corner when you drag them. Click a selected
country again and drag to move the whole thing, capital and all. `Delete`
removes the country, and `Ctrl+Z` puts it back.

**Capital tool** — click inside a country to place its capital, then name it.
The Capital button in a country's panel does the same thing. A country has one
capital; placing another moves it.

**Label tool** — click where you want the name, type it, `Enter` to place.

Saved maps land in `maps/`, exported images in `exports/`. A save file holds
the seed, the slider settings and your borders and labels, so a map is a few
hundred bytes rather than an image.

## How a continent gets built

Each stage feeds the next, which is why the results hold together rather than
looking like separate noise fields stacked up:

1. **Land shape** — fractal noise, then *domain warping* (every sample pulled
   sideways by a second noise field) so coastlines grow fjords and peninsulas
   instead of smooth arcs. Lobes are strung along a wandering spine so you get
   one cohesive continent with bays and capes.
2. **Mountains** — long sinuous *belts* decide where ranges can exist; ridged
   noise supplies the crests. Ranges end up inland and leave the coastal shelf
   comparatively flat.
3. **Hypsometric curve** — most land is pushed low, so high ground is rare and
   the snow line sits on ridges rather than swallowing the interior.
4. **Water** — oceans are the water connected to the map edge. Inland hollows
   get filled by priority flood so every cell drains somewhere; D8 flow
   accumulation then routes rain downhill, and the wettest few percent become
   rivers. Hollows the fill had to raise become lakes.
5. **Climate** — temperature is latitude minus an altitude lapse rate.
   Rainfall is simulated by marching air along prevailing winds (trade
   easterlies in the tropics, westerlies mid-latitude): it picks up moisture
   over water and dumps it over rising ground, which is what produces wet
   windward coasts and dry rain shadows behind the ranges.
6. **Biomes** — classified from temperature, rainfall and altitude, with local
   overrides for beaches, wetlands, alpine rock and snow.

## Countries

Closing a border makes a country, and the panel that opens reports what is
actually inside it rather than asking you to say. The polygon is filled in on
the cell grid by even-odd ray casting, and everything else is counted from
that: the biome mix, the size as a share of the continent's land, how much of
it is coast, how many separate lakes it holds, how many rivers reach the sea
inside it, whether it owns the highest ground on the continent.

The facts underneath are picked, not listed — each candidate carries a weight
for how distinctive it is, and the three strongest win. "Landlocked. No coast
at all." beats "A small country." A name and free-text notes are the only
things you supply, and the only things saved; everything else is re-measured
whenever the world changes, so the same border over a new seed reports the new
ground honestly.

The name is drawn at the point inside the country furthest from its edge,
rather than at its centroid. A centroid is cheaper but lands outside any
country curved round a bay, which would leave its name floating in the sea.

A country can have a **capital**, and its panel reports the site the same way
and for the same reason: whether the city sits on a river, at a river mouth,
on the coast, by a lake, high in the mountains or miles from any water is
something the map already knows. Nothing about the site is saved either - only
the name and the notes - so moving a country moves its capital with it and the
site is read again from wherever it lands.

Borders are editable after the fact. Corners can be dragged, added and
removed, and the whole shape can be moved; the country is re-measured when the
drag ends rather than during it, so dragging a corner across a continent stays
smooth. Deleting a country is undoable - the undo history holds the country
itself and where it sat in the list, not just a note that one existed.

## How it gets drawn

The simulation runs on a grid of cells, but the map is not drawn by enlarging
those cells. Zoomed in, the view resamples the underlying fields *between*
cells and reclassifies from the resampled values, so coastlines and biome
edges land on smooth contours rather than steps. Lake shores come from
comparing two resampled surfaces — the ground, and the level the depression
fill had to raise it to — so they follow the terrain. Rivers are traced
downstream from every headwater into polylines and rounded off by corner
cutting, then drawn as lines that widen downstream, which is why they meander
instead of climbing a staircase of grid cells.

Resampling a whole screen is far too slow to do on every frame of a drag, and
how slow depends on both the display and the machine - a 3440x1440 monitor is
four times the work of a 1400x860 window. So the view keeps a cheap picture at
one pixel per cell that is always ready, and rebuilds the detailed one a moment
after the camera stops. Panning shows the cheap one; the crisp version arrives
when you let go.

Past about four pixels per cell the view also starts **inventing terrain the
simulation never had**. The grid holds no information between cells, so
interpolation alone can only ever produce smooth blobs. Instead the renderer
adds octaves of noise addressed by world coordinate - hashed from the integer
lattice rather than drawn from a stored grid - so the same patch of ground
gets the same detail every time it is drawn, at any zoom, and nothing crawls
as you pan. An octave is added per doubling of zoom and faded in fractionally
so no new band ever pops into existence, and the amplitude follows a
ruggedness field measured when the world was built: mountains break up, plains
and the sea floor stay smooth. The same field also wobbles the thresholds for
beach and marsh, which are otherwise measured on the cell grid and would leave
a ruler-straight band sitting behind a fractal waterline. Because this detail is added before the biomes
are classified, snow lines and coastlines are redrawn around it, which is what
gives a magnified coast its coves and islets. Turn it off with the Fine detail
overlay toggle.

The detailed picture is rendered within a pixel budget that retunes itself from
how long the last rebuild actually took, aiming at about an eighth of a second,
then scaled to the area it covers. On a big display that trades a little
sharpness for a pause short enough not to feel like a freeze, and on a fast
machine it simply renders more. Zoomed out, the whole world is pre-scaled once
per zoom level so panning costs a blit rather than a rescale of several million
pixels.

## Layout

```
install.sh                  add to the applications menu
uninstall.sh                take it back out
bin/genryk                  the launcher
assets/genryk.svg           the icon, traced from seed 44
assets/icons/               the same icon at each size a theme may want
main.py                     entry point
genryk/
  config.py                 GenParams - every knob, serialisable
  countries.py              polygon fill, label placement, facts
  generation/
    noise.py                grid fBm for generation, hashed noise for the
                            renderer's sub-cell detail
    heightmap.py            continent shaping, domain warp, mountain belts
    hydrology.py            oceans, depression filling, flow, rivers, lakes
    climate.py              temperature and simulated rainfall
    biomes.py               biome classification
    world.py                World object - orchestrates a full generate()
  render/
    palette.py              biome colours and layer ramps
    renderer.py             world -> pixels, hillshading
  ui/
    widgets.py              buttons, sliders, toggles, radio lists, text boxes
    camera.py               pan / zoom transform
    mapview.py              the three cached pictures, and river drawing
    toolbar.py              the action bar across the top
    sidebar.py              the settings panel
    panel.py                shared modal-panel furniture
    country_panel.py        the country details panel
    capital_panel.py        the capital city panel
    app.py                  window, main loop, tools, file I/O
tests/test_generation.py    sanity checks - python3 tests/test_generation.py
```

The generator never imports pygame, so it can be driven from a script or a
future game without opening a window.

## Next up

Rough order of what would add the most:

- **Sub-cell terrain detail** — zooming in now gives smooth shapes, but no new
  *information*: there is nothing between cells but interpolation, so a close
  view looks soft. Adding extra noise octaves keyed to world position would
  give real detail at any magnification.
- **Named regions** — flood-fill a biome area, give it a name, and have labels
  attach to regions rather than points.
- **Settlements** — score every cell on fresh water, flat ground and coast
  access, then drop towns on the best spots.
- **Save as a world file** the future game can load: biome grid, rivers,
  borders and names together.
- **Plate tectonics** for mountain placement, if the belts ever feel too random.

## License

MIT. See [LICENSE](LICENSE).
