"""The toolbar across the top of the window.

Holds the things you *do* - regenerate, pick a tool, save, export - so the
sidebar is left to hold the things you *set*. It spans the full width rather
than starting beside the sidebar, because the buttons need the room.

If the window is too narrow for every group, the least important ones drop out
from the right. Everything in here also has a keyboard shortcut, so nothing
becomes unreachable when a group is hidden.
"""

import pygame

from .. import config
from ..render import palette as P
from .widgets import Button, SegmentedControl, draw_text

HEIGHT = 46
BUTTON_H = 30
PAD = 12
GAP = 6
SEPARATOR = 16
MIN_BUTTON_W = 46


def _danger(button):
    """Mark a button destructive, in a way that reads where it is built."""
    button.danger = True
    return button


class Toolbar:
    def __init__(self, app, rect):
        self.app = app
        self.rect = pygame.Rect(rect)
        self.groups = self._build()
        self.shown = []

    # ------------------------------------------------------------- contents
    def _build(self):
        app = self.app
        return [
            {"name": "world", "priority": 0, "items": [
                Button("Regenerate", app.regenerate, primary=True),
                Button("New seed", app.randomise_seed),
            ]},
            # The tool names come from the app, so the toolbar and the keyboard
            # shortcuts can never drift apart.
            {"name": "tools", "priority": 0, "items": [
                SegmentedControl("Tool", list(app.MODES),
                                 lambda: app.mode, app.set_mode,
                                 labeller=lambda v: v.title()),
            ]},
            {"name": "file", "priority": 2, "items": [
                Button("Save", app.save_project),
                Button("Load", app.load_project),
                Button("Export PNG", app.export_png),
            ]},
            {"name": "edit", "priority": 3, "items": [
                Button("Undo", app.undo_annotation),
                # Clearing throws away every annotation, so it is marked
                # destructive. ``danger`` is set after construction - the
                # Button constructor takes primary only.
                _danger(Button("Clear", app.clear_annotations)),
            ]},
            {"name": "view", "priority": 4, "items": [
                Button("Fit", app.fit_view),
                Button("Full screen", app.toggle_fullscreen),
                Button("Help", app.toggle_help),
            ]},
        ]

    # --------------------------------------------------------------- layout
    @staticmethod
    def _item_width(item, fonts):
        if isinstance(item, SegmentedControl):
            return sum(max(fonts.body.size(item.labeller(v))[0] + 22,
                           MIN_BUTTON_W) for v in item.options)
        return max(fonts.body.size(item.label)[0] + 24, MIN_BUTTON_W)

    def _group_width(self, group, fonts):
        widths = [self._item_width(i, fonts) for i in group["items"]]
        return sum(widths) + GAP * (len(widths) - 1)

    def layout(self, fonts):
        title_w = fonts.head.size(config.APP_NAME)[0]
        x = self.rect.x + PAD + title_w + SEPARATOR
        available = self.rect.right - PAD - x

        shown = list(self.groups)
        while shown:
            total = (sum(self._group_width(g, fonts) for g in shown)
                     + SEPARATOR * (len(shown) - 1))
            if total <= available:
                break
            droppable = [g for g in shown if g["priority"] > 0]
            if not droppable:
                break
            shown.remove(max(droppable, key=lambda g: g["priority"]))

        # Once the droppable groups are gone the tool picker is still there, and
        # with six tools it can outgrow a narrow window on its own. Rather than
        # run off the edge it gives back what is left over, down to a floor; its
        # cells pick a smaller font to suit (see SegmentedControl.draw).
        widths = {id(i): self._item_width(i, fonts)
                  for g in shown for i in g["items"]}
        total = (sum(self._group_width(g, fonts) for g in shown)
                 + SEPARATOR * (len(shown) - 1))
        overflow = total - available
        if overflow > 0:
            for group in shown:
                for item in group["items"]:
                    if not isinstance(item, SegmentedControl):
                        continue
                    floor = MIN_BUTTON_W * len(item.options) * 0.7
                    give = min(overflow, max(widths[id(item)] - floor, 0))
                    widths[id(item)] -= give
                    overflow -= give

        y = self.rect.y + (self.rect.h - BUTTON_H) // 2
        for group in shown:
            for item in group["items"]:
                width = widths[id(item)]
                item.height = BUTTON_H
                item.rect = pygame.Rect(int(x), y, int(width), BUTTON_H)
                x += width + GAP
            x += SEPARATOR - GAP
        self.shown = shown

    # --------------------------------------------------------------- events
    def handle(self, event, mouse):
        for group in self.shown:
            for item in group["items"]:
                if item.handle(event, mouse):
                    return True
        if event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
            return self.rect.collidepoint(mouse)
        return False

    # -------------------------------------------------------------- drawing
    def draw(self, screen, fonts, mouse):
        pygame.draw.rect(screen, P.UI_PANEL_ALT, self.rect)
        pygame.draw.line(screen, P.UI_LINE, (self.rect.x, self.rect.bottom - 1),
                         (self.rect.right, self.rect.bottom - 1), 1)
        draw_text(screen, fonts.head, config.APP_NAME,
                  (self.rect.x + PAD, self.rect.centery - 10))

        for index, group in enumerate(self.shown):
            if index:
                first = group["items"][0].rect
                sx = first.x - SEPARATOR // 2
                pygame.draw.line(screen, P.UI_LINE, (sx, self.rect.y + 11),
                                 (sx, self.rect.bottom - 12), 1)
            for item in group["items"]:
                item.draw(screen, fonts, mouse)
