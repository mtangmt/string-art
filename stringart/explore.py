"""Pick-what-you-like exploration: generate variations, keep your favourites, narrow down.

Each round shows a grid of variations around the current "parents". Click ♥ on the ones
you like and press Next round: the liked ones are kept, and the rest of the grid is filled
with blends of them plus a little random variation. Variety shrinks each round, so the
grid converges on the look you're choosing. "Use this" copies a variation's settings
into the main controls.

Under Options you choose which settings vary and the range each may take. Board shape
never varies; build settings (lines, pegs, board size, thread) are off by default. On a
rectangle, height scales with width so the photo crop stays the same.
"""

from __future__ import annotations

import math
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

import ipywidgets as W

from .effort import estimate
from .pipeline import make_board, prepare_from_settings, solve_from_settings
from .preprocess import cutout
from .solver import render


@dataclass(frozen=True)
class Param:
    name: str
    label: str          # short, for tile captions
    title: str          # long, for the options panel
    lo: float
    hi: float
    log: bool = False   # vary on a log scale (multiplicative knobs)
    integer: bool = False
    on: bool = True     # varied by default


GROUPS: dict[str, tuple[Param, ...]] = {
    "Photo tone": (
        Param("brightness", "bright", "Brightness", -0.3, 0.3),
        Param("contrast", "contrast", "Contrast", 0.6, 2.5, log=True),
        Param("gamma", "gamma", "Gamma", 0.5, 2.5, log=True),
        Param("local", "local", "Local contrast", 0.0, 5.0),
        Param("sharpen", "sharpen", "Sharpen", 0.0, 3.0),
    ),
    "Face focus": (
        Param("face_weight", "face", "Face weight", 1.0, 5.0, log=True),
        Param("edge_weight", "edges", "Feature-edge boost", 0.0, 3.0),
        Param("feather", "soft", "Edge softness", 0.0, 1.2),
    ),
    "Thread look": (
        Param("darkness", "dark", "Line darkness", 0.5, 2.5, log=True),
        Param("penalty", "penalty", "Background penalty", 0.0, 0.8),
    ),
    "Build": (
        Param("n_lines", "lines", "Lines", 500, 12000, log=True, integer=True, on=False),
        Param("pegs", "pegs", "Pegs", 100, 800, log=True, integer=True, on=False),
        Param("width_mm", "mm", "Board size mm", 150, 1000, log=True, integer=True, on=False),
        Param("thread_mm", "thread", "Thread width mm", 0.06, 0.4, log=True, on=False),
    ),
}
ALL_PARAMS = {p.name: p for ps in GROUPS.values() for p in ps}


def _to_unit(p: Param, v: float) -> float:
    f = math.log if p.log else (lambda x: x)
    lo, hi = (max(p.lo, 1e-6), p.hi) if p.log else (p.lo, p.hi)
    return (f(max(v, 1e-6) if p.log else v) - f(lo)) / (f(hi) - f(lo))


def _from_unit(p: Param, u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    if p.log:
        lo = max(p.lo, 1e-6)
        v = math.exp(math.log(lo) + u * (math.log(p.hi) - math.log(lo)))
    else:
        v = p.lo + u * (p.hi - p.lo)
    return int(round(v)) if p.integer else round(v, 3)


def mutate(parents: list[dict], params: list[Param], sigma: float, rng: random.Random) -> dict:
    """Blend two random parents per parameter, then add Gaussian noise of ``sigma``
    (in each parameter's normalised 0-1 range)."""
    a, b = rng.choice(parents), rng.choice(parents)
    child = dict(a)
    for p in params:
        t = rng.random()
        u = (1 - t) * _to_unit(p, a[p.name]) + t * _to_unit(p, b[p.name])
        child[p.name] = _from_unit(p, u + rng.gauss(0, sigma))
    return child


@dataclass
class Tile:
    settings: dict
    kept: bool = False          # carried over from the previous round
    liked: W.ToggleButton = field(default=None)  # type: ignore[assignment]


class Explorer:
    """Grid of variations with like / next-round / use-this controls. Embedded in the app."""

    def __init__(self, app):
        self.app = app
        self.rng = random.Random()
        self.round = 0
        self.history: list[tuple[list[dict], float]] = []
        self.parents: list[dict] = []
        self.tiles: list[Tile] = []

        style = {"description_width": "130px"}
        self.count = W.BoundedIntText(value=9, min=2, max=48, description="Variations per round",
                                      style=style, layout=W.Layout(width="210px"))
        self.variety = W.FloatSlider(value=0.25, min=0.02, max=0.6, step=0.01, description="Variety",
                                     style=style, continuous_update=False, layout=W.Layout(width="340px"),
                                     tooltip="How far variations stray, as a fraction of each range")
        self.narrow = W.FloatSlider(value=0.65, min=0.3, max=1.0, step=0.05, description="Narrow by ×",
                                    style=style, continuous_update=False, layout=W.Layout(width="340px"),
                                    tooltip="Variety is multiplied by this after each round you pick from "
                                            "(1 = never narrow)")
        self.quality = W.Dropdown(options=[("Fast (300 px)", 300), ("Medium (400 px)", 400),
                                           ("Match main settings", 0)],
                                  value=300, description="Quality", style=style,
                                  layout=W.Layout(width="300px"))
        # Per-parameter: vary? and its range.
        self.vary: dict[str, W.Checkbox] = {}
        self.lo: dict[str, W.Widget] = {}
        self.hi: dict[str, W.Widget] = {}
        rows = []
        for g, ps in GROUPS.items():
            group_cb = W.Checkbox(value=all(p.on for p in ps), description=f"<b>{g}</b>", indent=False,
                                  description_allow_html=True, layout=W.Layout(width="200px"))
            rows.append(group_cb)
            members = []
            for p in ps:
                num = W.IntText if p.integer else W.FloatText
                self.vary[p.name] = W.Checkbox(value=p.on, description=p.title, indent=False,
                                               layout=W.Layout(width="180px", margin="0 0 0 20px"))
                self.lo[p.name] = num(value=p.lo, layout=W.Layout(width="80px"))
                self.hi[p.name] = num(value=p.hi, layout=W.Layout(width="80px"))
                members.append(self.vary[p.name])
                rows.append(W.HBox([self.vary[p.name], W.HTML("from&nbsp;"), self.lo[p.name],
                                    W.HTML("&nbsp;to&nbsp;"), self.hi[p.name]]))
            group_cb.observe(lambda c, m=members: [setattr(x, "value", c["new"]) for x in m], names="value")
        self.reset_opts_btn = W.Button(description="Default options", icon="undo")
        self.reset_opts_btn.on_click(lambda _: self.set_options(self._default_options))
        self.options_box = W.VBox([
            W.HBox([self.count, self.quality]),
            W.HBox([self.variety, self.narrow]),
            W.HTML("<b>What to vary, and within what range</b> "
                   "<span style='color:#666'>(ranges are hard limits; the current value is always kept "
                   "the range stretches to include it)</span>"),
            W.GridBox(rows, layout=W.Layout(grid_template_columns="repeat(2, 460px)")),
            self.reset_opts_btn,
        ])
        self.start_btn = W.Button(description="Start from current", icon="random", button_style="info",
                                  tooltip="New round of variations around the main settings")
        self.next_btn = W.Button(description="Next round", icon="forward", button_style="primary",
                                 tooltip="Keep the ♥ ones and breed new variations from them")
        self.back_btn = W.Button(description="Back", icon="backward", disabled=True)
        self.status = W.HTML()
        self.grid = W.GridBox(layout=W.Layout(grid_template_columns="repeat(4, 290px)", grid_gap="8px"))

        self.start_btn.on_click(lambda _: self.start())
        self.next_btn.on_click(lambda _: self.next_round())
        self.back_btn.on_click(lambda _: self.back())

        self.ui = W.VBox([
            W.HTML("<div style='color:#666;max-width:900px'>Click ♥ on the variations you like, then "
                   "<b>Next round</b>. Your picks are kept, and the rest are blends of them with less "
                   "variety each round. <b>Use this</b> copies a variation into the main controls. "
                   "Choose what varies under <b>Options</b>.</div>"),
            self._options_accordion(),
            W.HBox([self.start_btn, self.next_btn, self.back_btn]),
            self.status,
            self.grid,
        ])

        self._default_options = self.options()
        for w in self._option_widgets():
            w.observe(lambda _: self.app._save_settings(), names="value")

    def _options_accordion(self):
        acc = W.Accordion([self.options_box])
        acc.set_title(0, "Options")
        acc.selected_index = None
        return acc

    # ---------------------------------------------------------------- options
    def _option_widgets(self):
        return [self.count, self.variety, self.narrow, self.quality,
                *self.vary.values(), *self.lo.values(), *self.hi.values()]

    def options(self) -> dict:
        return {"count": self.count.value, "variety": self.variety.value, "narrow": self.narrow.value,
                "quality": self.quality.value,
                "params": {n: [self.vary[n].value, self.lo[n].value, self.hi[n].value] for n in self.vary}}

    def set_options(self, o: dict):
        for key in ("count", "variety", "narrow", "quality"):
            if key in o:
                try:
                    getattr(self, key).value = o[key]
                except Exception:
                    pass
        for n, (on, lo, hi) in o.get("params", {}).items():
            if n in self.vary:
                self.vary[n].value, self.lo[n].value, self.hi[n].value = on, lo, hi

    # ---------------------------------------------------------------- rounds
    def _params(self) -> list[Param]:
        """Ticked parameters with the user's ranges, widened to include the current value."""
        base = self.app.settings()
        out = []
        for n, cb in self.vary.items():
            if not cb.value:
                continue
            p = ALL_PARAMS[n]
            lo, hi = sorted((float(self.lo[n].value), float(self.hi[n].value)))
            if p.log:
                lo = max(lo, 1e-3)
            cur = base.get(n)
            if isinstance(cur, (int, float)):
                lo, hi = min(lo, cur), max(hi, cur)
            if hi - lo < 1e-9:
                continue
            out.append(Param(p.name, p.label, p.title, lo, hi, p.log, p.integer))
        return out

    def start(self):
        """Round 1: the current main settings plus variations around them."""
        self.history.clear()
        self.round = 0
        base = self.app.settings()
        self._run([base], keep=[base])

    def next_round(self):
        liked = [t.settings for t in self.tiles if t.liked.value]
        if not self.tiles:
            return self.start()
        if not liked:
            self._run(self.parents, keep=[],
                      note="Nothing ♥'d, so here's a fresh batch around the same picks. ")
            return
        self.history.append((self.parents, self.variety.value))
        self.variety.value = max(0.02, round(self.variety.value * self.narrow.value, 3))
        self._run(liked, keep=liked)

    def back(self):
        if not self.history:
            return
        parents, sigma = self.history.pop()
        self.variety.value = sigma
        self.round = max(0, self.round - 2)
        self._run(parents, keep=parents)

    def _run(self, parents: list[dict], keep: list[dict], note: str = ""):
        app = self.app
        if app.photo is None:
            self._say("Load a photo first.", "#c62828")
            return
        params = self._params()
        if not params:
            self._say("Tick at least one setting to vary under <b>Options</b>.", "#c62828")
            return
        self.parents = parents
        n = self.count.value
        children = [dict(k) for k in keep[:n]]
        kept_n = len(children)
        while len(children) < n:
            child = mutate(parents, params, self.variety.value, self.rng)
            src = parents[0]
            if child["width_mm"] != src["width_mm"]:  # keep a rectangle's proportions
                child["height_mm"] = round(src["height_mm"] * child["width_mm"] / src["width_mm"])
            children.append(child)
        self.round += 1
        self.back_btn.disabled = not self.history
        self.tiles = [Tile(s, kept=i < kept_n) for i, s in enumerate(children)]
        self._build_grid()
        self._render_all(note)

    # ---------------------------------------------------------------- rendering
    def _build_grid(self):
        items = []
        params = self._params()
        for i, t in enumerate(self.tiles):
            t.liked = W.ToggleButton(value=False, description="♥ Like", layout=W.Layout(width="90px"))
            t.liked.observe(lambda c, b=t: setattr(c["owner"], "button_style",
                                                     "danger" if c["new"] else ""), names="value")
            use = W.Button(description="Use this", layout=W.Layout(width="90px"))
            use.on_click(lambda _, s=t.settings: self._use(s))
            caption = " · ".join(f"{p.label} {t.settings[p.name]:g}" for p in params)
            if "pegs" in {p.name for p in params} or "width_mm" in {p.name for p in params}:
                spacing = make_board(t.settings).peg_spacing_mm()
                warn = " ⚠ tight" if spacing < 2.5 else ""
                caption += f" · spacing {spacing:.1f} mm{warn}"
            tag = "<b style='color:#1a7f37'>kept</b> · " if t.kept else ""
            t.image = W.Image(format="png", layout=W.Layout(width="280px", height="280px"))
            t.info = W.HTML(f"<div style='font-size:85%;color:#555;width:280px'>{tag}{caption}</div>")
            items.append(W.VBox([t.image, W.HBox([t.liked, use]), t.info],
                                layout=W.Layout(border="1px solid #ddd", padding="4px")))
        self.grid.children = items

    def _render_one(self, settings: dict):
        from .ui import _png  # local import: ui imports this module

        res = self.quality.value or settings["solver_res"]
        prep = prepare_from_settings(self.app.photo, settings, solver_res=min(res, settings["solver_res"]))
        result = solve_from_settings(prep, settings)
        eff = estimate(result.n_lines, result.board.n_pegs, result.thread_length_mm() / 1000,
                       pace=self.app.pace.value, pin_seconds=self.app.pin_seconds.value)
        png = _png(render(result, long_side_px=560, thread_mm=settings["thread_mm"], show_pegs=False))
        return png, eff

    def _render_all(self, note: str = ""):
        s0 = self.tiles[0].settings
        if s0["remove_bg"]:
            cutout(self.app.photo, s0["bg_model"])  # warm the cache once, not once per thread
        n = len(self.tiles)
        done = 0
        self._say(f"Round {self.round}: rendering 0/{n}…", "#b26b00")
        workers = max(1, min(n, (os.cpu_count() or 2) - 1))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self._render_one, t.settings): t for t in self.tiles}
            for fut in as_completed(futures):
                t = futures[fut]
                try:
                    png, eff = fut.result()
                    t.image.value = png
                    t.info.value = t.info.value.replace(
                        "</div>", f" · <b>{eff.short()}</b> ({eff.level.split(':')[0].lower()})</div>")
                except Exception as e:  # one bad variation shouldn't kill the round
                    t.info.value = f"<span style='color:#c62828'>failed: {e}</span>"
                done += 1
                self._say(f"Round {self.round}: rendering {done}/{n}…", "#b26b00")
        self._say(f"{note}Round {self.round} · variety {self.variety.value:.2f}. ♥ the ones you like, "
                  "then <b>Next round</b>.", "#1a7f37")

    def _use(self, settings: dict):
        self.app.apply_settings(settings)
        self._say("Copied into the main controls"
                  + ("" if self.app.auto.value else " (press <b>Generate</b> above)") + ".", "#1a7f37")

    def _say(self, msg: str, color: str = "#555"):
        self.status.value = f"<span style='color:{color}'>{msg}</span>"
