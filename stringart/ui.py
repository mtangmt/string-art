"""Interactive notebook UI (ipywidgets) for the string-art pipeline."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import ipywidgets as W
import numpy as np
import traitlets
from PIL import Image

from . import export as ex
from .board import SHAPES, Board
from .effort import DEFAULT_PACE, DEFAULT_PIN_SECONDS, Effort, estimate
from .pipeline import make_board, prepare_from_settings
from .preprocess import BG_MODELS, load_image
from .solver import Result, render, solve
from .weights import Ellipse

PREVIEW_PX = 420

# Widget values that make up a session (saved, restored, exported with results).
SETTING_NAMES = (
    "remove_bg", "bg_model", "bg_shade", "zoom", "off_x", "off_y", "brightness", "contrast",
    "gamma", "local", "sharpen", "shape", "width_mm", "height_mm", "pegs", "min_gap",
    "face_mode", "face_weight", "feather", "edge_weight", "cx", "cy", "rx", "ry",
    "n_lines", "thread_mm", "darkness", "penalty", "solver_res", "compare", "auto",
    "pace", "pin_seconds",
)


def _png(img: np.ndarray) -> bytes:
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


class Num(W.HBox):
    """Slider plus a number box with no upper limit.

    The slider covers a sensible range; type any value into the box and the slider
    extends to fit. Only the minimum is enforced (values below it would be invalid), plus a
    ``hard_max`` for values with a real ceiling, like 255 for pure white.
    Exposes ``value`` and ``disabled`` like a normal widget.
    """

    value = traitlets.Any()
    disabled = traitlets.Bool(False)

    def __init__(self, integer: bool, desc: str, value, lo, hi, step, hard_max=None):
        cast = int if integer else float
        slider_cls, box_cls = (W.IntSlider, W.IntText) if integer else (W.FloatSlider, W.FloatText)
        self._cast, self._lo, self._hard_max = cast, cast(lo), hard_max
        self._slider = slider_cls(value=value, min=lo, max=hi, step=step, description=desc,
                                  readout=False, continuous_update=False,
                                  style={"description_width": "150px"}, layout=W.Layout(width="320px"))
        self._box = box_cls(value=value, step=step, layout=W.Layout(width="85px"))
        super().__init__([self._slider, self._box])
        self._syncing = False
        self.value = cast(value)
        self._slider.observe(lambda c: self._set(c["new"], from_slider=True), names="value")
        self._box.observe(lambda c: self._set(c["new"]), names="value")
        self.observe(lambda c: self._set(c["new"]), names="value")
        for child in (self._slider, self._box):
            W.dlink((self, "disabled"), (child, "disabled"))

    def _set(self, v, from_slider: bool = False):
        if self._syncing or v is None:
            return
        v = max(self._cast(v), self._lo)
        if self._hard_max is not None:
            v = min(v, self._cast(self._hard_max))
        self._syncing = True
        try:
            if not from_slider:
                if v > self._slider.max:
                    self._slider.max = v
                self._slider.value = v
            self._box.value = v
            self.value = v
        finally:
            self._syncing = False


def _f(desc, value, lo, hi, step=0.01, hard_max=None):
    return Num(False, desc, value, lo, hi, step, hard_max)


def _i(desc, value, lo, hi, step=1, hard_max=None):
    return Num(True, desc, value, lo, hi, step, hard_max)


class StringArtApp:
    """Upload a photo, tune it, pick a board, and preview the finished string art."""

    def __init__(self, output_dir: str | Path = "outputs", restore: bool = True):
        """``restore``: pick up the last session's photo and settings, which are
        auto-saved to ``<output_dir>/session/`` on every change."""
        self.output_dir = Path(output_dir)
        self.session_dir = self.output_dir / "session"
        self.photo: Image.Image | None = None
        self.photo_name = "photo"
        self.image: np.ndarray | None = None     # processed brightness on solver canvas
        self.weights: np.ndarray | None = None
        self.board: Board | None = None
        self.detected: Ellipse | None = None
        self.result: Result | None = None
        self._result_settings: dict | None = None
        self._suspend = False
        self._build()
        self._defaults = self.settings()
        if restore:
            self.restore_session()

    # ------------------------------------------------------------------ widgets
    def _build(self):
        # Source
        self.upload = W.FileUpload(accept="image/*", multiple=False, description="Upload photo")
        self.path = W.Text(placeholder="...or a file path on this machine", layout=W.Layout(width="320px"))
        self.load_btn = W.Button(description="Load path")
        self.sample_btn = W.Button(description="Sample photo", tooltip="scikit-image astronaut portrait")

        # Photo
        self.remove_bg = W.Checkbox(value=False, description="Remove background (rembg)")
        self.bg_model = W.Dropdown(options=BG_MODELS, value=BG_MODELS[0], description="Model",
                                   style={"description_width": "150px"})
        self.bg_shade = _i("Background shade", 255, 150, 255, hard_max=255)
        self.zoom = _f("Zoom", 1.0, 1.0, 6.0, 0.05)
        self.off_x = _f("Move left / right", 0.0, -1.0, 1.0)
        self.off_y = _f("Move up / down", 0.0, -1.0, 1.0)
        self.brightness = _f("Brightness", 0.0, -1.0, 0.5)
        self.contrast = _f("Contrast", 1.0, 0.3, 3.0)
        self.gamma = _f("Gamma (mid-tones)", 1.0, 0.3, 3.0)
        self.local = _f("Local contrast", 0.0, 0.0, 6.0, 0.1)
        self.sharpen = _f("Sharpen", 0.0, 0.0, 3.0, 0.05)

        # Board
        self.shape = W.ToggleButtons(options=SHAPES, value="circle", description="Shape",
                                     style={"description_width": "150px", "button_width": "80px"})
        self.width_mm = _i("Width / diameter mm", 250, 100, 1000, 5)
        self.height_mm = _i("Height mm", 200, 100, 1000, 5)
        self.pegs = _i("Pegs", 240, 40, 600)
        self.min_gap = _i("Min peg gap", 10, 1, 60)
        self.board_info = W.HTML()
        self.pace = _f("Pace (lines/min)", DEFAULT_PACE, 0.5, 20.0, 0.5)
        self.pin_seconds = _f("Seconds per pin", DEFAULT_PIN_SECONDS, 0.0, 60.0, 1.0)

        # Focus
        self.face_mode = W.ToggleButtons(options=[("Off", "off"), ("Auto detect", "auto"), ("Manual", "manual")],
                                         value="auto", description="Face focus",
                                         style={"description_width": "150px", "button_width": "90px"})
        self.face_weight = _f("Face weight", 2.0, 1.0, 6.0, 0.1)
        self.feather = _f("Edge softness", 0.3, 0.0, 1.5)
        self.edge_weight = _f("Feature-edge boost", 0.8, 0.0, 4.0, 0.1)
        self.cx = _f("Manual centre x", 0.5, 0.0, 1.0)
        self.cy = _f("Manual centre y", 0.45, 0.0, 1.0)
        self.rx = _f("Manual width", 0.22, 0.03, 0.8)
        self.ry = _f("Manual height", 0.30, 0.03, 0.8)
        self.copy_btn = W.Button(description="Detected → manual",
                                 tooltip="Start the manual ellipse from the auto-detected face")
        self.face_info = W.HTML()

        # Thread / solver
        self.n_lines = _i("Lines (max)", 3000, 100, 10000, 100)
        self.thread_mm = _f("Thread width mm", 0.15, 0.05, 0.6)
        self.darkness = _f("Line darkness ×", 1.0, 0.3, 3.0, 0.05)
        self.penalty = _f("Background penalty", 0.3, 0.0, 1.0, 0.05)
        self.solver_res = _i("Solver resolution px", 400, 200, 700, 50)
        self.compare = W.Text(value="1000, 2000, 3000", description="Compare line counts",
                              style={"description_width": "150px"}, layout=W.Layout(width="400px"))

        self.generate_btn = W.Button(description="Generate", button_style="primary", icon="play")
        self.reset_btn = W.Button(description="Reset settings", icon="undo",
                                  tooltip="Back to defaults (keeps the photo)")
        self.auto = W.Checkbox(value=True, description="Auto-generate", indent=False,
                               tooltip="Re-solve whenever a setting changes (turn off for big line counts)",
                               layout=W.Layout(width="120px"))
        self.export_name = W.Text(value="", placeholder="export name", layout=W.Layout(width="160px"))
        self.export_btn = W.Button(description="Export", icon="download", disabled=True)
        self.exports = W.Dropdown(options=[], description="Load export", style={"description_width": "80px"},
                                  layout=W.Layout(width="300px"))
        self.exports_refresh = W.Button(icon="refresh", tooltip="Rescan the outputs folder",
                                        layout=W.Layout(width="36px"))
        self.load_export_btn = W.Button(description="Load", icon="folder-open", layout=W.Layout(width="80px"))
        self.status = W.HTML()

        # Images
        self.img_photo = W.Image(format="png", layout=W.Layout(width=f"{PREVIEW_PX}px"))
        self.img_weights = W.Image(format="png", layout=W.Layout(width=f"{PREVIEW_PX}px"))
        self.img_result = W.Image(format="png", layout=W.Layout(width=f"{PREVIEW_PX * 1.5:.0f}px"))
        self.show_lines = W.IntSlider(value=3000, min=0, max=3000, step=10, description="Show first N lines",
                                      continuous_update=False, style={"description_width": "150px"},
                                      layout=W.Layout(width=f"{PREVIEW_PX * 1.5:.0f}px"))
        self.result_info = W.HTML()
        self.compare_box = W.HBox()

        photo_tab = W.VBox([self.remove_bg, self.bg_model, self.bg_shade, W.HTML("<hr>"),
                            self.zoom, self.off_x, self.off_y, W.HTML("<hr>"),
                            self.brightness, self.contrast, self.gamma, self.local, self.sharpen])
        board_tab = W.VBox([self.shape, self.width_mm, self.height_mm, self.pegs, self.min_gap, self.board_info,
                            W.HTML("<hr><b>Time estimate</b> <span style='color:#666'>(rough guesses: "
                                   "time yourself on your first few hundred lines and set your real pace)</span>"),
                            self.pace, self.pin_seconds])
        focus_tab = W.VBox([self.face_mode, self.face_weight, self.feather, self.edge_weight, W.HTML("<hr>"),
                            self.cx, self.cy, self.rx, self.ry, self.copy_btn, self.face_info])
        thread_tab = W.VBox([self.n_lines, self.thread_mm, self.darkness, self.penalty, self.solver_res,
                             self.compare, W.HTML(_THREAD_HELP)])
        tabs = W.Tab([photo_tab, board_tab, focus_tab, thread_tab])
        for i, t in enumerate(["Photo", "Board", "Focus", "Thread"]):
            tabs.set_title(i, t)

        def labelled(title, img):
            return W.VBox([W.HTML(f"<b>{title}</b>"), img])

        self.ui = W.VBox([
            W.HBox([self.upload, self.path, self.load_btn, self.sample_btn]),
            W.HBox([
                W.VBox([tabs, W.HBox([self.generate_btn, self.auto, self.reset_btn]), W.HBox([self.export_name, self.export_btn]),
                        W.HBox([self.exports, self.exports_refresh, self.load_export_btn]), self.status],
                       layout=W.Layout(width="440px")),
                W.VBox([labelled("Processed photo (what the solver sees)", self.img_photo),
                        labelled("Importance map (brighter = gets thread first)", self.img_weights)]),
                W.VBox([labelled("Simulated result", self.img_result), self.show_lines, self.result_info]),
            ]),
            W.HTML("<b>Line-count comparison</b>"),
            self.compare_box,
        ])
        from .explore import Explorer

        self.explorer = Explorer(self)
        explore = W.Accordion([self.explorer.ui])
        explore.set_title(0, "Explore variations: pick favourites, narrow down")
        explore.selected_index = 0
        self.ui.children += (explore,)

        # Events
        self.upload.observe(self._on_upload, names="value")
        self.load_btn.on_click(lambda _: self._load(self.path.value.strip()))
        self.sample_btn.on_click(lambda _: self._load_sample())
        self.copy_btn.on_click(self._copy_detected)
        self.generate_btn.on_click(lambda _: self.generate())
        self.reset_btn.on_click(lambda _: self.reset_settings())
        self.export_btn.on_click(lambda _: self.export())
        self.exports_refresh.on_click(lambda _: self._scan_exports())
        self.load_export_btn.on_click(lambda _: self.exports.value and self.load_export(self.exports.value))
        self._scan_exports()
        self.show_lines.observe(lambda _: self._show_result(), names="value")
        for wdg in (self.pace, self.pin_seconds):
            wdg.observe(lambda _: self._on_pace(), names="value")
        for wdg in (self.remove_bg, self.bg_model, self.bg_shade, self.zoom, self.off_x, self.off_y,
                    self.brightness, self.contrast, self.gamma, self.local, self.sharpen,
                    self.shape, self.width_mm, self.height_mm, self.pegs, self.min_gap,
                    self.face_mode, self.face_weight, self.feather, self.edge_weight,
                    self.cx, self.cy, self.rx, self.ry, self.solver_res):
            wdg.observe(lambda _: self.refresh(), names="value")
        for wdg in (self.n_lines, self.thread_mm, self.darkness, self.penalty, self.auto):
            wdg.observe(lambda _: self._maybe_generate(), names="value")
        self.compare.observe(lambda _: self._on_compare(), names="value")
        self._sync_enabled()
        self._set_status("Upload a photo, give a path, or click <i>Sample photo</i>.")

    # ------------------------------------------------------------------ helpers
    def _set_status(self, msg: str, kind: str = "info"):
        color = {"info": "#555", "busy": "#b26b00", "ok": "#1a7f37", "error": "#c62828"}[kind]
        self.status.value = f'<span style="color:{color}">{msg}</span>'

    def _sync_enabled(self):
        self.height_mm.disabled = self.shape.value != "rectangle"
        self.bg_model.disabled = self.bg_shade.disabled = not self.remove_bg.value
        manual = self.face_mode.value == "manual"
        for wdg in (self.cx, self.cy, self.rx, self.ry):
            wdg.disabled = not manual
        off = self.face_mode.value == "off"
        self.face_weight.disabled = self.feather.disabled = off

    def settings(self) -> dict:
        return {n: getattr(self, n).value for n in SETTING_NAMES}

    def apply_settings(self, settings: dict):
        """Set many widgets at once (one refresh at the end). Unknown keys are ignored,
        so presets from older versions still load."""
        self._suspend = True
        try:
            for name, value in settings.items():
                if name in SETTING_NAMES:
                    try:
                        getattr(self, name).value = value
                    except Exception:  # e.g. an option that no longer exists
                        pass
        finally:
            self._suspend = False
        self.refresh()

    def reset_settings(self):
        """Back to the defaults (keeps the current photo)."""
        self.apply_settings(self._defaults)

    # ------------------------------------------------------------------ session
    def _save_settings(self):
        try:
            self.session_dir.mkdir(parents=True, exist_ok=True)
            data = {"photo_name": self.photo_name, "settings": self.settings()}
            if hasattr(self, "explorer"):
                data["explore_options"] = self.explorer.options()
            (self.session_dir / "settings.json").write_text(json.dumps(data, indent=1))
        except OSError:
            pass  # saving is best-effort; never break the UI over it

    def _save_photo(self):
        try:
            self.session_dir.mkdir(parents=True, exist_ok=True)
            self.photo.save(self.session_dir / "photo.png")
        except OSError:
            pass

    def restore_session(self) -> bool:
        """Reload the auto-saved photo and settings. Returns True if a session was found."""
        sfile, pfile = self.session_dir / "settings.json", self.session_dir / "photo.png"
        if not sfile.exists():
            return False
        data = json.loads(sfile.read_text())
        self.photo_name = data.get("photo_name", "photo")
        if pfile.exists():
            self.photo = load_image(pfile)
            self.export_name.value = self.photo_name
        self.apply_settings(data.get("settings", {}))
        if "explore_options" in data:
            self.explorer.set_options(data["explore_options"])
        if self.photo is not None and not self.auto.value:
            self._set_status("Restored your last session. Press <b>Generate</b>.", "ok")
        return True

    def load_preset(self, path: str | Path):
        """Apply settings from a saved file: a session settings.json, or the settings.json
        written next to an export."""
        data = json.loads(Path(path).expanduser().read_text())
        self.apply_settings(data.get("settings", data))

    def _make_board(self) -> Board:
        return make_board(self.settings())

    # ------------------------------------------------------------------ loading
    def _on_upload(self, change):
        files = change["new"]
        if not files:
            return
        f = files[0]
        self.photo_name = Path(f["name"]).stem
        self._set_photo(load_image(bytes(f["content"])))

    def _load(self, path: str):
        if not path:
            return
        try:
            self.photo_name = Path(path).expanduser().stem
            self._set_photo(load_image(Path(path).expanduser()))
        except Exception as e:  # show the problem in the UI rather than a traceback
            self._set_status(f"Couldn't load {path}: {e}", "error")

    def _load_sample(self):
        from skimage import data

        self.photo_name = "astronaut"
        self.zoom.value, self.off_y.value, self.off_x.value = 2.6, -0.5, -0.08
        self._set_photo(Image.fromarray(data.astronaut()))

    def _set_photo(self, img: Image.Image):
        self.photo = img
        self._save_photo()
        self.export_name.value = self.photo_name
        self._set_status(f"Loaded {img.size[0]}×{img.size[1]} photo.", "ok")
        self.refresh()

    # ------------------------------------------------------------------ preview
    def refresh(self):
        """Re-run the fast part of the pipeline (photo -> processed image + weights)."""
        if self._suspend:
            return
        self._save_settings()
        self._sync_enabled()
        board = self._make_board()
        self.board_info.value = (f"Peg spacing: <b>{board.peg_spacing_mm():.1f} mm</b> "
                                 f"(aim for ≥ 3 mm so fingers and thread fit)")
        if self.photo is None:
            return
        try:
            if self.remove_bg.value:
                self._set_status("Removing background… (first run downloads the model)", "busy")
            prep = prepare_from_settings(self.photo, self.settings())
        except Exception as e:
            self._set_status(f"Preview failed: {e}", "error")
            raise
        self.board, self.image, self.weights = prep.board, prep.image, prep.weights
        self.detected = prep.detected
        self._draw_previews(prep.face, prep.mask)
        if self.face_mode.value == "auto":
            self.face_info.value = ("Detected a face (red ellipse)." if self.detected else
                                    "<span style='color:#c62828'>No face detected — try Manual, "
                                    "zoom in, or raise local contrast.</span>")
        else:
            self.face_info.value = ""
        if self.auto.value:
            self.generate()
        elif self.result is not None and self._result_settings != self.settings():
            self._set_status("Settings changed — press <b>Generate</b> to update the result.", "busy")
        elif not self.remove_bg.value or "Removing" in self.status.value:
            self._set_status("Ready. Press <b>Generate</b>.", "info")

    def _draw_previews(self, face, mask):
        h, w = self.image.shape
        gray = (self.image * mask + 0.88 * (1 - mask)) * 255
        rgb = np.repeat(gray.astype(np.uint8)[:, :, None], 3, axis=2)
        if face is not None:
            cv2.ellipse(rgb, (int(face.cx * w), int(face.cy * h)),
                        (int(face.rx * w), int(face.ry * h)), 0, 0, 360, (220, 40, 40), 2)
        if self.face_mode.value == "manual" and self.detected is not None:
            d = self.detected
            cv2.ellipse(rgb, (int(d.cx * w), int(d.cy * h)), (int(d.rx * w), int(d.ry * h)),
                        0, 0, 360, (40, 120, 220), 1)
        self.img_photo.value = _png(rgb)
        wv = self.weights / max(float(self.weights.max()), 1e-6)
        heat = cv2.applyColorMap((wv * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        heat[mask == 0] = 225
        self.img_weights.value = _png(heat)

    def _copy_detected(self, _):
        if self.detected is None:
            self.face_info.value = "<span style='color:#c62828'>Nothing detected to copy.</span>"
            return
        d = self.detected
        self._suspend = True
        try:
            self.cx.value, self.cy.value, self.rx.value, self.ry.value = d.cx, d.cy, d.rx, d.ry
            self.face_mode.value = "manual"
        finally:
            self._suspend = False
        self.refresh()

    # ------------------------------------------------------------------ solve
    def _maybe_generate(self):
        if self._suspend:
            return
        self._save_settings()
        if self.auto.value and self.image is not None:
            self.generate()
        elif self.result is not None:
            self._set_status("Settings changed — press <b>Generate</b> to update the result.", "busy")

    def generate(self):
        if self.image is None:
            self._set_status("Load a photo first.", "error")
            return
        self.generate_btn.disabled = True
        self._set_status("Solving…", "busy")
        try:
            t = time.time()
            self.result = solve(self.board, self.image, self.weights, n_lines=self.n_lines.value,
                                thread_mm=self.thread_mm.value, darkness=self.darkness.value,
                                penalty=self.penalty.value, min_gap=self.min_gap.value)
            self._result_settings = self.settings()
            took = time.time() - t
        except Exception as e:
            self._set_status(f"Solve failed: {e}", "error")
            raise
        finally:
            self.generate_btn.disabled = False
        n = self.result.n_lines
        self.show_lines.max = n
        if self.show_lines.value != n:
            self.show_lines.value = n  # triggers _show_result
        else:
            self._show_result()
        self._show_compare()
        self.export_btn.disabled = False
        self._set_status(f"Solved {n} lines in {took:.1f} s.", "ok")

    def effort(self, lines: int | None = None) -> Effort:
        """Time/thread estimate for the current result at ``lines`` lines."""
        r = self.result
        lines = r.n_lines if lines is None else lines
        return estimate(lines, r.board.n_pegs, r.thread_length_mm(lines) / 1000,
                        pace=self.pace.value, pin_seconds=self.pin_seconds.value)

    def _on_pace(self):
        self._save_settings()
        if self._result_settings is not None:  # pace doesn't change the result itself
            self._result_settings.update(pace=self.pace.value, pin_seconds=self.pin_seconds.value)
        if self.result is not None:
            self._show_result()
            self._show_compare()

    def _show_result(self):
        if self.result is None:
            return
        k = self.show_lines.value
        self.img_result.value = _png(render(self.result, k, long_side_px=900, thread_mm=self.thread_mm.value))
        r = self.result
        u = r.useful_lines()
        hint = ("" if len(r.scores) == 0 else
                f"<span style='color:#666'>Overall darkness matched the photo at ~{u} lines; "
                "lines beyond that sharpen features but gray the background.</span>")
        self.result_info.value = (
            f"<b>{k}</b> lines · <b>{r.thread_length_mm(k) / 1000:.0f} m</b> of thread · "
            f"{r.board.n_pegs} pegs, {r.board.peg_spacing_mm():.1f} mm apart<br>"
            f"{self.effort(k).summary()}<br>{hint}")

    def _on_compare(self):
        self._save_settings()
        if self.result is not None:
            self._show_compare()

    def _show_compare(self):
        try:
            counts = [int(c) for c in self.compare.value.replace(",", " ").split()]
        except ValueError:
            counts = []
        counts = [c for c in counts if 0 < c <= self.result.n_lines] or [self.result.n_lines]
        items = []
        for c in counts:
            img = W.Image(value=_png(render(self.result, c, long_side_px=600, thread_mm=self.thread_mm.value)),
                          format="png", layout=W.Layout(width="300px"))
            caption = (f"<b>{c}</b> lines · {self.result.thread_length_mm(c) / 1000:.0f} m · "
                       f"{self.effort(c).short()}")
            items.append(W.VBox([W.HTML(caption), img]))
        self.compare_box.children = items

    # ------------------------------------------------------------------ export
    def export(self):
        if self.result is None:
            return
        name = (self.export_name.value.strip() or "stringart").replace("/", "_")
        out = self.output_dir / f"{name}-{datetime.now():%Y%m%d-%H%M%S}"
        ex.export(self.result, out, lines=self.show_lines.value, thread_mm=self.thread_mm.value,
                  settings=self._result_settings, source_image=self.image, photo=self.photo)
        self._scan_exports()
        self._set_status(f"Exported {self.show_lines.value} lines to <code>{out}</code> "
                         "(photo, settings, line pattern, preview, sequence, peg template).", "ok")

    def _scan_exports(self):
        self.exports.options = [(d.name, str(d)) for d in ex.list_exports(self.output_dir)]

    def load_export(self, folder: str | Path):
        """Restore an export: its settings, its photo (if saved), and its exact line
        pattern, which is shown as-is without re-solving."""
        folder = Path(folder).expanduser()
        meta = json.loads((folder / "settings.json").read_text())
        settings = dict(meta.get("settings", {}))
        if (folder / "photo.png").exists():
            self.photo = load_image(folder / "photo.png")
            self.photo_name = folder.name.rsplit("-", 2)[0]
            self.export_name.value = self.photo_name
            self._save_photo()
        auto = settings.pop("auto", self.auto.value)
        self.auto.value = False  # don't re-solve over the loaded pattern
        self.apply_settings(settings)
        self._suspend = True
        self.auto.value = auto
        self._suspend = False
        self._save_settings()

        board = make_board(self.settings())
        seq = ex.load_sequence(folder)
        self.result = Result(board=board, sequence=seq, scores=np.zeros(0, np.float32),
                             canvas=board.canvas_size(self.solver_res.value))
        self._result_settings = self.settings()
        n = self.result.n_lines
        self.show_lines.max = max(n, 1)
        self.show_lines.value = n
        self._show_result()
        self._show_compare()
        self.export_btn.disabled = False
        note = "" if (folder / "photo.png").exists() else " (this export has no saved photo, so the current photo is kept)"
        self._set_status(f"Loaded <code>{folder.name}</code>: {n} lines{note}.", "ok")

    def show(self):
        from IPython.display import display

        display(self.ui)
        return self


_THREAD_HELP = """
<div style="color:#666; font-size:90%; max-width:400px">
<b>Lines</b>: the solver's maximum. Use the slider under the result to see any smaller count.
<b>Thread width</b>: real thread diameter. Typical sewing thread is 0.1–0.2 mm.
<b>Line darkness</b>: above 1 makes each line count as darker, so you get fewer, cleaner lines.
<b>Background penalty</b>: 0 gives bold features on a grayer background; 1 keeps light areas
clean but may stop early.
</div>
"""
