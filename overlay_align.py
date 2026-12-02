"""The overlay alignment window: click landmark pairs on an overlay image and a
reference image, fit ``F`` (overlay-local um -> reference-local um), and apply.

``PairEditor`` holds the pairs and is pure (no Tk), so it is unit-tested on its
own. ``open_align_window`` builds the modal window around one. Nothing here
imports ``gui_app``; the caller passes the images in as ``ImageView``s.
"""
from itertools import zip_longest
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from geometry import Point
from landmark_fit import (MODELS, Alignment, FitResult, apply, at_minimum,
                          default_model, fit_all, to_reference_local)

try:  # Tk is only needed for the window; PairEditor works without it.
    import tkinter as tk
    from tkinter import ttk, messagebox
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    from matplotlib import transforms as mtransforms
    import matplotlib.patheffects as mpatheffects
except ImportError:  # pragma: no cover - depends on the Python build
    tk = None

MIN_PAIRS_NOTE = ("Add more pairs: with the minimum, the RMS is always near zero "
                  "and says nothing about the accuracy.")
NOT_MICROSCOPE_NOTE = ("This image is not tied to stage positions, so the overlay "
                       "will only be as accurate as its own placement.")
CLEAR_REFERENCE_QUESTION = "Clear the points on the reference?"
CLEAR_ALL_QUESTION = "Remove every pair?"
HELP_TEXT = ("Click a point on each image to make a pair. Scroll zooms, right- or "
             "middle-drag pans, drag a marker to move it.")

FONT_MAIN = ("Roboto", 10)
NOTE_COLOUR = "gray"
MARKER_COLOUR = "#00E5FF"      # cyan with a black outline: shows on grey and colour
SELECTED_COLOUR = "#FF2BD6"    # magenta for the selected pair
GRAB_TOL_PX = 8.0
ZOOM_STEP = 1.15
VIEW_PAD = 0.05
WINDOW_MIN_SIZE = (900, 640)
SIDE_NAMES = ("overlay", "reference")


class ImageView(NamedTuple):
    key: str
    name: str
    img_data: np.ndarray
    img_w: float
    img_h: float
    display_matrix: np.ndarray   # the layer's _image_affine(...).get_matrix()
    is_microscope: bool


class PairEditor:
    """Landmark pairs ``[overlay_pt, reference_pt]``; either side may be None."""

    def __init__(self, pairs=None):
        self.pairs: List[List[Optional[Point]]] = [list(p) for p in (pairs or [])]
        # Index of the pair the latest click started, while it is incomplete.
        # Only its unpaired point is moved by a repeat click on the same side,
        # so points kept from an earlier reference are never overwritten.
        self._pending: Optional[int] = None

    @staticmethod
    def _pt(pt) -> Point:
        return (float(pt[0]), float(pt[1]))

    def click(self, side: int, pt) -> int:
        """Fill the oldest pair missing ``side``; else, if the pair the latest
        click started holds an unpaired point on ``side``, move it; else start
        a new pair."""
        pt = self._pt(pt)
        other = 1 - side
        for i, pair in enumerate(self.pairs):
            if pair[side] is None and pair[other] is not None:
                pair[side] = pt
                if i == self._pending:
                    self._pending = None
                return i
        i = self._pending
        if i is not None and self.pairs[i][side] is not None and self.pairs[i][other] is None:
            self.pairs[i][side] = pt
            return i
        self.pairs.append([None, None])
        self.pairs[-1][side] = pt
        self._pending = len(self.pairs) - 1
        return self._pending

    def move(self, index: int, side: int, pt) -> None:
        self.pairs[index][side] = self._pt(pt)

    def remove(self, index: int) -> None:
        del self.pairs[index]
        if self._pending == index:
            self._pending = None
        elif self._pending is not None and self._pending > index:
            self._pending -= 1

    def clear(self) -> None:
        self.pairs = []
        self._pending = None

    def clear_side(self, side: int) -> None:
        for pair in self.pairs:
            pair[side] = None
        self.pairs = [p for p in self.pairs if p[0] is not None or p[1] is not None]
        self._pending = None

    def nearest(self, side: int, pt, tol: float) -> Optional[int]:
        best, best_d = None, tol
        for i, pair in enumerate(self.pairs):
            q = pair[side]
            if q is None:
                continue
            d = float(np.hypot(q[0] - pt[0], q[1] - pt[1]))
            if d <= best_d:
                best, best_d = i, d
        return best

    def complete_indices(self) -> List[int]:
        return [i for i, p in enumerate(self.pairs) if p[0] is not None and p[1] is not None]

    def complete(self) -> Tuple[np.ndarray, np.ndarray]:
        idx = self.complete_indices()
        src = np.array([self.pairs[i][0] for i in idx], dtype=float).reshape(-1, 2)
        dst = np.array([self.pairs[i][1] for i in idx], dtype=float).reshape(-1, 2)
        return src, dst

    def fits(self) -> Dict[str, FitResult]:
        return fit_all(*self.complete())

    @classmethod
    def from_alignment(cls, a: Alignment) -> "PairEditor":
        return cls([[None if p is None else cls._pt(p), None if q is None else cls._pt(q)]
                    for p, q in zip_longest(a.overlay_pts, a.reference_pts)])


class _Panel:
    """One image in its own axes, with zoom, pan, and marker dragging."""

    def __init__(self, window: "AlignWindow", parent, side: int):
        self.window, self.side = window, side
        self.view: Optional[ImageView] = None
        self.fig = Figure(figsize=(5.0, 4.0), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.fig.subplots_adjust(left=0.10, right=0.98, bottom=0.08, top=0.98)
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self._artists = []
        self._drag: Optional[int] = None      # pair index being dragged
        self._pan = None                      # (x_px, y_px, xlim, ylim)
        for name, cb in (("button_press_event", self._on_press),
                         ("motion_notify_event", self._on_motion),
                         ("button_release_event", self._on_release),
                         ("scroll_event", self._on_scroll)):
            self.canvas.mpl_connect(name, cb)

    # Frames: the left panel shows the overlay in its local frame (identity);
    # the right panel shows the reference through its display matrix.
    def matrix(self) -> np.ndarray:
        if self.side == 0 or self.view is None:
            return np.eye(3)
        return np.asarray(self.view.display_matrix, dtype=float)

    def to_local(self, x: float, y: float) -> Point:
        if self.side == 0:
            return (float(x), float(y))
        return to_reference_local(self.matrix(), (x, y))

    def to_display(self, pt: Point) -> Tuple[float, float]:
        x, y = apply(self.matrix(), [pt])[0]
        return float(x), float(y)

    def set_image(self, view: ImageView) -> None:
        self.view = view
        self.ax.clear()
        self._artists = []
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.tick_params(labelsize=8)
        w, h = view.img_w, view.img_h
        trans = mtransforms.Affine2D(self.matrix()) + self.ax.transData
        self.ax.imshow(view.img_data, extent=(-w / 2, w / 2, -h / 2, h / 2),
                       origin="upper", transform=trans, interpolation="nearest")
        self.fit_view()

    def fit_view(self) -> None:
        if self.view is None:
            return
        w, h = self.view.img_w / 2, self.view.img_h / 2
        corners = apply(self.matrix(), [(-w, -h), (w, -h), (w, h), (-w, h)])
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        pad = VIEW_PAD * max(hi - lo)
        self.ax.set_xlim(lo[0] - pad, hi[0] + pad)
        self.ax.set_ylim(lo[1] - pad, hi[1] + pad)
        self.canvas.draw_idle()

    def draw_markers(self) -> None:
        for a in self._artists:
            a.remove()
        self._artists = []
        outline = [mpatheffects.withStroke(linewidth=3, foreground="black")]
        for i, pair in enumerate(self.window.editor.pairs):
            pt = pair[self.side]
            if pt is None:
                continue
            x, y = self.to_display(pt)
            colour = SELECTED_COLOUR if i == self.window.selected else MARKER_COLOUR
            line, = self.ax.plot([x], [y], marker="x", markersize=10, markeredgewidth=2,
                                 color=colour, linestyle="none", path_effects=outline)
            text = self.ax.annotate(str(i + 1), (x, y), xytext=(6, 6),
                                    textcoords="offset points", color=colour,
                                    fontsize=10, fontweight="bold", path_effects=outline)
            self._artists += [line, text]
        self.canvas.draw_idle()

    def _hit(self, event) -> Optional[int]:
        """The pair whose marker on this side is within GRAB_TOL_PX of the pointer."""
        best, best_d = None, GRAB_TOL_PX
        for i, pair in enumerate(self.window.editor.pairs):
            pt = pair[self.side]
            if pt is None:
                continue
            px, py = self.ax.transData.transform(self.to_display(pt))
            d = float(np.hypot(px - event.x, py - event.y))
            if d <= best_d:
                best, best_d = i, d
        return best

    def _on_press(self, event) -> None:
        if event.inaxes is not self.ax or self.view is None:
            return
        if event.button in (2, 3):
            self._pan = (event.x, event.y, self.ax.get_xlim(), self.ax.get_ylim())
            return
        if event.button != 1 or event.xdata is None:
            return
        hit = self._hit(event)
        if hit is not None:
            self._drag = hit
            self.window.select(hit)
            return
        index = self.window.editor.click(self.side, self.to_local(event.xdata, event.ydata))
        self.window.selected = index
        self.window.refresh()

    def _on_motion(self, event) -> None:
        if self._pan is not None:
            x0, y0, (xa, xb), (ya, yb) = self._pan
            bbox = self.ax.bbox
            dx = (event.x - x0) * (xb - xa) / max(bbox.width, 1.0)
            dy = (event.y - y0) * (yb - ya) / max(bbox.height, 1.0)
            self.ax.set_xlim(xa - dx, xb - dx)
            self.ax.set_ylim(ya - dy, yb - dy)
            self.canvas.draw_idle()
        elif self._drag is not None and event.inaxes is self.ax and event.xdata is not None:
            self.window.editor.move(self._drag, self.side,
                                    self.to_local(event.xdata, event.ydata))
            self.draw_markers()

    def _on_release(self, event) -> None:
        if self._drag is not None:
            self._drag = None
            self.window.refresh()
        self._pan = None

    def _on_scroll(self, event) -> None:
        if event.inaxes is not self.ax or event.xdata is None:
            return
        f = 1.0 / ZOOM_STEP if event.button == "up" else ZOOM_STEP
        cx, cy = event.xdata, event.ydata
        xa, xb = self.ax.get_xlim()
        ya, yb = self.ax.get_ylim()
        self.ax.set_xlim(cx + (xa - cx) * f, cx + (xb - cx) * f)
        self.ax.set_ylim(cy + (ya - cy) * f, cy + (yb - cy) * f)
        self.canvas.draw_idle()


class AlignWindow:
    """The modal alignment window. ``editor`` and ``apply``/``cancel`` are public
    so the caller (and the smoke test) can drive it."""

    def __init__(self, master, overlay: ImageView, references: List[ImageView],
                 initial: Optional[Alignment], on_apply: Callable[[Alignment], None]):
        if not references:
            raise ValueError("no reference image to align to")
        self.overlay, self.references, self.on_apply = overlay, list(references), on_apply
        self.selected: Optional[int] = None
        self._model_clicked = False
        self._fits: Dict[str, FitResult] = {}

        keys = [r.key for r in self.references]
        if initial is not None and initial.reference_key in keys:
            self._ref_index = keys.index(initial.reference_key)
            self.editor = PairEditor.from_alignment(initial)
        else:
            # No reference, or it was deleted: default reference, overlay side only.
            self._ref_index = 0
            kept = initial.overlay_pts if initial is not None else []
            self.editor = PairEditor([[PairEditor._pt(p), None] for p in kept])

        self.top = top = tk.Toplevel(master)
        top.title('Align "%s"' % overlay.name)
        top.configure(background="white")
        top.minsize(*WINDOW_MIN_SIZE)
        top.transient(master)
        top.protocol("WM_DELETE_WINDOW", self.cancel)
        style = ttk.Style(top)
        style.configure("Align.TRadiobutton", background="white", font=FONT_MAIN)

        self.model_var = tk.StringVar(top, value="similarity")
        if initial is not None and initial.model in MODELS:
            self.model_var.set(initial.model)
            self._model_clicked = True
        self._build(top)
        top.bind("<Delete>", lambda e: self.remove_selected())
        top.bind("<BackSpace>", lambda e: self.remove_selected())

        self.panels[0].set_image(overlay)
        self.panels[1].set_image(self.reference)
        self._update_reference_note()
        self.refresh()
        self._grab()

    @property
    def reference(self) -> ImageView:
        return self.references[self._ref_index]

    # ---------- layout ----------
    def _build(self, top) -> None:
        images = ttk.Frame(top)
        images.pack(fill="both", expand=True, padx=8, pady=(8, 4))
        images.columnconfigure(0, weight=1, uniform="panel")
        images.columnconfigure(1, weight=1, uniform="panel")
        images.rowconfigure(2, weight=1)

        left_head = ttk.Frame(images)
        left_head.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Label(left_head, text="Overlay: %s" % self.overlay.name).pack(side="left")
        right_head = ttk.Frame(images)
        right_head.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        ttk.Label(right_head, text="Reference:").pack(side="left")
        self.ref_combo = ttk.Combobox(right_head, state="readonly", font=FONT_MAIN,
                                      values=[r.name for r in self.references])
        self.ref_combo.current(self._ref_index)
        self.ref_combo.bind("<<ComboboxSelected>>", self._on_reference_change)
        self.ref_combo.pack(side="left", padx=4, fill="x", expand=True)

        self.panels = []
        for side in (0, 1):
            holder = ttk.Frame(images, relief="solid", borderwidth=1)
            holder.grid(row=2, column=side, sticky="nsew",
                        padx=(0, 4) if side == 0 else (4, 0))
            self.panels.append(_Panel(self, holder, side))
        ttk.Button(left_head, text="Fit", command=self.panels[0].fit_view).pack(side="right")
        ttk.Button(right_head, text="Fit", command=self.panels[1].fit_view).pack(side="right")
        self.ref_note = ttk.Label(images, foreground=NOTE_COLOUR, wraplength=420,
                                  text=NOT_MICROSCOPE_NOTE)
        # Grey note directly under the reference drop-down.
        self.ref_note.grid(row=1, column=1, sticky="w", padx=(4, 0), pady=(2, 2))
        ttk.Label(images, foreground=NOTE_COLOUR, text=HELP_TEXT).grid(
            row=3, column=0, columnspan=2, sticky="w")

        bottom = ttk.Frame(top)
        bottom.pack(fill="x", padx=8, pady=(4, 8))
        bottom.columnconfigure(0, weight=1)
        cols = ("n", "overlay", "reference", "residual")
        self.table = ttk.Treeview(bottom, columns=cols, show="headings", height=6,
                                  selectmode="browse")
        for c, title, width in zip(cols, ("#", "overlay (µm)", "reference (µm)",
                                          "residual (µm)"), (40, 170, 170, 110)):
            self.table.heading(c, text=title)
            self.table.column(c, width=width, anchor="center", stretch=(c != "n"))
        self.table.grid(row=0, column=0, sticky="nsew")
        self.table.bind("<<TreeviewSelect>>", self._on_table_select)

        fit_box = ttk.Frame(bottom)
        fit_box.grid(row=0, column=1, sticky="n", padx=(12, 0))
        ttk.Label(fit_box, text="Fit:").pack(anchor="w")
        self.model_radios, self.model_info = {}, {}
        for model in MODELS:
            rb = ttk.Radiobutton(fit_box, text=model, value=model, variable=self.model_var,
                                 style="Align.TRadiobutton", command=self._on_model_click)
            rb.pack(anchor="w")
            info = ttk.Label(fit_box, foreground=NOTE_COLOUR, wraplength=220)
            info.pack(anchor="w", padx=(20, 0))
            self.model_radios[model], self.model_info[model] = rb, info
        self.min_note = ttk.Label(fit_box, foreground=NOTE_COLOUR, wraplength=220,
                                  text=MIN_PAIRS_NOTE)

        buttons = ttk.Frame(bottom)
        buttons.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Button(buttons, text="Remove pair", command=self.remove_selected).pack(side="left")
        ttk.Button(buttons, text="Clear all", command=self.clear_all).pack(side="left", padx=4)
        self.apply_btn = ttk.Button(buttons, text="Apply", command=self.apply)
        self.apply_btn.pack(side="right")
        ttk.Button(buttons, text="Cancel", command=self.cancel).pack(side="right", padx=4)

    def _grab(self) -> None:
        """Make the window modal. A window that is not mapped yet cannot take the
        grab, so retry briefly."""
        if not self.top.winfo_exists():
            return
        try:
            self.top.grab_set()
            self.top.focus_set()
        except tk.TclError:
            self.top.after(100, self._grab)

    # ---------- state ----------
    def refresh(self) -> None:
        """Refit and redraw everything after a change to the pairs."""
        n = len(self.editor.complete_indices())
        self._fits = self.editor.fits()
        if not self._model_clicked:
            self.model_var.set(default_model(self._fits, n))
        for model, rb in self.model_radios.items():
            fr = self._fits[model]
            rb.state(["disabled"] if fr.error else ["!disabled"])
            self.model_info[model].configure(
                text=fr.error if fr.error else "RMS %.2f µm" % fr.rms)
        model = self.model_var.get()
        if at_minimum(model, n):
            self.min_note.pack(anchor="w", pady=(6, 0))
        else:
            self.min_note.pack_forget()
        self.apply_btn.state(["!disabled"] if self._fits[model].matrix is not None
                             else ["disabled"])
        self._fill_table()
        for panel in self.panels:
            panel.draw_markers()

    def _fill_table(self) -> None:
        fr = self._fits.get(self.model_var.get())
        res = {}
        if fr is not None and fr.residuals is not None:
            res = dict(zip(self.editor.complete_indices(), fr.residuals))
        fmt = lambda p: "" if p is None else "(%.1f, %.1f)" % p
        # Reference points are stored reference-local but shown in the display
        # µm of the right panel's axes, so the table matches what you click.
        ref_panel = self.panels[1]
        ref_fmt = lambda p: "" if p is None else fmt(ref_panel.to_display(p))
        self.table.delete(*self.table.get_children())
        for i, (o, r) in enumerate(self.editor.pairs):
            self.table.insert("", "end", iid=str(i), values=(
                i + 1, fmt(o), ref_fmt(r), "%.2f" % res[i] if i in res else ""))
        if self.selected is not None and self.selected < len(self.editor.pairs):
            self.table.selection_set(str(self.selected))
        else:
            self.selected = None

    def select(self, index: Optional[int]) -> None:
        self.selected = index
        if index is not None:
            self.table.selection_set(str(index))
        for panel in self.panels:
            panel.draw_markers()

    def _on_table_select(self, event=None) -> None:
        sel = self.table.selection()
        index = int(sel[0]) if sel else None
        if index != self.selected:
            self.select(index)

    def _on_model_click(self) -> None:
        self._model_clicked = True
        self.refresh()

    def _update_reference_note(self) -> None:
        if self.reference.is_microscope:
            self.ref_note.grid_remove()
        else:
            self.ref_note.grid()

    def _on_reference_change(self, event=None) -> None:
        new = self.ref_combo.current()
        if new == self._ref_index or new < 0:
            return
        if any(p[1] is not None for p in self.editor.pairs):
            if not messagebox.askyesno("Change reference", CLEAR_REFERENCE_QUESTION,
                                       parent=self.top):
                self.ref_combo.current(self._ref_index)
                return
            self.editor.clear_side(1)
            self.selected = None
        self._ref_index = new
        self.panels[1].set_image(self.reference)
        self._update_reference_note()
        self.refresh()

    def remove_selected(self) -> None:
        if self.selected is None or self.selected >= len(self.editor.pairs):
            return
        self.editor.remove(self.selected)
        self.selected = None
        self.refresh()

    def clear_all(self) -> None:
        if not self.editor.pairs:
            return
        if messagebox.askyesno("Clear all", CLEAR_ALL_QUESTION, parent=self.top):
            self.editor.clear()
            self.selected = None
            self.refresh()

    # ---------- closing ----------
    def apply(self) -> None:
        fits = self.editor.fits()
        model = self.model_var.get()
        fr = fits.get(model)
        if fr is None or fr.matrix is None:
            return
        src, dst = self.editor.complete()
        alignment = Alignment(
            reference_key=self.reference.key, model=model,
            overlay_pts=[(float(x), float(y)) for x, y in src],
            reference_pts=[(float(x), float(y)) for x, y in dst],
            matrix=fr.matrix, rms=fr.rms)
        self.on_apply(alignment)
        self._close()

    def cancel(self) -> None:
        self._close()

    def _close(self) -> None:
        if self.top.winfo_exists():
            try:
                self.top.grab_release()
            except tk.TclError:
                pass
            self.top.destroy()


def open_align_window(master, overlay: ImageView, references: List[ImageView],
                      initial: Optional[Alignment],
                      on_apply: Callable[[Alignment], None]) -> AlignWindow:
    """Open the modal alignment window. ``references`` come filtered and ordered
    (microscope images first, newest first); the first is the default.
    ``on_apply`` gets the new Alignment; Cancel or closing calls nothing.
    Returns the window object (its ``editor``, ``apply`` and ``cancel`` are
    public); callers may ignore it."""
    if tk is None:
        raise RuntimeError("tkinter is not available")
    return AlignWindow(master, overlay, references, initial, on_apply)
