"""The main application window.

Everything on screen is drawn from one plan's `waypoints` list -- the same list
the hardware executes -- so the preview cannot disagree with the cut.
"""

import datetime
import math
import os
import queue
import re
import tempfile
import threading
import time
import webbrowser
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib import transforms as mtransforms
from matplotlib.ticker import MaxNLocator
import matplotlib.patches as mpatches

from geometry import Point, _rect_from_centre, _rotate_points
from plan_types import (FAST, SAFE, Mode, WorkMode, PlanResult, Waypoint,
                        parse_waypoints, plan_from_waypoints, reverse_plan,
                        translate_plan)
from design_file import read_design, write_design, write_outline
from path_rectangle import build_plan_rectangle, rect_regions, is_axis_aligned
from path_free import build_plan_free, leftover_um2, SHAPELY_AVAILABLE
import hardware
import image_acquisition
from overlay_image import prepare_image
from landmark_fit import Alignment, flatten, overlay_display_matrix
from overlay_align import ImageView, open_align_window
from image_acquisition import get_coord_image_sync
from gui_widgets import (ToolTip, PlaceholderEntry, HoldToRepeat, ScrollPanel,
                         PointTable, format_trimmed_number)

APP_TITLE = "Flake Cutter"
PROJECT_URL = "https://github.com/dgglab/Flake-Laser-Cutter"
ALIGN_TIP = ("Line the selected image up with a microscope image (or another "
             "image) by clicking the same features in both.")
WINDOW_SIZE = "1300x830"
WINDOW_MIN_SIZE = (1100, 700)
# Smallest the plot is allowed to get. It otherwise fills whatever the header, the
# footer and the instructions leave, so dragging the window bigger grows the plot.
CANVAS_MIN_SIZE = (420, 300)

CUT_COLOUR = "#B04A4A"        # fast cut
SAFE_CUT_COLOUR = "#2F6FB0"   # line-scan cut
SAFE_FILL = "#A8BFA8"
SAFE_EDGE = "#4F7F55"
REMOVE_FILL = "#E2B3B3"
REMOVE_EDGE = "#9B3C3C"
TRAVEL_COLOUR = "#9AA0A6"
START_COLOUR = "#7F848E"
END_COLOUR = "#6F1AC4"
STAGE_COLOUR = "#48124f"
RUBBER_SAFE_COLOUR = "#55A155"    # cursor-to-last-point line, SAFE polygon
RUBBER_REMOVE_COLOUR = "#D06666"  # ... and REMOVE polygon
GRID_ALPHA = 0.28

# 20% tints of the keep and remove edge colours over white, for the draw buttons.
SAFE_BTN_BG = "#DCE5DD"
SAFE_BTN_ACTIVE = "#C9DCCC"
REMOVE_BTN_BG = "#EBD8D8"
REMOVE_BTN_ACTIVE = "#E0C4C4"

FONT_MAIN = ("Roboto", 10)
FONT_HEADER = ("Roboto", 14, "bold")
FONT_SECTION = ("Roboto", 10, "bold")

# The axes box as a fraction of the figure, so the plot keeps the same margins
# whatever size the window gives it.
AXES_RECT = dict(left=0.06, right=0.98, bottom=0.07, top=0.97)

# An uploaded or pasted image carries no scale information, so its width on the
# sample has to be assumed.
PASTED_IMAGE_WIDTH_UM = 110.0

# Longest side, in pixels, that an image layer is drawn at. Every redraw
# resamples every pixel, so a full-resolution screenshot would make each slider
# step lag; 2048 px across a 110 um field is still finer than the spot.
IMAGE_DISPLAY_MAX_PX = 2048

# How a typed point is reached in "Define waypoints": the word in the table and
# the (laser_on, cut_type) it stands for.
POINT_MOVES = {"fast": (True, FAST), "slow": (True, SAFE), "off": (False, FAST)}
POINTS_HELP = (
    "Type into the empty last row to add a point. Select cells as in a spreadsheet "
    "and press Delete to clear them; a row left with no X or Y disappears. Press on "
    "fast, slow or off and drag to set many rows at once. Ctrl+V pastes columns "
    "copied from a spreadsheet.\n\n"
    "fast: laser on, plain stage move at the cut speed, along X or Y only.\n"
    "slow: laser on, WITec line scan, at any angle; about 9 s each.\n"
    "off: laser off, stage move at the travel speed.")

# ttk.Scale clamps its variable to this range, so the lower bound has to be
# small enough to undo a badly oversized image.
LAYER_SCALE_RANGE = (0.01, 5.0)

# Smallest and largest visible span, um. The upper bound has to cover a stage
# that is millimetres from the origin, the lower keeps the transform sane.
VIEW_SPAN_LIMITS = (0.5, 40000.0)
ZOOM_STEP = 1.15


SHAPELY_MISSING = "Free shapes need shapely. Install it with:  pip install shapely"

INSTRUCTIONS_STEPS = (
    "1.  Enable COM Automation in the WITec software.\n"
    "2.  Use \"Get microscope image\" (right-hand panel).\n"
    "3.  If needed, paste extra images with Ctrl+V, then change their size and opacity in\n"
    "      the right-hand panel.\n"
    "4.  Use the left panel to define a rectangle, draw a free shape, or type in waypoints.\n"
    "5.  Free shape: choose remove or keep, click each point of the shape, hold Shift for a\n"
    "      straight edge, press Enter to close. An area to keep is optional.\n"
    "6.  Free shape: press \"Plan the cut\" again after changing the spot size, overlap,\n"
    "      clearance or line-scan settings.\n"
    "7.  Inspect the cut using \"Walk through the cut\" in the left panel. Tick \"Cut in\n"
    "      reverse order\" there to run the same path from its last move to its first.\n"
    "8.  Run the cut.\n"
    "9.  If saving run data is enabled, the file is saved in the \"run_data\" folder,\n"
    "      and it includes the waypoints."
)
# Its own label, because a Tk label cannot bold part of its text.
INSTRUCTIONS_BOLD = "RECOMMENDED: USE 40% LASER POWER."
INSTRUCTIONS_TAIL = (
    "The default values are optimised for this power. The device is not perfect and there is\n"
    "some drift: allow for roughly 1 µm of offset between what you draw and what you get."
)

# Parameters that change the shape of a free-mode plan. The rest -- speeds,
# offsets, line-scan timing -- only affect how the path is executed, so editing
# one must not throw the plan away.
FREE_GEOMETRY_KEYS = {"beam_size", "overlap", "beam_margin_um",
                      "isolation_width_um", "drift_allowance_um",
                      "safe_layers_outer", "safe_layers_inner", "safe_edge_gap_um"}


@dataclass
class LayerState:
    """Only an image layer carries a transform. The stage outline uses the offset
    alone, and the cut path is drawn from the waypoints as they are, so the
    preview cannot disagree with what gets cut."""
    key: str
    name: str
    visible: bool = True
    opacity: float = 1.0
    scale: float = 1.0
    rotation: float = 0.0
    # Calibration turn, kept apart from `rotation` so the slider and Reset only
    # ever move the user's own nudge on top of it.
    base_rotation: float = 0.0
    x_offset: float = 0.0
    y_offset: float = 0.0
    # Mirrored in the image's own frame, before the rotation.
    flip_x: bool = False
    flip_y: bool = False
    is_image: bool = False
    img_data: Optional[np.ndarray] = None
    img_w: float = 0.0
    img_h: float = 0.0
    # Set once the image is aligned to another by landmarks; it is then drawn
    # through the alignment and its own placement above is ignored.
    align: Optional[Alignment] = None


def align_dependents(layers: Dict[str, "LayerState"], key: str) -> List[str]:
    """Names of the overlays aligned to layer `key`. Such a layer cannot itself
    be aligned: that would make a chain, and aligning it would move them."""
    return [lay.name for lay in layers.values()
            if lay.align is not None and lay.align.reference_key == key]


def microscope_insert_index(layer_order: List[str], layers: Dict[str, "LayerState"]) -> int:
    """Index at which a new microscope image goes: just under the cut path, but
    never below an aligned overlay (it would hide it)."""
    idx = layer_order.index("path") + 1
    for i, k in enumerate(layer_order):
        if layers[k].align is not None:
            idx = max(idx, i + 1)
    return idx


def _display_pixels(image) -> np.ndarray:
    """RGBA pixels to draw, shrunk to IMAGE_DISPLAY_MAX_PX on the long side."""
    image = image.convert("RGBA")
    if max(image.size) > IMAGE_DISPLAY_MAX_PX:
        image.thumbnail((IMAGE_DISPLAY_MAX_PX, IMAGE_DISPLAY_MAX_PX))
    return np.asarray(image)


class RunWorker(threading.Thread):
    """Runs hardware.cut() off the GUI thread so Stop stays responsive."""

    def __init__(self, waypoints, params: Dict[str, float], stage_offset,
                 out_queue: "queue.Queue"):
        super().__init__(daemon=True)
        self._waypoints = waypoints
        self._p = params
        self._offset = stage_offset
        self._q = out_queue
        self._abort = False

    def abort(self):
        self._abort = True

    def run(self):
        try:
            # The one place the stage offset is applied: the waypoints stay in
            # displayed coordinates, and the crosshair-to-laser offset and the
            # stage-origin offset are summed on the way to the instrument.
            events, missed = hardware.cut(
                self._waypoints,
                cut_speed=self._p["cut_speed"],
                travel_speed=self._p["travel_speed"],
                linescan_points=int(self._p["linescan_points"]),
                linescan_integration_time=self._p["linescan_integration_time"],
                delta_x=self._p["delta_x"] + self._offset[0],
                delta_y=self._p["delta_y"] + self._offset[1],
                on_progress=lambda i, n: self._q.put(("progress", i, n)),
                should_abort=lambda: self._abort,
            )
            self._q.put(("timing", events, missed, self._abort))
        except Exception as e:
            self._q.put(("failed", f"The run failed — {e}"))
        finally:
            self._q.put(("done",))


class FlakeCutterApp:
    AXIS_XLIM = (-60.0, 60.0)
    AXIS_YLIM = (-40.0, 40.0)
    STAGE_W = 110.0
    STAGE_H = 70.0

    def __init__(
        self,
        root: tk.Tk,
        parameters: Dict[str, float],
        version_info: str = "",
    ):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry(WINDOW_SIZE)
        self.root.minsize(*WINDOW_MIN_SIZE)

        self.defaults: Dict[str, float] = dict(parameters)
        self.version_info = version_info
        self.save_run_var = tk.BooleanVar(value=True)
        self.run_name_var = tk.StringVar(value=self._default_run_name())

        # WITec stage coordinate of the displayed origin: witec = displayed +
        # stage_offset. Set by the first microscope image, applied only on the way
        # to the instrument, never stored in the waypoints. Not the
        # crosshair-to-laser offset, which is delta_x/delta_y.
        self.stage_offset = (0.0, 0.0)
        self._origin_set = False
        # The last microscope image's calibration, for the run log.
        self._image_snapshot = None
        # Visible window on the sample, in displayed coordinates. Ctrl+scroll
        # zooms it and Ctrl+drag pans it, so an image taken far away is reachable
        # even though the axes start centred on the origin.
        self.view_xlim = self.AXIS_XLIM
        self.view_ylim = self.AXIS_YLIM

        self._setup_style()

        self.entries: Dict[str, PlaceholderEntry] = {}
        self.entry_order: List[PlaceholderEntry] = []
        self.status_var = tk.StringVar(value="Ready.")
        self.current_mode = Mode.CUTOUT
        self.work_mode = WorkMode.RECTANGLE

        self.plan: Optional[PlanResult] = None
        self._imported_from: Optional[str] = None   # set in imported mode only
        self._run_started: Optional[datetime.datetime] = None
        self._worker: Optional[RunWorker] = None
        self._q: queue.Queue = queue.Queue()

        self.image_count = 0        # pasted or uploaded images
        self.microscope_count = 0   # images fetched from WITec, all kept

        # Free-shape drawing state
        self.safe_poly_pts: List[Point] = []
        self.remove_poly_pts: List[Point] = []
        self._drawing_target: Optional[str] = None
        self._last_poly: Optional[str] = None     # what Undo falls back to
        self._cursor_pt: Optional[Point] = None   # live end of the rubber-band line
        self._poly_closed = {"safe": False, "remove": False}
        self._free_plan_dirty = True

        # What the last read of the "Define waypoints" table found: the rows
        # left half-filled, and the points used, numbered as in the table.
        self._defined_incomplete: List[int] = []
        self._defined_points: List[Tuple[int, float, float]] = []

        # timeline_index counts waypoint-to-waypoint segments already drawn:
        # 0 draws nothing, the full count draws the whole path.
        self.timeline_index = 0
        self._hold_next = HoldToRepeat(self.root, self._timeline_next)
        self._hold_prev = HoldToRepeat(self.root, self._timeline_prev)

        self._updating_layer_controls = False
        # The open alignment window, if any; see _dialog_open.
        self._align_window = None
        # Redraws asked for while one is already waiting; see _when_idle.
        self._idle_jobs = set()
        # Microscope images are added as they are fetched, each one under the
        # cut path and the field of view but over the one before it.
        self.layers: Dict[str, LayerState] = {
            "stage": LayerState("stage", "Field of view", True, 1.0),
            "path": LayerState("path", "Cut path", True, 1.0),
        }
        self.layer_order: List[str] = ["stage", "path"]

        self.main = ttk.Frame(root, padding=10)
        self.main.pack(fill="both", expand=True)
        self.main.columnconfigure(0, weight=0)
        self.main.columnconfigure(1, weight=1)
        self.main.columnconfigure(2, weight=0)
        self.main.rowconfigure(0, weight=1)

        # All three columns scroll only when their contents do not fit, and the
        # middle one stretches so the plot grows with the window.
        self.left_panel = ScrollPanel(self.main, width=420, padding=(6, 2, 12, 2))
        self.left_panel.frame.grid(row=0, column=0, sticky="ns")
        self.left = self.left_panel.inner

        # Stretched, so the plot inside it fills whatever is left over.
        self.centre_panel = ScrollPanel(self.main, padding=(8, 6, 8, 6), stretch=True)
        self.centre_panel.frame.grid(row=0, column=1, sticky="nsew")
        self.preview_frame = self.centre_panel.inner

        self.right_panel = ScrollPanel(self.main, width=320, padding=(12, 6, 6, 6))
        self.right_panel.frame.grid(row=0, column=2, sticky="ns")
        self.layer_panel = self.right_panel.inner

        self._panels = (self.left_panel, self.centre_panel, self.right_panel)
        self.root.bind_all("<MouseWheel>", self._on_mousewheel, add="+")

        self._build_controls()
        self._build_preview()
        self._build_layer_panel()

        self.root.bind_all("<Control-v>", self._paste_image_from_clipboard)
        self.root.bind_all("<Control-V>", self._paste_image_from_clipboard)
        self.root.bind_all("<Return>", self._on_enter_key, add="+")
        self.root.bind_all("<KP_Enter>", self._on_enter_key, add="+")

        self.update_preview()
        self._poll_worker_queue()

    def _mark_free_dirty(self):
        self._free_plan_dirty = True
        if self.work_mode == WorkMode.FREE_FEATURE:
            self.plan = None
            self.timeline_index = 0

    def _on_mousewheel(self, event):
        """Scroll whichever of the three panels the pointer is over."""
        widget = self.root.winfo_containing(event.x_root, event.y_root)
        if widget is None:
            return
        for panel in self._panels:
            if panel.holds(widget):
                panel.wheel(event.delta)
                return

    def _setup_style(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="white")
        style.configure("TLabel", background="white", foreground="black", font=FONT_MAIN)
        style.configure("Header.TLabel", font=FONT_HEADER)
        style.configure("Section.TLabel", font=FONT_SECTION)
        style.configure("TButton", font=FONT_MAIN, padding=4)
        style.configure("TCheckbutton", background="white", font=FONT_MAIN)
        style.configure("Danger.TButton", foreground="white", background="#8B0000")
        style.configure("Safe.TButton", background=SAFE_BTN_BG)
        style.map("Safe.TButton", background=[("active", SAFE_BTN_ACTIVE)])
        style.configure("Remove.TButton", background=REMOVE_BTN_BG)
        style.map("Remove.TButton", background=[("active", REMOVE_BTN_ACTIVE)])

    def _add_entry(self, parent, key: str, label: str, row: int, tooltip: str = None):
        """Returns (label_widget, entry) so callers can show/hide the pair."""
        lbl = ttk.Label(parent, text=label)
        lbl.grid(row=row, column=0, sticky="w", pady=0)
        ent = PlaceholderEntry(parent, str(self.defaults[key]),
                               on_change=lambda k=key: self._on_param_change(k), width=16)
        ent.grid(row=row, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=0)
        ent.bind("<Return>", self._on_enter_move_next)
        if tooltip:
            ToolTip(lbl, tooltip)
            ToolTip(ent, tooltip)
        self.entries[key] = ent
        self.entry_order.append(ent)
        return lbl, ent

    def _on_param_change(self, key: Optional[str] = None):
        # Only a parameter that changes the geometry throws a planned free cut away.
        if self.work_mode == WorkMode.FREE_FEATURE and (key is None or key in FREE_GEOMETRY_KEYS):
            self._mark_free_dirty()
        self.update_preview()

    def _on_enter_move_next(self, event):
        w = event.widget
        if w in self.entry_order:
            idx = self.entry_order.index(w)
            # Skip boxes belonging to a hidden section, or Enter would move the
            # cursor somewhere off screen.
            nxt = next((e for e in self.entry_order[idx + 1:] if e.winfo_ismapped()), None)
            if nxt is not None:
                nxt.focus_set()
                nxt.icursor("end")
            else:
                self.update_preview()
        return "break"

    def _build_controls(self):
        title_lbl = ttk.Label(self.left, text=APP_TITLE, style="Header.TLabel")
        title_lbl.grid(row=0, column=0, sticky="w", pady=(0, 4))
        ToolTip(title_lbl, "Made by Wiktor Kwapinski. " + self.version_info)

        frame_mode = ttk.Frame(self.left)
        frame_mode.grid(row=1, column=0, sticky="ew")
        for col in range(2):
            frame_mode.columnconfigure(col, weight=1)
        self.btn_rect_mode = ttk.Button(frame_mode, text="✓ Rectangle", command=lambda: self._set_workmode(WorkMode.RECTANGLE))
        self.btn_free_mode = ttk.Button(frame_mode, text="Free shape", command=lambda: self._set_workmode(WorkMode.FREE_FEATURE))
        self.btn_import_wp = ttk.Button(frame_mode, text="Import waypoints", command=self._import_waypoints)
        self.btn_define_wp = ttk.Button(frame_mode, text="Define waypoints", command=lambda: self._set_workmode(WorkMode.DEFINED))
        for i, btn in enumerate((self.btn_rect_mode, self.btn_free_mode,
                                 self.btn_import_wp, self.btn_define_wp)):
            btn.grid(row=i // 2, column=i % 2, sticky="ew",
                     padx=(0, 2) if i % 2 == 0 else (2, 0), pady=2)
        ToolTip(self.btn_import_wp,
                "Cut a path from a file instead of drawing one: a saved waypoint "
                "file, a run log, or any text with waypoints in it. The "
                "coordinates are taken as they are, in displayed µm.")
        ToolTip(self.btn_define_wp,
                "Type the path in point by point: an X and a Y for each point, and "
                "whether the laser moves there fast, slow or off.")

        self.frame_rect_geom = ttk.Frame(self.left)
        self.frame_rect_geom.grid(row=2, column=0, sticky="ew")
        self.frame_rect_geom.columnconfigure(1, weight=1)
        self._add_entry(self.frame_rect_geom, "center_x", "Centre X (µm)", 1)
        self._add_entry(self.frame_rect_geom, "center_y", "Centre Y (µm)", 2)
        self._add_entry(self.frame_rect_geom, "rect_w", "Width (µm)", 3)
        self._add_entry(self.frame_rect_geom, "rect_h", "Height (µm)", 4)
        # Only the outward spiral reads kerf, so it is hidden in REMOVE mode.
        self.lbl_kerf, self.ent_kerf = self._add_entry(self.frame_rect_geom, "kerf_width", "Kerf width (µm)", 5)
        self._add_entry(self.frame_rect_geom, "rotation_deg", "Rotation (°)", 6)

        self.frame_cut_strategy = ttk.Frame(self.left)
        self.frame_cut_strategy.grid(row=3, column=0, sticky="ew")
        self.frame_cut_strategy.columnconfigure(0, weight=1)
        self.frame_cut_strategy.columnconfigure(1, weight=1)
        self.mode_remove_btn = ttk.Button(self.frame_cut_strategy, text="Remove the shape", command=lambda: self._set_cut_mode(Mode.REMOVE))
        self.mode_cutout_btn = ttk.Button(self.frame_cut_strategy, text="✓ Cut around the rectangle", command=lambda: self._set_cut_mode(Mode.CUTOUT))
        self.mode_remove_btn.grid(row=0, column=0, sticky="ew", padx=(0, 2), pady=2)
        self.mode_cutout_btn.grid(row=0, column=1, sticky="ew", padx=(2, 0), pady=2)

        self.frame_free_controls = ttk.Frame(self.left)
        self.frame_free_controls.grid(row=4, column=0, sticky="ew")
        self.frame_free_controls.columnconfigure(1, weight=1)
        ttk.Label(self.frame_free_controls,
                  text="Click to place points.  Shift = straight edge.  Enter = close.",
                  foreground="gray").grid(row=1, column=0, columnspan=3, sticky="w")

        btn_grid = ttk.Frame(self.frame_free_controls)
        btn_grid.grid(row=2, column=0, columnspan=3, sticky="ew")
        for i in range(3):
            btn_grid.columnconfigure(i, weight=1)

        self.btn_draw_safe = ttk.Button(btn_grid, text="Draw area to keep", style="Safe.TButton", command=lambda: self._start_draw("safe"))
        self.btn_close_poly = ttk.Button(btn_grid, text="Close shape", command=self._close_current_poly)
        self.btn_clear_safe = ttk.Button(btn_grid, text="Clear keep area", style="Safe.TButton", command=lambda: self._clear_poly("safe"))
        self.btn_draw_remove = ttk.Button(btn_grid, text="Draw area to remove", style="Remove.TButton", command=lambda: self._start_draw("remove"))
        self.btn_undo_pt = ttk.Button(btn_grid, text="Undo point", command=self._undo_poly_point)
        self.btn_clear_remove = ttk.Button(btn_grid, text="Clear remove area", style="Remove.TButton", command=lambda: self._clear_poly("remove"))

        self.btn_draw_safe.grid(row=0, column=0, sticky="ew", pady=2)
        self.btn_close_poly.grid(row=0, column=1, sticky="ew", pady=2)
        self.btn_clear_safe.grid(row=0, column=2, sticky="ew", pady=2)
        self.btn_draw_remove.grid(row=1, column=0, sticky="ew", pady=2)
        self.btn_undo_pt.grid(row=1, column=1, sticky="ew", pady=2)
        self.btn_clear_remove.grid(row=1, column=2, sticky="ew", pady=2)

        self.btn_plan_free = ttk.Button(self.frame_free_controls, text="Plan the cut", command=self._plan_free_cut)
        self.btn_plan_free.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(6, 2))

        # Shares row 4 with the free-shape controls; only one of the two is shown.
        self.frame_defined = ttk.Frame(self.left)
        self.frame_defined.grid(row=4, column=0, sticky="ew")
        ttk.Label(self.frame_defined,
                  text="One row per point, in µm. The first point is where the cut "
                       "starts, and it is reached with the laser off.",
                  foreground="gray", wraplength=396).grid(row=0, column=0, sticky="w")
        self.point_table = PointTable(self.frame_defined, on_change=self._on_points_changed,
                                      font=FONT_MAIN)
        self.point_table.canvas.grid(row=1, column=0, sticky="w", pady=(4, 4))
        ttk.Label(self.frame_defined, text=POINTS_HELP, foreground="gray", justify="left",
                  wraplength=396).grid(row=2, column=0, sticky="w")

        self.frame_timeline = ttk.Frame(self.left)
        self.frame_timeline.grid(row=5, column=0, sticky="ew")
        self.frame_timeline.columnconfigure(0, weight=1)
        ttk.Label(self.frame_timeline, text="Walk through the cut",
                  style="Section.TLabel").grid(row=0, column=0, sticky="w", pady=(4, 2))

        self.reverse_var = tk.BooleanVar(value=False)
        self.chk_reverse = ttk.Checkbutton(
            self.frame_timeline, text="Cut in reverse order",
            variable=self.reverse_var, command=self._on_reverse_toggle)
        self.chk_reverse.grid(row=1, column=0, sticky="w", pady=(0, 2))
        ToolTip(self.chk_reverse,
                "Runs the same path from its last move to its first. Every cut is "
                "identical and in the same place -- only the order changes, so the "
                "shape and the settings do not have to be touched. The laser is "
                "switched to match the new order, and the preview and the run log "
                "always show the order that will actually be cut.")

        tl = ttk.Frame(self.frame_timeline)
        tl.grid(row=2, column=0, sticky="ew", pady=(2, 2))
        # No command= on the step buttons: HoldToRepeat drives them from the
        # press, and a command would fire again on release.
        self.btn_prev_step = ttk.Button(tl, text="Prev step")
        self.btn_next_step = ttk.Button(tl, text="Next step")
        self.btn_reset = ttk.Button(tl, text="Rewind", command=self._timeline_reset)
        self.btn_show_all = ttk.Button(tl, text="Show all", command=self._timeline_show_all)
        self.btn_prev_step.grid(row=0, column=0, sticky="ew", padx=2)
        self.btn_next_step.grid(row=0, column=1, sticky="ew", padx=2)
        self.btn_reset.grid(row=0, column=2, sticky="ew", padx=2)
        self.btn_show_all.grid(row=0, column=3, sticky="ew", padx=2)
        for i in range(4):
            tl.columnconfigure(i, weight=1)

        self._hold_next.bind(self.btn_next_step)
        self._hold_prev.bind(self.btn_prev_step)

        self.timeline_label = ttk.Label(self.frame_timeline, text="Step: 0 / 0")
        self.timeline_label.grid(row=3, column=0, sticky="w")

        self.frame_laser = ttk.Frame(self.left)
        self.frame_laser.grid(row=6, column=0, sticky="ew")
        self.frame_laser.columnconfigure(1, weight=1)
        ttk.Label(self.frame_laser, text="Laser and motion", style="Section.TLabel").grid(row=0, column=0, columnspan=3, sticky="w", pady=(4, 2))
        self._add_entry(self.frame_laser, "cut_speed", "Cut speed (µm/s)", 1)
        self._add_entry(self.frame_laser, "travel_speed", "Travel speed (µm/s)", 2)
        spot = self._add_entry(self.frame_laser, "beam_size", "Spot size (µm)", 3)
        overlap = self._add_entry(self.frame_laser, "overlap", "Overlap (µm)", 4,
                                  "Spot size minus overlap is the step between cut lines, so the "
                                  "lines overlap by this much. At most 90% of the spot size.")
        margin = self._add_entry(self.frame_laser, "beam_margin_um", "Extra clearance (µm)", 5,
                                 "Extra room beyond the half-spot clearance, for ablation that reaches "
                                 "past the spot itself. The larger this is, the further every cut stays "
                                 "from material you are keeping. Negative cuts into it instead, by as "
                                 "much as you ask for.")
        # Only a planned shape reads these three; a typed or imported path is cut
        # exactly as it stands.
        self._shape_rows = (spot, overlap, margin)
        self._add_entry(self.frame_laser, "delta_x", "Laser offset X (µm)", 6,
                        "Added to every X coordinate sent to the stage. If the burn mark lands "
                        "1 µm to the right of the crosshair, set this to -1.")
        self._add_entry(self.frame_laser, "delta_y", "Laser offset Y (µm)", 7,
                        "Added to every Y coordinate sent to the stage. If the burn mark lands "
                        "1 µm above the crosshair, set this to -1.")

        self.frame_fill = ttk.Frame(self.left)
        self.frame_fill.grid(row=7, column=0, sticky="ew")
        self.frame_fill.columnconfigure(1, weight=1)
        ttk.Label(self.frame_fill, text="Fill and line scans", style="Section.TLabel").grid(row=0, column=0, columnspan=3, sticky="w", pady=(4, 2))
        self.fill_vertical_var = tk.BooleanVar(value=False)
        self.chk_fill_vertical = ttk.Checkbutton(
            self.frame_fill, text="Vertical fill lines", variable=self.fill_vertical_var,
            command=self._on_fill_option_change)
        self.chk_fill_vertical.grid(row=7, column=0, sticky="w", pady=(2, 0))
        self.zigzag_var = tk.BooleanVar(value=False)
        self.chk_zigzag = ttk.Checkbutton(
            self.frame_fill, text="Zigzag keep edge first", variable=self.zigzag_var,
            command=self._on_fill_option_change)
        self.chk_zigzag.grid(row=7, column=1, columnspan=2, sticky="w", pady=(2, 0))
        ToolTip(self.chk_zigzag,
                "Cuts a staircase hugging the shape you are keeping before the long fill "
                "lines run, so the material against it is already gone and the fill cannot "
                "throw debris onto it. Has no effect when line scans on the keep edge are "
                "switched on, since those passes follow that edge more closely anyway.")
        ToolTip(self.chk_fill_vertical,
                "Fill lines run side to side unless this is ticked, when they run up and "
                "down. Diagonal fill is not offered, because a diagonal fast move is not "
                "accurate.")
        self._add_entry(self.frame_fill, "safe_layers_outer", "Line scans on remove edge", 4,
                        "Line-scan passes just inside the edge of the area being removed, each "
                        "one line deeper than the last. 0 means the fast fill runs right up to "
                        "that edge. Negative puts them outside that edge instead, each one "
                        "further out. Only used for free shapes and rotated rectangles.")
        self._add_entry(self.frame_fill, "safe_layers_inner", "Line scans on keep edge", 5,
                        "Line-scan passes just outside the shape you are keeping, working "
                        "outwards from it. 0 means the fast fill runs right up to that shape. "
                        "Negative puts them inside the shape instead, each one deeper. Only "
                        "used for free shapes and rotated rectangles.")
        self._add_entry(self.frame_fill, "safe_edge_gap_um", "Extra gap from keep area (µm)", 6,
                        "Holds the fast fill this much further off the shape you are keeping, "
                        "without moving any line scan. Set 1 to leave a 1 µm ring that only "
                        "line scans touch, or a negative value to let the fill cut into that "
                        "shape.")
        self.isolate_var = tk.BooleanVar(value=False)
        self.chk_isolate = ttk.Checkbutton(
            self.frame_fill, text="Isolate keep area first", variable=self.isolate_var,
            command=self._on_isolate_toggle)
        self.chk_isolate.grid(row=8, column=0, columnspan=3, sticky="w", pady=(2, 0))
        ToolTip(self.chk_isolate,
                "Cuts a band of line scans around the shape you are keeping before anything "
                "else, so it is cut free from the surrounding flake first. Each scan runs past "
                "its corners by the drift allowance, and the fill overlaps the band by the same "
                "amount. Replaces line scans on the keep edge, the extra gap and the zigzag "
                "while ticked.")
        self.lbl_isolation_width, self.ent_isolation_width = self._add_entry(
            self.frame_fill, "isolation_width_um", "Isolation width (µm)", 9,
            "How wide the band of line scans around the keep area is. Rings are added, each "
            "overlapping the last, until the band is at least this wide.")
        self.lbl_drift_allowance, self.ent_drift_allowance = self._add_entry(
            self.frame_fill, "drift_allowance_um", "Drift allowance (µm)", 10,
            "How far each band scan runs past the corner it ends at, to cover the stage "
            "drifting at the start of a scan. The fill overlaps the band by the same amount.")
        # The settings the band replaces, so they can be greyed out while it is ticked.
        self._isolate_replaced = (self.entries["safe_layers_inner"],
                                  self.entries["safe_edge_gap_um"], self.chk_zigzag)
        self._sync_isolate_controls()

        self.frame_linescan = ttk.Frame(self.left)
        self.frame_linescan.grid(row=8, column=0, sticky="ew")
        self.frame_linescan.columnconfigure(1, weight=1)
        ttk.Label(self.frame_linescan, text="Line-scan timing", style="Section.TLabel").grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(4, 2))
        self._add_entry(self.frame_linescan, "linescan_points", "Points per line scan", 1)
        self._add_entry(self.frame_linescan, "linescan_integration_time", "Time per point (s)", 2)

        action_grid = ttk.Frame(self.left)
        action_grid.grid(row=9, column=0, sticky="ew", pady=(8, 2))
        self.run_btn = ttk.Button(action_grid, text="Run on hardware", command=self._on_run)
        self.stop_btn = ttk.Button(action_grid, text="Stop", command=self._on_stop, style="Danger.TButton", state="disabled")
        self.quit_btn = ttk.Button(action_grid, text="Quit", command=self.root.destroy)
        self.btn_extract_waypoints = ttk.Button(
            action_grid, text="Save waypoints", command=self._on_extract_waypoints, state="disabled")
        for i, btn in enumerate((self.run_btn, self.stop_btn, self.quit_btn, self.btn_extract_waypoints)):
            btn.grid(row=i // 2, column=i % 2, sticky="ew", padx=3, pady=2)
        action_grid.columnconfigure(0, weight=1)
        action_grid.columnconfigure(1, weight=1)

        save_row = ttk.Frame(self.left)
        save_row.grid(row=10, column=0, sticky="ew", pady=(2, 0))
        save_row.columnconfigure(1, weight=1)
        self.chk_save_run = ttk.Checkbutton(
            save_row, text="Save run data", variable=self.save_run_var,
            command=self._refresh_run_name_state)
        self.chk_save_run.grid(row=0, column=0, sticky="w")
        self.ent_run_name = ttk.Entry(save_row, textvariable=self.run_name_var)
        self.ent_run_name.grid(row=0, column=1, sticky="ew", padx=(8, 0))
        ToolTip(self.ent_run_name,
                "Name of the run log, saved in the \"run_data\" folder. Type over it to "
                "rename; it returns to a fresh timestamp after each cut.")
        self._refresh_run_name_state()

        self.progress = ttk.Progressbar(self.left, orient="horizontal", mode="determinate")
        self.progress.grid(row=11, column=0, sticky="ew", pady=(6, 2))
        self.progress.grid_remove()

        self.status_lbl = ttk.Label(self.left, textvariable=self.status_var, wraplength=396)
        self.status_lbl.grid(row=12, column=0, sticky="w", pady=(2, 0))
        self.left.columnconfigure(0, weight=1)

        self._refresh_mode_labels()
        self._refresh_workmode_ui()

    # ---------- run data ----------
    @staticmethod
    def _default_run_name() -> str:
        return datetime.datetime.now().strftime("%Y-%m-%d-%H%M%S") + "_run_data.txt"

    def _refresh_run_name_state(self):
        self.ent_run_name.configure(state="normal" if self.save_run_var.get() else "disabled")

    def _run_data_path(self) -> str:
        """Where this run's log goes. A blank or extension-less name still lands
        somewhere sensible rather than failing after the cut is already done."""
        name = self.run_name_var.get().strip() or self._default_run_name()
        if not os.path.splitext(name)[1]:
            name += ".txt"
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_data")
        os.makedirs(folder, exist_ok=True)
        return os.path.join(folder, os.path.basename(name))

    # ---------- status ----------
    def _set_status(self, message: str, warnings: Optional[List[str]] = None):
        if warnings:
            message = message + "  ⚠ " + "  ⚠ ".join(warnings)
        self.status_var.set(message)

    def _leftover_um2(self, p: Dict[str, float]) -> Optional[float]:
        """Material the plan does not ablate, in um^2. Costs ~70 ms, so it is only
        asked for before firing and for the run log -- never on a preview."""
        if self.plan is None or not self.plan.waypoints:
            return None
        safe, remove = self._plan_regions(p)
        try:
            return leftover_um2(self.plan.waypoints, safe, remove, p)
        except (ValueError, RuntimeError):
            return None

    def _plan_regions(self, p: Dict[str, float]) -> Tuple[List[Point], List[Point]]:
        """The (keep, remove) outlines the planner was handed, whichever mode
        drew them. In rectangle mode they come back rotated, as the planner saw
        them."""
        if self.work_mode == WorkMode.RECTANGLE:
            return rect_regions(p, self.current_mode)
        if self.work_mode in (WorkMode.IMPORTED, WorkMode.DEFINED):
            return [], []      # the path is all there is; no shape stands behind it
        return (self.safe_poly_pts if self._poly_closed["safe"] else [],
                self.remove_poly_pts)

    def _plan_summary(self, plan: PlanResult) -> str:
        """Geometry only. Run time is never estimated -- it is measured during the
        run and written to the run log."""
        scans = (f", {plan.safe_cut_um:.0f} µm in {plan.safe_segments} line scans"
                 if plan.safe_segments else "")
        return (f"{len(plan.waypoints)} waypoints, {plan.fast_cut_um:.0f} µm fast cut"
                f"{scans}, {plan.travel_um:.0f} µm travel")

    # ---------- timeline ----------
    def _timeline_total_steps(self) -> int:
        if self.plan is None or not self.plan.waypoints:
            return 0
        return max(0, len(self.plan.waypoints) - 1)

    def _timeline_update_label(self):
        total = self._timeline_total_steps()
        self.timeline_index = max(0, min(self.timeline_index, total))

        status_txt = f"Step: {self.timeline_index} / {total}"

        meta = self.plan.waypoint_meta if self.plan is not None else None
        if meta and 0 < self.timeline_index <= len(meta):
            pass_type = meta[self.timeline_index - 1]
            wp = self.plan.waypoints[self.timeline_index]
            kind = "line scan" if wp[3] == SAFE else ("fast cut" if wp[2] else "travel")
            status_txt += f"  |  {pass_type.value}, {kind}"

        self.timeline_label.configure(text=status_txt)

    def _timeline_prev(self):
        if self.timeline_index > 0:
            self.timeline_index -= 1
            self.update_preview(rebuild=False)

    def _timeline_next(self):
        if self.timeline_index < self._timeline_total_steps():
            self.timeline_index += 1
            self.update_preview(rebuild=False)

    def _timeline_reset(self):
        self.timeline_index = 0
        self.update_preview(rebuild=False)

    def _timeline_show_all(self):
        self.timeline_index = self._timeline_total_steps()
        self.update_preview(rebuild=False)

    def _on_fill_option_change(self):
        if self.work_mode == WorkMode.FREE_FEATURE:
            self._mark_free_dirty()
        self.update_preview()

    def _sync_isolate_controls(self, running: bool = False):
        """Grey out whichever settings the isolate-first option does not use: the
        band's two boxes when it is off, the settings it replaces when it is on."""
        isolate = bool(self.isolate_var.get())
        free = "disabled" if running else "normal"
        band = "normal" if isolate and not running else "disabled"
        replaced = "disabled" if isolate or running else "normal"
        self.chk_isolate.configure(state=free)
        for ent in (self.ent_isolation_width, self.ent_drift_allowance):
            ent.configure(state=band)
        for w in self._isolate_replaced:
            w.configure(state=replaced)

    def _on_isolate_toggle(self):
        self._sync_isolate_controls(self._is_running())
        self._on_fill_option_change()

    def _plan_warnings(self, plan: PlanResult) -> List[str]:
        """The planner's warnings, plus a note when the band would be cut last."""
        warnings = list(plan.warnings)
        has_band = self.work_mode == WorkMode.FREE_FEATURE or (
            self.work_mode == WorkMode.RECTANGLE and self.current_mode == Mode.CUTOUT
            and not is_axis_aligned(
                self.entries["rotation_deg"].get_value_or_default(float)))
        if self.isolate_var.get() and self.reverse_var.get() and has_band:
            warnings.append("Cut in reverse order is on, so the isolation band will be cut last.")
        return warnings

    def _design(self) -> Dict:
        """Everything needed to rebuild this cut, not just repeat it: the mode,
        every box, and the shape itself -- the drawn corners in free mode, the
        rectangle parameters in rectangle mode."""
        design = {
            "work_mode": self.work_mode.name,
            "cut_mode": self.current_mode.name,
            "fill_vertical": bool(self.fill_vertical_var.get()),
            "zigzag_safe_edge": bool(self.zigzag_var.get()),
            "isolate_first": bool(self.isolate_var.get()),
            "params": self._collect_params(),
        }
        if self.work_mode == WorkMode.FREE_FEATURE:
            design["remove_pts"] = list(self.remove_poly_pts)
            design["keep_pts"] = (list(self.safe_poly_pts)
                                  if self._poly_closed["safe"] else [])
        return design

    def _apply_design(self, design: Dict) -> Optional[WorkMode]:
        """Put a saved design back in the window, and say which mode it restored.
        None means the file carried no design and the path is all there is."""
        name = design.get("work_mode")
        if name not in WorkMode.__members__:
            return None
        mode = WorkMode[name]

        params = design.get("params", {})
        for key, entry in self.entries.items():
            if key in params:
                entry._hide_placeholder()
                entry.var.set(format_trimmed_number(params[key], 6))
        if design.get("cut_mode") in Mode.__members__:
            self.current_mode = Mode[design["cut_mode"]]
        self.fill_vertical_var.set(bool(design.get("fill_vertical", False)))
        self.zigzag_var.set(bool(design.get("zigzag_safe_edge", False)))
        self.isolate_var.set(bool(design.get("isolate_first", False)))
        self._sync_isolate_controls(self._is_running())

        if mode == WorkMode.FREE_FEATURE:
            self.remove_poly_pts[:] = design.get("remove_pts", [])
            self.safe_poly_pts[:] = design.get("keep_pts", [])
            self._poly_closed["remove"] = len(self.remove_poly_pts) >= 3
            self._poly_closed["safe"] = len(self.safe_poly_pts) >= 3
            self._drawing_target = None
            self._cursor_pt = None
            # The path in the file matches these shapes, so it is not stale.
            self._free_plan_dirty = False

        self.work_mode = mode
        return mode

    def _import_waypoints(self):
        """Take the path from a file instead of planning one. Anything with
        waypoints in it will do; parse_waypoints ignores the rest of the text."""
        path = filedialog.askopenfilename(
            title="Import waypoints",
            initialdir=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "run_data"),
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if not path:
            return

        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError as e:
            self._set_status(f"Could not read that file — {e}")
            return
        waypoints = parse_waypoints(text)

        if not waypoints:
            self._set_status(
                f"No waypoints in {os.path.basename(path)}. Each one needs an x, "
                f"a y, True or False, and fast or safe.")
            return
        try:
            plan = plan_from_waypoints(waypoints)
        except ValueError as e:
            self._set_status(f"Those waypoints cannot be cut — {e}")
            return

        # With the design the file becomes the drawing again, in whatever mode it
        # was made: the shapes are back, and so is every box behind them.
        restored = self._apply_design(read_design(text))
        if restored is None:
            self.work_mode = WorkMode.IMPORTED
        elif restored == WorkMode.DEFINED:
            self._set_point_rows(waypoints)
        self._imported_from = path
        self._set_plan(plan)
        # An imported path was not planned here, so there is nothing to watch
        # being built: show all of it at once.
        self.timeline_index = self._timeline_total_steps()
        self._refresh_mode_labels()
        self._refresh_workmode_ui()
        self._refresh_layer_list(select_key=self._selected_layer_key())
        self.update_preview(rebuild=False)

        if restored == WorkMode.FREE_FEATURE:
            came_with = (f"the free shape ({len(self.remove_poly_pts)} corners to "
                         f"remove, {len(self.safe_poly_pts)} to keep)")
        elif restored == WorkMode.RECTANGLE:
            came_with = "the rectangle and its settings"
        elif restored == WorkMode.DEFINED:
            came_with = "the table of typed points"
        else:
            came_with = "no shape, so the path is all there is"
        self._set_status(f"Imported {len(waypoints)} waypoints and {came_with} "
                         f"from {os.path.basename(path)}.")

    def _set_workmode(self, workmode: WorkMode):
        # A plan belongs to the mode that made it. Carried into another, the
        # preview and the run would show and cut a path that mode never drew.
        if workmode != self.work_mode:
            self.plan = None
        self.work_mode = workmode
        self._imported_from = None
        self.timeline_index = 0
        self._refresh_workmode_ui()
        self.update_preview()
        if workmode == WorkMode.DEFINED:
            self.point_table.focus()

    def _refresh_workmode_ui(self):
        rect = self.work_mode == WorkMode.RECTANGLE
        free = self.work_mode == WorkMode.FREE_FEATURE
        defined = self.work_mode == WorkMode.DEFINED
        self.btn_rect_mode.configure(text="✓ Rectangle" if rect else "Rectangle")
        self.btn_free_mode.configure(text="✓ Free shape" if free else "Free shape")
        self.btn_import_wp.configure(
            text="✓ Imported" if self.work_mode == WorkMode.IMPORTED
            else "Import waypoints")
        self.btn_define_wp.configure(text="✓ Define waypoints" if defined else "Define waypoints")

        # An imported or typed path has no shape behind it, so no shape panel
        # applies, and neither do the settings that only shape the plan.
        self.frame_rect_geom.grid() if rect else self.frame_rect_geom.grid_remove()
        self.frame_cut_strategy.grid() if rect else self.frame_cut_strategy.grid_remove()
        self.frame_free_controls.grid() if free else self.frame_free_controls.grid_remove()
        self.frame_defined.grid() if defined else self.frame_defined.grid_remove()
        for widget in (w for row in self._shape_rows for w in row):
            widget.grid() if rect or free else widget.grid_remove()

        if free:
            self._set_status(SHAPELY_MISSING if not SHAPELY_AVAILABLE
                             else "Draw the area to remove, then press Plan the cut.")

    def _set_cut_mode(self, mode: Mode):
        self.current_mode = mode
        self._refresh_mode_labels()
        if self.work_mode == WorkMode.FREE_FEATURE:
            self._mark_free_dirty()
        self.update_preview()

    def _refresh_mode_labels(self):
        """Button ticks, plus the kerf box -- only the outward spiral reads kerf,
        so in REMOVE mode it is hidden."""
        if self.current_mode == Mode.REMOVE:
            self.mode_remove_btn.configure(text="✓ Remove the shape")
            self.mode_cutout_btn.configure(text="Cut around the rectangle")
            self.lbl_kerf.grid_remove()
            self.ent_kerf.grid_remove()
        else:
            self.mode_remove_btn.configure(text="Remove the shape")
            self.mode_cutout_btn.configure(text="✓ Cut around the rectangle")
            self.lbl_kerf.grid()
            self.ent_kerf.grid()

    def _refresh_fill_options(self):
        """Show the fill and line-scan settings only where they reach the cut. An
        axis-aligned rectangle is a spiral of plain stage moves, which reads none
        of them. A typed or imported path has no fill to plan, but any line scans
        in it still need their timing."""
        if self.work_mode == WorkMode.DEFINED:
            fill = False
            scans = any(move == "slow" for n, _x, _y, move in self.point_table.rows() if n > 1)
        elif self.work_mode == WorkMode.IMPORTED:
            fill = False
            scans = self.plan is not None and self.plan.safe_segments > 0
        elif self.work_mode == WorkMode.FREE_FEATURE:
            fill = scans = True
        else:
            try:
                fill = scans = not is_axis_aligned(
                    self.entries["rotation_deg"].get_value_or_default(float))
            except ValueError:
                fill = scans = False
        self.frame_fill.grid() if fill else self.frame_fill.grid_remove()
        self.frame_linescan.grid() if scans else self.frame_linescan.grid_remove()

    # ---------- typed waypoints ----------
    def _set_point_rows(self, waypoints: List[Waypoint]):
        """Fill the table with these waypoints, each move read back from its laser
        state and cut type."""
        self.point_table.set_rows([
            (format_trimmed_number(x, 6), format_trimmed_number(y, 6),
             "slow" if cut_type == SAFE else "fast" if laser_on else "off")
            for x, y, laser_on, cut_type in waypoints])

    def _on_points_changed(self):
        if self.work_mode == WorkMode.DEFINED:
            self._when_idle("preview", self.update_preview)

    def _defined_plan(self) -> Optional[PlanResult]:
        """The table as a plan, or None until it holds two points. A row with
        only one coordinate is remembered in _defined_incomplete, so the cut
        cannot be fired with a point silently left out of it."""
        waypoints: List[Waypoint] = []
        used: List[int] = []
        self._defined_incomplete = []
        for n, xs, ys, move in self.point_table.rows():
            if not xs or not ys:
                self._defined_incomplete.append(n)
                continue
            try:
                x, y = float(xs), float(ys)
            except ValueError:
                raise ValueError(f"Point {n} needs a number in both X and Y.") from None
            laser_on, cut_type = POINT_MOVES[move] if waypoints else (False, FAST)
            waypoints.append((x, y, laser_on, cut_type))
            used.append(n)
        self._defined_points = [(n, wp[0], wp[1]) for n, wp in zip(used, waypoints)]
        if len(waypoints) < 2:
            return None
        try:
            return plan_from_waypoints(waypoints)
        except ValueError as e:
            # Name the point as the table numbers it, and the fix as the table
            # words it.
            msg = re.sub(r"Waypoint (\d+)", lambda m: f"Point {used[int(m.group(1))]}", str(e))
            raise ValueError(msg.replace("a diagonal cut has to use the line scan",
                                         "set it to slow to cut at an angle")) from None

    def _defined_status(self) -> str:
        if self.plan is None:
            text = "Type at least two points."
        else:
            text = f"{len(self._defined_points)} points. " + self._plan_summary(self.plan)
        if self._defined_incomplete:
            rows = ", ".join(map(str, self._defined_incomplete))
            which = (f"Point {rows} is" if len(self._defined_incomplete) == 1
                     else f"Points {rows} are")
            text += (f"  ⚠ {which} missing a coordinate and left out. The cut will not "
                     f"run until each is filled in or deleted.")
        return text

    # ---------- free draw ----------
    def _poly_pts(self, target: str) -> List[Point]:
        return self.safe_poly_pts if target == "safe" else self.remove_poly_pts

    @staticmethod
    def _poly_name(target: str) -> str:
        return "area to keep" if target == "safe" else "area to remove"

    def _start_draw(self, target: str):
        self._drawing_target = self._last_poly = target
        self._poly_closed[target] = False
        started = len(self._poly_pts(target))
        self._mark_free_dirty()
        self.update_preview()   # writes its own status, so say this afterwards
        name = self._poly_name(target)
        if started:
            self._set_status(f"Carrying on with the {name}, which already has {started} "
                             f"points. Click to add more, Enter to close, or Clear to "
                             f"start it again.")
        else:
            self._set_status(f"Drawing the {name}. Click points, then press Enter to close.")

    def _undo_poly_point(self):
        """Undo whether or not a shape is being drawn: the last point of whichever
        outline was touched last comes off, and a closed one stays closed as long
        as three points are left."""
        target = self._drawing_target or self._last_poly
        if target is None or not self._poly_pts(target):
            target = next((t for t in ("remove", "safe") if self._poly_pts(t)), None)
        if target is None:
            self._set_status("There is no point to undo.")
            return

        pts = self._poly_pts(target)
        pts.pop()
        if len(pts) < 3:
            self._poly_closed[target] = False
        self._mark_free_dirty()
        self.update_preview()
        self._set_status(f"Took the last point off the {self._poly_name(target)}; "
                         f"{len(pts)} left.")

    def _dialog_open(self) -> bool:
        """Whether the modal alignment window is up. The main window's bind_all
        keys (Enter, Ctrl+V) also fire for keys pressed in it, and must not act
        on the main window from there."""
        w = self._align_window
        return w is not None and bool(w.top.winfo_exists())

    def _on_enter_key(self, _event=None):
        """Enter closes whichever polygon is being drawn. A parameter entry's
        own Return binding returns "break", so typing in a box does not reach
        this."""
        if self._dialog_open():
            return None
        if self._drawing_target in ("safe", "remove") and not self._is_running():
            self._close_current_poly()
            return "break"
        return None

    def _close_current_poly(self):
        target = self._drawing_target
        if target not in ("safe", "remove"):
            return
        name = self._poly_name(target)
        if len(self._poly_pts(target)) < 3:
            self._set_status(f"The {name} needs at least 3 points.")
            return
        self._poly_closed[target] = True
        self._drawing_target = None
        self._cursor_pt = None
        self._mark_free_dirty()
        self.update_preview()
        self._set_status(f"Closed the {name}.")

    def _clear_poly(self, target: str):
        self._poly_pts(target).clear()
        self._poly_closed[target] = False
        if self._drawing_target == target:
            self._drawing_target = None
            self._cursor_pt = None
        if self._last_poly == target:
            self._last_poly = None
        self._mark_free_dirty()
        self.update_preview()

    def _plan_free_cut(self):
        if self.work_mode != WorkMode.FREE_FEATURE:
            self._set_status("Only free shapes need planning. A rectangle is planned as you type.")
            return
        if not SHAPELY_AVAILABLE:
            self._set_status(SHAPELY_MISSING)
            return

        if len(self.remove_poly_pts) < 3 or not self._poly_closed["remove"]:
            self._set_status("Draw the area to remove first, and close it.")
            return

        # An area to keep is optional, but one started and never closed is a
        # mistake rather than a deliberate omission.
        if self.safe_poly_pts and not self._poly_closed["safe"]:
            self._set_status("The area to keep is unfinished. Close it, or clear it to cut the whole shape.")
            return
        safe_pts = self.safe_poly_pts if self._poly_closed["safe"] else []

        try:
            p = self._collect_params()
            self._validate_common(p)
            plan = build_plan_free(p, safe_pts, self.remove_poly_pts,
                                   vertical_fill=bool(self.fill_vertical_var.get()),
                                   zigzag_safe_edge=bool(self.zigzag_var.get()),
                                   isolate_first=bool(self.isolate_var.get()))
            self._set_plan(plan)
            self._free_plan_dirty = False
            self.update_preview(rebuild=False)
            self._set_status("Planned. " + self._plan_summary(plan), self._plan_warnings(plan))
        except Exception as e:
            self.plan = None
            self.timeline_index = 0
            self._set_status(f"Could not plan this shape — {e}")
            self.update_preview(rebuild=False)

    def _oriented(self, plan: PlanResult) -> PlanResult:
        """A freshly planned path in the order it will be cut. `self.plan` is
        always already in that order, so everything downstream -- the preview,
        the step-through, the saved file, the run -- reads one list."""
        return reverse_plan(plan) if self.reverse_var.get() else plan

    def _move_path(self, dx: float, dy: float):
        """Drag the cut to a new place on the sample.

        A rectangle is defined by its centre parameters, and typed waypoints by
        their table, so those move and the preview re-plans from them. A free shape is defined by the points that
        were clicked and an imported path by its file, so the drawn corners and
        the waypoints are shifted together. A rigid shift keeps every segment the
        same length and still axis-aligned, so the plan stays the plan for the
        shape and does not need re-planning -- which also keeps a free-mode plan
        from being thrown away mid-drag.
        """
        if self.work_mode == WorkMode.RECTANGLE:
            for key, d in (("center_x", dx), ("center_y", dy)):
                ent = self.entries[key]
                moved = ent.get_value_or_default(float) + d
                ent._hide_placeholder()
                ent.var.set(f"{moved:.2f}")
            return
        if self.work_mode == WorkMode.DEFINED:
            # The table is the path, so the table moves and the plan follows it.
            self.point_table.shift(dx, dy)
            return

        for pts in (self.remove_poly_pts, self.safe_poly_pts):
            pts[:] = [(x + dx, y + dy) for x, y in pts]
        if self.plan is not None:
            self.plan = translate_plan(self.plan, dx, dy)

    def _on_reverse_toggle(self):
        """Reversing changes no geometry, so the plan on screen is flipped rather
        than re-planned: a free-shape plan is not thrown away, and the step count
        is the same either way, so the scrubber keeps its place."""
        if self.plan is not None:
            self.plan = reverse_plan(self.plan)
        self.update_preview(rebuild=False)

    def _set_plan(self, plan: Optional[PlanResult]):
        """Adopt a brand-new plan with the timeline rewound, so stepping starts
        at the first move. Show all jumps to the end."""
        self.plan = self._oriented(plan) if plan is not None else None
        self.timeline_index = 0

    def _replace_plan(self, plan: PlanResult):
        """Swap in a re-planned version of the shape already on screen, keeping the
        scrubber where it was -- rectangle mode re-plans on every keystroke, and
        rewinding would blank the path while you edit it. If the whole path was
        showing, the new one shows in full too."""
        showing_all = self.plan is not None and self.timeline_index >= self._timeline_total_steps()
        self.plan = self._oriented(plan)
        total = self._timeline_total_steps()
        self.timeline_index = total if showing_all else min(self.timeline_index, total)

    # ---------- preview ----------
    def _build_preview(self):
        ttk.Label(self.preview_frame, text="Visualisation", style="Header.TLabel").pack(anchor="w", pady=(0, 6))

        # Bottom up: the instructions, the view hints above them, then the plot
        # takes whatever is left -- so dragging the window bigger grows the plot.
        self.frame_instructions = ttk.Frame(self.preview_frame)
        self.frame_instructions.pack(fill="x", side="bottom", pady=(6, 0))
        for text, font in ((INSTRUCTIONS_STEPS, FONT_MAIN),
                           (INSTRUCTIONS_BOLD, FONT_SECTION),
                           (INSTRUCTIONS_TAIL, FONT_MAIN)):
            ttk.Label(self.frame_instructions, text=text, justify="left",
                      font=font, foreground="#404040").pack(anchor="w")

        footer = ttk.Frame(self.preview_frame)
        footer.pack(fill="x", side="bottom", pady=(4, 0))
        ttk.Label(footer, foreground="gray",
                  text="Zoom: Ctrl+scroll \nPan: Ctrl+drag or drag with a fixed layer \n"
                       "Move the cut: select \"Cut path\" and drag \n"
                       "Double-click resets").pack(side="left")
        self.offset_lbl = ttk.Label(footer, foreground="gray", anchor="e")
        self.offset_lbl.pack(side="right")
        self._refresh_offset_label()

        holder = ttk.Frame(self.preview_frame, relief="solid", borderwidth=1)
        holder.pack(fill="both", expand=True)
        self.fig = Figure(figsize=(9.2, 5.8), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.fig.subplots_adjust(**AXES_RECT)
        self.plot_canvas = FigureCanvasTkAgg(self.fig, master=holder)
        w = self.plot_canvas.get_tk_widget()
        w.configure(width=CANVAS_MIN_SIZE[0], height=CANVAS_MIN_SIZE[1])
        w.pack(fill="both", expand=True)

        self._dragging = False
        self._panning = False
        self._last_mouse = (0, 0)

        self.fig.canvas.mpl_connect("button_press_event", self._on_mouse_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.fig.canvas.mpl_connect("button_release_event", self._on_mouse_release)
        self.fig.canvas.mpl_connect("scroll_event", self._on_mouse_scroll)
        self.fig.canvas.mpl_connect("axes_leave_event", self._on_axes_leave)

    # ---------- coordinate offset and view ----------
    def _refresh_offset_label(self):
        ox, oy = self.stage_offset
        if abs(ox) < 1e-9 and abs(oy) < 1e-9:
            txt = "WITec offset: none"
        else:
            txt = f"WITec offset: X {ox:+.2f}µm, Y {oy:+.2f}µm"
        self.offset_lbl.configure(text=txt)

    def _to_stage(self, pt: Point) -> Point:
        """Displayed coordinates -> WITec stage coordinates."""
        return (pt[0] + self.stage_offset[0], pt[1] + self.stage_offset[1])

    def _to_display(self, stage_pt: Point) -> Point:
        return (stage_pt[0] - self.stage_offset[0], stage_pt[1] - self.stage_offset[1])

    def _set_view(self, xlim, ylim):
        """Both spans are scaled together everywhere, so the equal-aspect axes
        box never has to be resized inside the figure."""
        w, h = xlim[1] - xlim[0], ylim[1] - ylim[0]
        if min(w, h) >= VIEW_SPAN_LIMITS[0] and max(w, h) <= VIEW_SPAN_LIMITS[1]:
            # Everything on the plot is in data coordinates, so a pan or a zoom
            # only moves the limits; nothing has to be drawn again.
            self.view_xlim, self.view_ylim = tuple(xlim), tuple(ylim)
            self.ax.set_xlim(*self.view_xlim)
            self.ax.set_ylim(*self.view_ylim)
            self.plot_canvas.draw_idle()

    def _reset_view(self):
        self._set_view(self.AXIS_XLIM, self.AXIS_YLIM)

    def _centre_view_on(self, pt: Point):
        """Keep the current zoom, move the window onto `pt`. Used when a fetched
        image lands outside the visible window."""
        hw = (self.view_xlim[1] - self.view_xlim[0]) / 2.0
        hh = (self.view_ylim[1] - self.view_ylim[0]) / 2.0
        self.view_xlim = (pt[0] - hw, pt[0] + hw)
        self.view_ylim = (pt[1] - hh, pt[1] + hh)

    def _view_contains(self, pt: Point) -> bool:
        return (self.view_xlim[0] <= pt[0] <= self.view_xlim[1]
                and self.view_ylim[0] <= pt[1] <= self.view_ylim[1])

    def _on_axes_leave(self, _event):
        """Drop the rubber band when the pointer leaves the plot, so it does
        not hang from the last place the mouse happened to be."""
        if self._cursor_pt is not None:
            self._cursor_pt = None
            self._when_idle("redraw", self._redraw_only)

    def _when_idle(self, job: str, fn):
        """Run `fn` once Tk has worked through the events already queued, however
        often it is asked for before then. A drag or a slider sends dozens of
        events a second; this redraws once for all of them."""
        if job in self._idle_jobs:
            return
        self._idle_jobs.add(job)

        def run():
            self._idle_jobs.discard(job)
            fn()
        self.root.after_idle(run)

    def _redraw_only(self):
        """Redraw with the current plan, without re-planning or touching the
        status line -- for anything that changes only what is on screen."""
        try:
            self._draw_scene(self.plan, self._collect_params())
        except Exception:
            pass   # bad text in a parameter box; update_preview() reports it

    def _preview_to_data_point(self, event) -> Optional[Point]:
        if event.xdata is None or event.ydata is None:
            return None
        return (float(event.xdata), float(event.ydata))

    @staticmethod
    def _constrain_to_axis(prev: Point, pt: Point) -> Point:
        """Lock whichever axis moved less, so the edge comes out exactly
        horizontal or exactly vertical."""
        if abs(pt[0] - prev[0]) >= abs(pt[1] - prev[1]):
            return (pt[0], prev[1])
        return (prev[0], pt[1])

    def _drawing_points(self) -> Optional[List[Point]]:
        if self.work_mode != WorkMode.FREE_FEATURE or self._drawing_target not in ("safe", "remove"):
            return None
        return self.safe_poly_pts if self._drawing_target == "safe" else self.remove_poly_pts

    def _pending_point(self, event) -> Optional[Point]:
        """Where a click would land, Shift applied. matplotlib reports held
        modifiers on the mouse event itself."""
        pt = self._preview_to_data_point(event)
        if pt is None:
            return None
        pts = self._drawing_points()
        if pts and event.key is not None and "shift" in str(event.key):
            pt = self._constrain_to_axis(pts[-1], pt)
        return pt

    @staticmethod
    def _ctrl_held(event) -> bool:
        return event.key is not None and "control" in str(event.key)

    def _on_mouse_press(self, event):
        if self._preview_to_data_point(event) is None:
            return

        # While a run is going, the plot pans and nothing else: dragging the path
        # or placing a point would re-plan underneath the cut, leaving the preview
        # and the run log describing a path that was never cut.
        if self._ctrl_held(event) or self._is_running():
            self._panning = True
            self._last_mouse = (event.xdata, event.ydata)
            return

        pts = self._drawing_points()
        if pts is not None:
            pt = self._pending_point(event)
            if pt is None:
                return
            pts.append(pt)
            self._cursor_pt = pt
            self._poly_closed[self._drawing_target] = False
            self._mark_free_dirty()
            self.update_preview()
            return

        # Double-click resets the view. Guarded on not drawing, or it would drop
        # two polygon points and reset at the same time.
        if event.dblclick:
            self._reset_view()
            return

        layer = self._get_active_layer()
        self._last_mouse = (event.xdata, event.ydata)
        if layer is None or self._layer_fixed(layer) or self._nothing_to_drag(layer):
            self._panning = True
        else:
            self._dragging = True

    def _get_active_layer(self):
        key = self._selected_layer_key()
        return self.layers[key] if key else None

    def _layer_fixed(self, layer: LayerState) -> bool:
        """Whether the layer is pinned to the sample, in which case dragging and
        scrolling move the view instead of it.

        Fixed: the field-of-view outline, and a microscope image, whose position
        and um/px scale are both measured -- moving either would be a lie. Free: a
        pasted or uploaded image, which has no true position, and the cut path,
        because moving that moves the cut. An image aligned by landmarks is
        fixed too: it is placed by the alignment, not by hand."""
        return (layer.key == "stage" or layer.key.startswith("microscope_")
                or layer.align is not None)

    def _nothing_to_drag(self, layer: LayerState) -> bool:
        """An empty cut path. Dragging pans the view instead, rather than looking
        broken. A rectangle is always there, so it is never empty."""
        return (layer.key == "path" and self.work_mode != WorkMode.RECTANGLE
                and not (self.remove_poly_pts or self.safe_poly_pts or self.plan))

    def _on_mouse_move(self, event):
        if self._panning:
            if event.xdata is None:
                return
            # The grab point must stay under the cursor, so shift by how far the
            # pointer has moved in data coordinates since the last event.
            dx = self._last_mouse[0] - event.xdata
            dy = self._last_mouse[1] - event.ydata
            self._set_view((self.view_xlim[0] + dx, self.view_xlim[1] + dx),
                           (self.view_ylim[0] + dy, self.view_ylim[1] + dy))
            return

        # While drawing, track the cursor so the rubber band follows it. This
        # is also what makes the Shift constraint visible before committing.
        if self._drawing_points() is not None:
            pt = self._pending_point(event)
            if pt != self._cursor_pt:
                self._cursor_pt = pt
                self._when_idle("redraw", self._redraw_only)
            return

        if not self._dragging or event.xdata is None:
            return
        layer = self._get_active_layer()
        if not layer:
            return

        dx = event.xdata - self._last_mouse[0]
        dy = event.ydata - self._last_mouse[1]

        if layer.key == "path":
            self._move_path(dx, dy)
            self._when_idle("preview", self.update_preview)
        else:
            layer.x_offset += dx
            layer.y_offset += dy
            self._when_idle("redraw", self._redraw_only)
            self._when_idle("layer_controls", self._load_selected_layer_controls)
        self._last_mouse = (event.xdata, event.ydata)

    def _on_mouse_release(self, _event):
        self._dragging = False
        self._panning = False

    def _on_mouse_scroll(self, event):
        if self._ctrl_held(event) and event.xdata is not None:
            # Zoom about the cursor: the same factor on both axes keeps the
            # aspect ratio, and anchoring on the cursor keeps the point under it.
            f = 1.0 / ZOOM_STEP if event.step > 0 else ZOOM_STEP
            self._set_view(
                tuple(event.xdata + (v - event.xdata) * f for v in self.view_xlim),
                tuple(event.ydata + (v - event.ydata) * f for v in self.view_ylim))
            return

        layer = self._get_active_layer()
        if not layer or self._layer_fixed(layer) or self._is_running():
            return
        scale_factor = 1.01 if event.step > 0 else 0.99

        if layer.key == "path":
            if self.work_mode != WorkMode.RECTANGLE:
                return   # a drawn or imported path has no size to scale
            # Same as dragging: scrolling resizes the rectangle itself.
            ent_w = self.entries["rect_w"]
            ent_h = self.entries["rect_h"]
            cur_w = ent_w.get_value_or_default(float)
            cur_h = ent_h.get_value_or_default(float)
            ent_w._hide_placeholder()
            ent_h._hide_placeholder()
            ent_w.var.set(f"{cur_w * scale_factor:.2f}")
            ent_h.var.set(f"{cur_h * scale_factor:.2f}")
            self._when_idle("preview", self.update_preview)
        else:
            layer.scale *= scale_factor
            self._when_idle("redraw", self._redraw_only)
            self._when_idle("layer_controls", self._load_selected_layer_controls)

    # ---------- validation/planning ----------
    def _collect_params(self) -> Dict[str, float]:
        return {k: self.entries[k].get_value_or_default(float) for k in self.entries.keys()}

    def _validate_common(self, p: Dict[str, float]):
        # "nan" and "inf" parse as numbers and slip past every comparison below.
        for key, value in p.items():
            if not math.isfinite(value):
                raise ValueError(f"{key.replace('_', ' ')} has to be a finite number.")
        if p["beam_size"] <= 0:
            raise ValueError("Spot size must be greater than 0.")
        # Past 90% the lines get so close that the plan runs to tens of thousands
        # of waypoints for no more coverage. Below 0 the spacing would exceed the
        # spot size and leave uncut strips between the fill lines.
        if p["overlap"] < 0:
            raise ValueError("Overlap cannot be negative.")
        if p["overlap"] > 0.9 * p["beam_size"]:
            raise ValueError(
                f"Overlap cannot exceed 90% of the spot size, so at most "
                f"{0.9 * p['beam_size']:.3g} µm for a {p['beam_size']:.3g} µm spot."
            )
        if p["cut_speed"] <= 0 or p["travel_speed"] <= 0:
            raise ValueError("Cut speed and travel speed must be greater than 0.")
        if p["linescan_points"] < 2:
            raise ValueError("A line scan needs at least 2 points.")
        if abs(p["linescan_points"] - round(p["linescan_points"])) > 1e-9:
            raise ValueError("Points per line scan must be a whole number.")
        if p["linescan_integration_time"] <= 0:
            raise ValueError("Time per point must be greater than 0.")
        for key in ("safe_layers_outer", "safe_layers_inner"):
            if abs(p[key] - round(p[key])) > 1e-9:
                raise ValueError("Line scan passes must be a whole number.")
        # Extra clearance and extra offset are deliberately unbounded below:
        # negative means cut into the shape being kept, by as much as is asked.

    def _validate_rect(self, p: Dict[str, float]):
        if p["rect_w"] <= 0 or p["rect_h"] <= 0:
            raise ValueError("Width and height must be greater than 0.")
        if self.current_mode == Mode.CUTOUT and p["kerf_width"] <= 0:
            raise ValueError("Kerf width must be greater than 0.")

    def update_preview(self, rebuild: bool = True):
        """`rebuild=False` redraws from the existing plan without re-planning,
        which is what lets the timeline scrubber step without resetting."""
        try:
            p = self._collect_params()
            self._validate_common(p)

            if self.work_mode == WorkMode.IMPORTED:
                self._draw_scene(self.plan, p)
                self._set_status("Imported path. " + self._plan_summary(self.plan)
                                 if self.plan else "Nothing imported.")
            elif self.work_mode == WorkMode.DEFINED:
                if rebuild or self.plan is None:
                    plan = self._defined_plan()
                    if plan is None:
                        self.plan = None
                        self.timeline_index = 0
                    else:
                        self._replace_plan(plan)
                        # Drawn whole while it is typed; the scrubber still
                        # steps through it afterwards.
                        self.timeline_index = self._timeline_total_steps()
                self._draw_scene(self.plan, p)
                self._set_status(self._defined_status())
            elif self.work_mode == WorkMode.RECTANGLE:
                self._validate_rect(p)
                if rebuild or self.plan is None:
                    self._replace_plan(build_plan_rectangle(
                        p, self.current_mode,
                        vertical_fill=bool(self.fill_vertical_var.get()),
                        zigzag_safe_edge=bool(self.zigzag_var.get()),
                        isolate_first=bool(self.isolate_var.get())))
                self._draw_scene(self.plan, p)
                self._set_status(self._plan_summary(self.plan), self._plan_warnings(self.plan))
            else:
                if not SHAPELY_AVAILABLE:
                    raise RuntimeError(SHAPELY_MISSING)
                if self.plan is not None and (not self._free_plan_dirty):
                    self._draw_scene(self.plan, p)
                    self._set_status("Planned. " + self._plan_summary(self.plan),
                                     self._plan_warnings(self.plan))
                else:
                    self.plan = None
                    self.timeline_index = 0
                    self._draw_scene(None, p)
                    self._set_status("Draw the area to remove, then press Plan the cut.")

        except Exception as e:
            # An imported path is not derived from these boxes, so a typo in one
            # must not throw it away -- it comes back as soon as the box parses.
            if self.work_mode != WorkMode.IMPORTED:
                self.plan = None
                self.timeline_index = 0
            self._draw_error(str(e))
            self._set_status(f"Check the settings — {e}")

        self._refresh_fill_options()
        self._timeline_update_label()
        self._refresh_extract_button_state()
        # The status line and the mode both change how tall the panels are, and a
        # Configure event does not always follow, so ask them to look again.
        for panel in self._panels:
            panel.refresh()

    # ---------- draw helpers ----------
    def _layer_z(self, key: str) -> int:
        try:
            return 1000 - 20 * self.layer_order.index(key)
        except ValueError:
            return 0

    def _image_affine(self, layer: LayerState) -> "mtransforms.Affine2D":
        """Flip and scale, rotate, then translate an image layer. The flip and the
        rotation land while the image is still centred on the origin, so it
        mirrors and turns about its own middle, and the rotation keeps its
        meaning on a flipped image; the translate then puts it where it belongs.
        Only images have a transform, nothing else on the plot is moved.

        An aligned image ignores all that: it is drawn through its alignment,
        following its reference's current transform if it still has one."""
        a = layer.align
        if a is not None:
            if a.reference_key is not None:
                R = self._image_affine(self.layers[a.reference_key]).get_matrix()
                return mtransforms.Affine2D(overlay_display_matrix(R, a.matrix))
            return mtransforms.Affine2D(a.matrix)
        return (mtransforms.Affine2D()
                .scale(layer.scale * (-1.0 if layer.flip_x else 1.0),
                       layer.scale * (-1.0 if layer.flip_y else 1.0))
                .rotate_deg(layer.base_rotation + layer.rotation)
                .translate(layer.x_offset, layer.y_offset))

    def _draw_poly_preview(self, pts: List[Point], edge_colour: str, fill_colour: str, z: int, closed: bool):
        if not pts:
            return
        self.ax.plot([a[0] for a in pts], [a[1] for a in pts], color=edge_colour, linewidth=1.7, zorder=z)
        self.ax.scatter([a[0] for a in pts], [a[1] for a in pts], color=edge_colour, s=22, zorder=z + 1)
        if closed and len(pts) >= 3:
            poly = mpatches.Polygon(pts, closed=True, facecolor=fill_colour, edgecolor=edge_colour,
                                    linewidth=2.0, alpha=0.30, zorder=z - 1)
            self.ax.add_patch(poly)
            self.ax.plot([pts[-1][0], pts[0][0]], [pts[-1][1], pts[0][1]], color=edge_colour, linewidth=1.7, zorder=z)

    def _draw_scene(self, plan: Optional[PlanResult], p: Dict[str, float]):
        self.ax.clear()
        # ax.clear() leaves the frame off if the previous draw was _draw_error().
        self.ax.set_frame_on(True)
        self.ax.set_xlim(*self.view_xlim)
        self.ax.set_ylim(*self.view_ylim)
        self.ax.set_aspect("equal", adjustable="box")
        self._draw_axes()

        for key in reversed(self.layer_order):
            layer = self.layers[key]
            if not layer.visible:
                continue
            if layer.is_image and layer.img_data is not None:
                self._draw_image_layer(layer)
            elif key == "stage":
                self._draw_stage_layer(layer)
            elif key == "path":
                self._draw_path_layer(plan, p)

        self.plot_canvas.draw_idle()

    def _rect_outline_corners(self, p: Dict[str, float]):
        """(kerf boundary, inner rectangle), both rotated about the rectangle's
        own centre exactly like the planner rotates the path."""
        cx, cy = p["center_x"], p["center_y"]
        rw, rh = p["rect_w"], p["rect_h"]
        ew = rw if self.current_mode == Mode.REMOVE else rw + 2 * p["kerf_width"]
        eh = rh if self.current_mode == Mode.REMOVE else rh + 2 * p["kerf_width"]
        rot = p["rotation_deg"]

        def corners(w, h):
            x0, x1, y0, y1 = _rect_from_centre(cx, cy, w, h)
            return _rotate_points([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], cx, cy, rot)

        return corners(ew, eh), corners(rw, rh)

    def _draw_path_layer(self, plan: Optional[PlanResult], p: Dict[str, float]):
        """Region outlines, the waypoint path on top, then anything protected
        on top of that. The rectangle in REMOVE mode is being cleared, so it is
        drawn in the remove colours -- not as a protected region."""
        z = self._layer_z("path")
        rect = self.work_mode == WorkMode.RECTANGLE
        free = self.work_mode == WorkMode.FREE_FEATURE

        if rect:
            outer_pts, inner_pts = self._rect_outline_corners(p)
            if self.current_mode == Mode.CUTOUT:
                self.ax.add_patch(mpatches.Polygon(outer_pts, closed=True, fill=False, edgecolor="#707070",
                                                   linewidth=2.0, zorder=z + 1))
            else:
                self.ax.add_patch(mpatches.Polygon(inner_pts, closed=True, facecolor=REMOVE_FILL,
                                                   edgecolor=REMOVE_EDGE, linewidth=2.2,
                                                   alpha=0.35, zorder=z + 2))
        elif free:
            self._draw_poly_preview(self.remove_poly_pts, REMOVE_EDGE, REMOVE_FILL,
                                    z + 2, self._poly_closed["remove"])

        if plan is not None:
            self._draw_waypoint_timeline(plan, z + 3)
        if self.work_mode == WorkMode.DEFINED:
            self._draw_point_numbers(z + 8)

        if rect:
            if self.current_mode == Mode.CUTOUT:
                self.ax.add_patch(mpatches.Polygon(inner_pts, closed=True, facecolor=SAFE_FILL,
                                                   edgecolor=SAFE_EDGE, linewidth=2.2,
                                                   alpha=0.45, zorder=z + 7))
        elif free:
            self._draw_poly_preview(self.safe_poly_pts, SAFE_EDGE, SAFE_FILL,
                                    z + 7, self._poly_closed["safe"])
            self._draw_rubber_band(z + 9)

    def _draw_point_numbers(self, z: int):
        """The typed points, numbered as in the table, so a row can be found on
        the plot. Past 60 points the numbers would only be clutter."""
        pts = self._defined_points
        if not pts:
            return
        self.ax.scatter([p[1] for p in pts], [p[2] for p in pts], s=14,
                        color=START_COLOUR, zorder=z)
        if len(pts) <= 60:
            for n, x, y in pts:
                self.ax.annotate(str(n), (x, y), xytext=(4, 4), textcoords="offset points",
                                 fontsize=8, color="#404040", zorder=z + 1)

    def _draw_rubber_band(self, z: int):
        """Cursor to last placed point, so the next edge is visible before it
        is committed."""
        pts = self._drawing_points()
        if not pts or self._cursor_pt is None:
            return
        colour = RUBBER_SAFE_COLOUR if self._drawing_target == "safe" else RUBBER_REMOVE_COLOUR
        a, b = pts[-1], self._cursor_pt
        self.ax.plot([a[0], b[0]], [a[1], b[1]], color=colour,
                     linewidth=1.5, linestyle="-", zorder=z, alpha=0.9)
        self.ax.scatter([b[0]], [b[1]], s=28, color=colour, zorder=z + 1)

    def _draw_waypoint_timeline(self, plan: PlanResult, z: int):
        """Draw the first `timeline_index` segments straight from the waypoints,
        coloured by each one's own laser flag and cut type -- the same numbers
        sent to the hardware, with nothing applied on the way to the screen."""
        waypoints = plan.waypoints or []
        if not waypoints:
            return

        n = min(self.timeline_index, len(waypoints) - 1)

        fast_x, fast_y, safe_x, safe_y, trav_x, trav_y = [], [], [], [], [], []
        for i in range(1, n + 1):
            x0, y0 = waypoints[i - 1][0], waypoints[i - 1][1]
            x1, y1, laser_on, cut_type = waypoints[i]
            if cut_type == SAFE:
                safe_x.extend([x0, x1, np.nan])
                safe_y.extend([y0, y1, np.nan])
            elif laser_on:
                fast_x.extend([x0, x1, np.nan])
                fast_y.extend([y0, y1, np.nan])
            else:
                trav_x.extend([x0, x1, np.nan])
                trav_y.extend([y0, y1, np.nan])

        if trav_x:
            self.ax.plot(trav_x, trav_y, linestyle="--", linewidth=1.0, color=TRAVEL_COLOUR,
                         alpha=0.75, zorder=z + 1)
        if fast_x:
            self.ax.plot(fast_x, fast_y, linestyle="-", linewidth=1.7, color=CUT_COLOUR,
                         alpha=0.95, zorder=z + 2)
        if safe_x:
            self.ax.plot(safe_x, safe_y, linestyle="-", linewidth=2.2, color=SAFE_CUT_COLOUR,
                         alpha=0.95, zorder=z + 3)

        self.ax.scatter([waypoints[0][0]], [waypoints[0][1]], s=100, c=START_COLOUR,
                        edgecolors="white", linewidths=1.2, zorder=z + 4)
        if n > 0:
            self.ax.scatter([waypoints[n][0]], [waypoints[n][1]], s=100, c=END_COLOUR,
                            edgecolors="black", linewidths=1.0, zorder=z + 5)

    def _draw_image_layer(self, layer: LayerState):
        trans = self._image_affine(layer) + self.ax.transData
        self.ax.imshow(layer.img_data,
                       extent=(-layer.img_w / 2, layer.img_w / 2, -layer.img_h / 2, layer.img_h / 2),
                       origin="upper", alpha=layer.opacity, zorder=self._layer_z(layer.key),
                       transform=trans, interpolation="nearest")

    def _draw_stage_layer(self, layer: LayerState):
        """The field-of-view outline, offset onto wherever the last microscope image
        was taken."""
        w, h = self.STAGE_W / 2, self.STAGE_H / 2
        dx, dy = layer.x_offset, layer.y_offset
        pts = [(dx - w, dy - h), (dx + w, dy - h), (dx + w, dy + h), (dx - w, dy + h)]
        self.ax.add_patch(mpatches.Polygon(
            pts, closed=True, fill=False, edgecolor=STAGE_COLOUR, linewidth=1.8,
            zorder=self._layer_z("stage")
        ))

    def _draw_axes(self):
        z = 0  # locked to the bottom
        self.ax.grid(True, alpha=GRID_ALPHA, zorder=z)
        self.ax.axvline(0, color="black", linewidth=0.9, alpha=0.55, zorder=z + 1)
        self.ax.axhline(0, color="black", linewidth=0.9, alpha=0.55, zorder=z + 1)
        # Ticks follow the zoom instead of being pinned to the default window.
        self.ax.xaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]))
        self.ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))

    def _draw_error(self, msg: str):
        self.ax.clear()
        self.ax.text(0.5, 0.56, "Preview unavailable", ha="center", va="center", transform=self.ax.transAxes, fontsize=12)
        self.ax.text(0.5, 0.46, msg, ha="center", va="center", transform=self.ax.transAxes, fontsize=9, color="gray")
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.set_frame_on(False)
        self.plot_canvas.draw_idle()

    # ---------- layer panel ----------
    def _build_layer_panel(self):
        ttk.Label(self.layer_panel, text="Layers", style="Header.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        self.btn_project = ttk.Button(self.layer_panel, text="GitHub",
                                      command=self._open_project_page, width=8)
        self.btn_project.grid(row=0, column=2, sticky="e", pady=(0, 6))
        ToolTip(self.btn_project, f"Open the project page in your browser:\n{PROJECT_URL}")
        ttk.Label(self.layer_panel, text="The top of this list is drawn on top.", foreground="gray").grid(row=1, column=0, columnspan=3, sticky="w")

        # Scrollable, because every imported image adds a layer.
        list_holder = ttk.Frame(self.layer_panel)
        list_holder.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(4, 6))
        self.layer_list = tk.Listbox(list_holder, height=7, exportselection=False)
        list_scroll = ttk.Scrollbar(list_holder, orient="vertical", command=self.layer_list.yview)
        self.layer_list.configure(yscrollcommand=list_scroll.set)
        list_scroll.pack(side="right", fill="y")
        self.layer_list.pack(side="left", fill="both", expand=True)
        self.layer_list.bind("<<ListboxSelect>>", self._on_layer_select)

        btn_row = ttk.Frame(self.layer_panel)
        btn_row.grid(row=3, column=0, columnspan=3, sticky="ew")
        for i, (label, cmd) in enumerate((("Up", lambda: self._move_selected_layer(-1)),
                                          ("Down", lambda: self._move_selected_layer(1)),
                                          ("Reset", self._reset_selected_layer),
                                          ("Delete", self._delete_selected_layer))):
            ttk.Button(btn_row, text=label, command=cmd).grid(row=0, column=i, sticky="ew", padx=2)
            btn_row.columnconfigure(i, weight=1)

        ttk.Separator(self.layer_panel).grid(row=4, column=0, columnspan=3, sticky="ew", pady=10)

        self.layer_visible_var = tk.BooleanVar(value=True)
        self.layer_visible_chk = ttk.Checkbutton(self.layer_panel, text="Visible", variable=self.layer_visible_var, command=self._apply_layer_controls)
        self.layer_visible_chk.grid(row=5, column=0, columnspan=3, sticky="w")

        self.opacity_var = tk.DoubleVar(value=1.0)
        self.scale_var = tk.DoubleVar(value=1.0)
        self.rotation_var = tk.DoubleVar(value=0.0)
        self.xoffset_var = tk.DoubleVar(value=0.0)
        self.yoffset_var = tk.DoubleVar(value=0.0)
        self.flip_x_var = tk.BooleanVar(value=False)
        self.flip_y_var = tk.BooleanVar(value=False)

        # Only an image has a transform, so these controls stay hidden for
        # anything else -- see _apply_layer_controls.
        self.frame_transform = ttk.Frame(self.layer_panel)
        self.frame_transform.grid(row=6, column=0, columnspan=3, sticky="ew")
        for col in range(3):
            self.frame_transform.columnconfigure(col, weight=1)

        _, self.opacity_entry = self._add_layer_slider(
            self.frame_transform, "Opacity", self.opacity_var, 0.0, 1.0, 0, "1.0")
        # Rotation and flips are hidden for an aligned image, which the
        # alignment places; opacity stays, to check the alignment by eye.
        self.frame_rotation = ttk.Frame(self.frame_transform)
        self.frame_rotation.grid(row=2, column=0, columnspan=3, sticky="ew")
        for col in range(3):
            self.frame_rotation.columnconfigure(col, weight=1)
        _, self.rotation_entry = self._add_layer_slider(
            self.frame_rotation, "Rotation (°)", self.rotation_var, -180.0, 180.0, 0, "0.0")
        self.frame_flips = flips = ttk.Frame(self.frame_transform)
        flips.grid(row=4, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Checkbutton(flips, text="Flip horizontally", variable=self.flip_x_var,
                        command=self._apply_layer_controls).pack(side="left")
        ttk.Checkbutton(flips, text="Flip vertically", variable=self.flip_y_var,
                        command=self._apply_layer_controls).pack(side="left", padx=(12, 0))

        # Scale and position, hidden for a fixed layer: a microscope image's are
        # measured, and moving either would be a lie.
        self.frame_placement = ttk.Frame(self.frame_transform)
        self.frame_placement.grid(row=5, column=0, columnspan=3, sticky="ew")
        for col in range(3):
            self.frame_placement.columnconfigure(col, weight=1)
        _, self.scale_entry = self._add_layer_slider(
            self.frame_placement, "Scale", self.scale_var, LAYER_SCALE_RANGE[0], LAYER_SCALE_RANGE[1], 0, "1.0")
        _, self.xoffset_entry = self._add_layer_slider(
            self.frame_placement, "X offset (µm)", self.xoffset_var, -100.0, 100.0, 2, "0.0")
        _, self.yoffset_entry = self._add_layer_slider(
            self.frame_placement, "Y offset (µm)", self.yoffset_var, -100.0, 100.0, 4, "0.0")
        # Inside the transform frame, so it only shows for a layer that has boxes
        # to type in.
        ttk.Label(self.frame_transform, text="Type in a box and press Enter to apply it.",
                  wraplength=290, foreground="gray"
                  ).grid(row=6, column=0, columnspan=3, sticky="w", pady=(8, 0))

        ttk.Separator(self.layer_panel).grid(row=7, column=0, columnspan=3, sticky="ew", pady=10)
        self.btn_add_image = ttk.Button(self.layer_panel, text="Add an image…", command=self._upload_image)
        self.btn_align = ttk.Button(self.layer_panel, text="Align to microscope image…",
                                    command=self._open_align_window, state="disabled")
        self._align_tip = ToolTip(self.btn_align, ALIGN_TIP)
        self.btn_get_image = ttk.Button(self.layer_panel, text="Get microscope image", command=self._fetch_software_image)
        self.btn_save_view = ttk.Button(self.layer_panel, text="Save this view…", command=self._on_save_view)
        self.btn_add_image.grid(row=8, column=0, columnspan=3, sticky="ew")
        self.btn_align.grid(row=9, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        self.btn_get_image.grid(row=10, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        self.btn_save_view.grid(row=11, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        ttk.Label(
            self.layer_panel,
            text="Ctrl+V pastes a screenshot.\nTurn COM Automation on in WITec before getting "
                 "an image.",
            wraplength=290, foreground="gray"
        ).grid(row=12, column=0, columnspan=3, sticky="w", pady=(6, 0))

        ttk.Label(self.layer_panel, text="Physical setup:", style="Section.TLabel"
                  ).grid(row=13, column=0, columnspan=3, sticky="w", pady=(30, 0))
        ttk.Label(
            self.layer_panel, justify="left",
            text="Set the notch filter turret to 1064.\n"
                 "Move the OD1 filter outwards by 2 clicks.\n"
                 "Take the linearly polarised filter out.\n"
                 "Use the 100x objective.\n"
                 "Focus on the sample optically; the laser does not need focusing.\n"
                 "RECOMMENDED: mount the sample with clips. They reduce drift noticeably.",
            wraplength=290
        ).grid(row=14, column=0, columnspan=3, sticky="w")

        for col in range(3):
            self.layer_panel.columnconfigure(col, weight=1)
        # The field of view is the layer to have selected by default: dragging
        # then pans instead of moving the cut. Nothing steals it afterwards.
        self._refresh_layer_list(select_key="stage")

    def _add_layer_slider(self, parent, label: str, var: tk.DoubleVar, frm: float, to: float, row: int, default_val: str):
        """A labelled slider plus a number box. The box commits on Enter or
        focus-out, never on a keystroke -- applying per keystroke rewrites the
        box underneath whatever is being typed."""
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=(7, 0))

        lo, hi = min(frm, to), max(frm, to)

        def commit(_event=None):
            if self._updating_layer_controls:
                return
            try:
                typed = float(entry.get_value_or_default(float))
            except ValueError:
                self._load_selected_layer_controls()
                return

            clamped = min(max(typed, lo), hi)
            if abs(clamped - typed) > 1e-12:
                self._set_status(f"{label} has to be between {lo:g} and {hi:g}. Using {clamped:g}.")
            var.set(clamped)
            self._apply_layer_controls()

        entry = PlaceholderEntry(parent, default_val, on_change=lambda: None, width=8)
        entry.grid(row=row, column=2, sticky="e", pady=(7, 0))
        # add="+" so PlaceholderEntry's own FocusOut handler still runs.
        entry.bind("<Return>", commit, add="+")
        entry.bind("<KP_Enter>", commit, add="+")
        entry.bind("<FocusOut>", commit, add="+")

        def on_slider_change(_v):
            if self._updating_layer_controls:
                return
            # 3 decimals: a scale of 0.01 has to survive the round trip.
            val_str = format_trimmed_number(var.get(), 3)
            self._updating_layer_controls = True
            entry._hide_placeholder()
            entry.var.set(val_str)
            self._updating_layer_controls = False
            self._apply_layer_controls()

        scale = ttk.Scale(parent, from_=frm, to=to, variable=var, command=on_slider_change)
        scale.grid(row=row + 1, column=0, columnspan=3, sticky="ew")

        return scale, entry

    def _layer_label(self, layer: LayerState) -> str:
        suffix = (" (aligned)" if layer.align is not None
                  else " (fixed)" if self._layer_fixed(layer) else "")
        return ("☑ " if layer.visible else "☐ ") + layer.name + suffix

    def _relabel_layer(self, key: str):
        """Rewrite one row of the list in place, keeping it selected."""
        idx = self.layer_order.index(key)
        self.layer_list.delete(idx)
        self.layer_list.insert(idx, self._layer_label(self.layers[key]))
        self.layer_list.selection_set(idx)
        self.layer_list.activate(idx)

    def _refresh_layer_list(self, select_key: Optional[str] = None):
        self.layer_list.delete(0, tk.END)
        for key in self.layer_order:
            self.layer_list.insert(tk.END, self._layer_label(self.layers[key]))

        idx = self.layer_order.index(select_key) if (select_key in self.layer_order) else 0
        self.layer_list.selection_clear(0, tk.END)
        self.layer_list.selection_set(idx)
        self.layer_list.activate(idx)
        self._load_selected_layer_controls()

    def _selected_layer_key(self) -> Optional[str]:
        sel = self.layer_list.curselection()
        if not sel:
            return None
        idx = int(sel[0])
        if idx < 0 or idx >= len(self.layer_order):
            return None
        return self.layer_order[idx]

    def _on_layer_select(self, _event=None):
        self._load_selected_layer_controls()

    def _load_selected_layer_controls(self):
        key = self._selected_layer_key()
        if key is None:
            return
        layer = self.layers[key]
        self._updating_layer_controls = True
        try:
            self.layer_visible_var.set(layer.visible)
            self.flip_x_var.set(layer.flip_x)
            self.flip_y_var.set(layer.flip_y)
            for var, ent, val, digits in (
                (self.opacity_var, self.opacity_entry, layer.opacity, 3),
                (self.scale_var, self.scale_entry, layer.scale, 3),
                (self.rotation_var, self.rotation_entry, layer.rotation, 2),
                (self.xoffset_var, self.xoffset_entry, layer.x_offset, 2),
                (self.yoffset_var, self.yoffset_entry, layer.y_offset, 2),
            ):
                var.set(round(val, digits))
                if abs(val - float(ent.placeholder)) < 1e-9:
                    ent._show_placeholder()
                else:
                    ent._hide_placeholder()
                    ent.var.set(format_trimmed_number(val, 3))

            if layer.is_image:
                self.frame_transform.grid()
                aligned = layer.align is not None
                for frame in (self.frame_rotation, self.frame_flips):
                    frame.grid_remove() if aligned else frame.grid()
                if self._layer_fixed(layer):
                    self.frame_placement.grid_remove()
                else:
                    self.frame_placement.grid()
            else:
                self.frame_transform.grid_remove()
        finally:
            self._updating_layer_controls = False
        self._refresh_align_button()

    def _apply_layer_controls(self):
        if self._updating_layer_controls:
            return
        key = self._selected_layer_key()
        if key is None:
            return
        layer = self.layers[key]

        # Writing slider values onto the stage outline or the cut path would make
        # the preview disagree with what actually gets cut, and a fixed layer's
        # scale and position are measured rather than chosen.
        # An aligned image takes only opacity (and Visible, below): the
        # alignment places it.
        if layer.is_image:
            layer.opacity = float(self.opacity_var.get())
        if layer.is_image and layer.align is None:
            layer.rotation = float(self.rotation_var.get())
            layer.flip_x = bool(self.flip_x_var.get())
            layer.flip_y = bool(self.flip_y_var.get())
            if not self._layer_fixed(layer):
                layer.scale = float(self.scale_var.get())
                layer.x_offset = float(self.xoffset_var.get())
                layer.y_offset = float(self.yoffset_var.get())

        visible = bool(self.layer_visible_var.get())
        if visible != layer.visible:
            layer.visible = visible
            self._relabel_layer(key)
        self._when_idle("redraw", self._redraw_only)

    def _move_selected_layer(self, direction: int):
        key = self._selected_layer_key()
        if key is None:
            return
        idx = self.layer_order.index(key)
        new_idx = idx + direction
        if 0 <= new_idx < len(self.layer_order):
            self.layer_order[idx], self.layer_order[new_idx] = self.layer_order[new_idx], self.layer_order[idx]
            self._refresh_layer_list(select_key=key)
            self.update_preview(rebuild=False)

    def _delete_selected_layer(self):
        """Images only. The stage outline and the cut path are part of the app
        rather than something the user added, so they are hidden with the Visible
        box instead."""
        key = self._selected_layer_key()
        if key is None:
            return
        if key in ("stage", "path"):
            self._set_status(f"{self.layers[key].name} can't be deleted. Untick Visible to hide it.")
            return
        # Overlays aligned to this layer keep their on-screen placement: flatten
        # them with its transform while it still exists.
        kept = []
        overlays = [lay for lay in self.layers.values()
                    if lay.align is not None and lay.align.reference_key == key]
        if overlays:
            R = self._image_affine(self.layers[key]).get_matrix()
            for lay in overlays:
                lay.align = flatten(lay.align, R)
                kept.append(lay.name)
        self.layer_order.remove(key)
        name = self.layers.pop(key).name
        self._refresh_layer_list(select_key="stage")
        self.update_preview(rebuild=False)
        self._set_status(f"Deleted {name}."
                         + "".join(f" {n} kept its placement; its reference was deleted."
                                   for n in kept))

    def _reset_selected_layer(self):
        key = self._selected_layer_key()
        if key is None:
            return
        layer = self.layers[key]
        # Reset unpins an aligned image; it then resets like any free image.
        was_aligned = layer.align is not None
        layer.align = None
        layer.rotation = 0.0
        layer.opacity = 1.0
        layer.flip_x = layer.flip_y = False
        # A fixed layer's scale and position are measured, not chosen, so Reset
        # leaves them alone -- the WITec image belongs where it was taken.
        if not self._layer_fixed(layer):
            layer.scale = 1.0
            layer.x_offset = 0.0
            layer.y_offset = 0.0
        if was_aligned:
            self._relabel_layer(key)
        self._load_selected_layer_controls()
        self._redraw_only()

    # ---------- landmark alignment ----------
    @staticmethod
    def _key_number(key: str) -> int:
        try:
            return int(key.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            return 0

    def _align_references(self, overlay_key: str) -> List[str]:
        """Layers the overlay can be aligned to: every other image that is not
        itself aligned (no chains), microscope images first, newest first."""
        keys = [k for k, lay in self.layers.items()
                if lay.is_image and k != overlay_key and lay.align is None]
        return sorted(keys, key=lambda k: (not k.startswith("microscope_"),
                                           -self._key_number(k)))

    def _can_align(self, key: Optional[str]) -> bool:
        layer = self.layers.get(key) if key else None
        return (layer is not None and layer.is_image
                and not key.startswith("microscope_")
                and not align_dependents(self.layers, key)
                and bool(self._align_references(key)))

    def _align_blocked_note(self, key: str) -> str:
        deps = align_dependents(self.layers, key)
        if not deps:
            return ""
        names = ", ".join(deps)
        return (f"{self.layers[key].name} is the reference for {names}; "
                f"reset {names} first to align this image.")

    def _refresh_align_button(self):
        key = self._selected_layer_key()
        self.btn_align.configure(state="normal" if self._can_align(key) else "disabled")
        # Say why when the selected image is disabled only because others depend on it.
        note = self._align_blocked_note(key) if key in self.layers else ""
        self._align_tip.text = note or ALIGN_TIP

    def _image_view(self, layer: LayerState) -> ImageView:
        return ImageView(layer.key, layer.name, layer.img_data, layer.img_w, layer.img_h,
                         self._image_affine(layer).get_matrix(),
                         layer.key.startswith("microscope_"))

    def _open_align_window(self):
        key = self._selected_layer_key()
        if not self._can_align(key) or self._dialog_open():
            return
        layer = self.layers[key]
        refs = [self._image_view(self.layers[k]) for k in self._align_references(key)]
        self._align_window = open_align_window(
            self.root, self._image_view(layer), refs, layer.align,
            lambda a, k=key: self._on_align_apply(k, a))

    def _on_align_apply(self, key: str, alignment: Alignment):
        """Pin the overlay to its reference and put it directly above it, so its
        opacity can be turned down to check the alignment by eye."""
        layer = self.layers.get(key)
        ref = self.layers.get(alignment.reference_key)
        if layer is None or ref is None:
            return
        # No chains: the window is modal, so this should not happen, but never
        # align to an aligned image or align an image others depend on.
        if ref.align is not None or align_dependents(self.layers, key):
            self._set_status(f"Did not align {layer.name}: "
                             + (f"{ref.name} is itself aligned." if ref.align is not None
                                else self._align_blocked_note(key)))
            return
        layer.align = alignment
        self.layer_order.remove(key)
        self.layer_order.insert(self.layer_order.index(ref.key), key)
        self._refresh_layer_list(select_key=key)
        self.update_preview(rebuild=False)
        self._set_status(f"Aligned {layer.name} to {ref.name}: {alignment.model}, "
                         f"{len(alignment.overlay_pts)} pairs, RMS {alignment.rms:.2f} µm.")

    # ---------- image ----------
    def _install_image(self, image, name="Uploaded Image", notes=()):
        # `notes` carries what an earlier prepare_image call found on the open
        # file (a .copy() drops frame count); preparing again is then a no-op.
        image, new_notes = prepare_image(image)
        notes = [*notes, *new_notes]
        self.image_count += 1
        key = f"image_{self.image_count}"
        layer_name = f"{name} {self.image_count}"

        w_px, h_px = image.size
        arr = _display_pixels(image)
        base_w = float(PASTED_IMAGE_WIDTH_UM)
        base_h = base_w * (h_px / max(w_px, 1))

        self.layers[key] = LayerState(key=key, name=layer_name, is_image=True,
                                      img_data=arr, img_w=base_w, img_h=base_h)

        self.layer_order.append(key)     # under everything already there

        # Whatever was selected stays selected: importing an image must not
        # start moving it under the pointer.
        self._refresh_layer_list(select_key=self._selected_layer_key())
        self.update_preview(rebuild=False)
        self._set_status(
            f"Added {layer_name}, {w_px}×{h_px} px shown as {base_w:.1f}×{base_h:.1f} µm. "
            f"Select it in the layer list to move or resize it."
            + "".join(f" {n}" for n in notes)
        )

    def _install_software_image(self, image, snap: "image_acquisition.Snapshot"):
        stage_x, stage_y = snap.stage_x, snap.stage_y
        w_px, h_px = image.size
        arr = _display_pixels(image)

        # The first image puts the displayed origin at its centre, so the WITec
        # coordinates never have to be zeroed. Later ones keep that origin and land
        # where they really are relative to it: re-adopting each time would move the
        # origin out from under a shape that has already been drawn.
        adopted = not self._origin_set
        if adopted:
            self.stage_offset = (stage_x, stage_y)
        self._origin_set = True
        centre = self._to_display((stage_x, stage_y))

        # A new layer every time, so nothing taken earlier is lost. The frame
        # covers the same patch of sample whatever resolution the camera hands
        # back, so the field size sets the extent directly.
        self.microscope_count += 1
        key = f"microscope_{self.microscope_count}"
        layer = LayerState(key=key, name=f"Microscope image {self.microscope_count}",
                           is_image=True, img_data=arr,
                           img_w=snap.width_um, img_h=snap.height_um,
                           base_rotation=-snap.rotation_deg,
                           x_offset=centre[0], y_offset=centre[1])
        self.layers[key] = layer
        self._image_snapshot = snap

        # The field-of-view outline is what you see in WITec, so it belongs on the
        # image just taken rather than on the origin.
        stage = self.layers["stage"]
        stage.x_offset, stage.y_offset = centre

        # Straight under the cut path, so the newest image is over the older
        # ones but under the path and the field of view.
        self.layer_order.insert(microscope_insert_index(self.layer_order, self.layers), key)

        if not self._view_contains(centre):
            self._centre_view_on(centre)

        self._refresh_offset_label()
        self._refresh_layer_list(select_key=self._selected_layer_key())
        self.update_preview(rebuild=False)

        where = ("this is now the origin" if adopted
                 else f"{centre[0]:+.1f}, {centre[1]:+.1f} µm from the origin")
        turned = (f", turned back {snap.rotation_deg:.4f}° to square it to the stage"
                  if abs(snap.rotation_deg) > 1e-9 else "")
        self._set_status(
            f"{layer.name}: {snap.objective} — {where}. {w_px}×{h_px} px covering "
            f"{layer.img_w:.2f}×{layer.img_h:.2f} µm{turned}."
        )

    def _open_project_page(self):
        # Returns False when no browser could be launched; show the address then,
        # so it can still be copied by hand.
        if not webbrowser.open(PROJECT_URL):
            self._set_status(f"Could not open a browser. The project page is {PROJECT_URL}")

    def _on_save_view(self):
        """Save the visualisation exactly as it stands: every visible layer, and the
        cut path at whatever step the scrubber is on."""
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_data")
        os.makedirs(folder, exist_ok=True)
        path = filedialog.asksaveasfilename(
            title="Save this view",
            initialdir=folder,
            initialfile=datetime.datetime.now().strftime("%Y-%m-%d-%H%M%S") + "_view.png",
            defaultextension=".png",
            filetypes=[("PNG image", "*.png"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            self.fig.savefig(path, dpi=200, facecolor="white")
        except Exception as e:
            self._set_status(f"Could not save the view — {e}")
            messagebox.showerror("Could not save", str(e))
            return
        self._set_status(f"View saved to {path}")

    def _upload_image(self):
        path = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All files", "*.*")]
        )
        if not path:
            return
        try:
            from PIL import Image
            with Image.open(path) as img:
                prepared, notes = prepare_image(img)   # needs the open file's frames/EXIF
            self._install_image(prepared, name="Image", notes=notes)
        except Exception as e:
            messagebox.showerror("Could not open that image", str(e))

    def _fetch_software_image(self):
        def fetch_task():
            try:
                from PIL import Image
                tmp_path = os.path.join(tempfile.gettempdir(), f"flakecutter_sw_{int(time.time())}.png")
                snap = get_coord_image_sync(mode="file", impath=tmp_path)

                def apply_image():
                    try:
                        with Image.open(snap.path) as img:
                            self._install_software_image(img.copy(), snap)
                    except Exception as e:
                        self._set_status(f"Could not read the microscope image — {e}")

                self.root.after(0, apply_image)
            except Exception as e:
                self.root.after(0, lambda err=e: messagebox.showerror("Could not get the microscope image", str(err)))
                self.root.after(0, lambda err=e: self._set_status(f"Could not get the microscope image — {err}"))

        self._set_status("Getting the microscope image...")
        threading.Thread(target=fetch_task, daemon=True).start()

    def _paste_image_from_clipboard(self, event=None):
        # bind_all fires even with the focus in a number box; let the entry
        # handle its own paste there.
        if self._dialog_open():
            return None
        if event is not None and isinstance(getattr(event, "widget", None), (tk.Entry, ttk.Entry)):
            return None
        try:
            from PIL import Image, ImageGrab
            data = ImageGrab.grabclipboard()
            if isinstance(data, Image.Image):
                self._install_image(data, name="Pasted Image")
                return "break"
            # A copied FILE arrives as a list of paths, not as a bitmap.
            if isinstance(data, list) and data:
                with Image.open(data[0]) as img:
                    prepared, notes = prepare_image(img)
                self._install_image(prepared, name="Pasted Image", notes=notes)
                return "break"
            self._set_status("There is no image on the clipboard.")
        except Exception as e:
            self._set_status(f"Could not paste that image — {e}")
        return None

    # ---------- run ----------
    def _is_running(self) -> bool:
        return self._worker is not None

    def _set_running_ui(self, running: bool):
        state_main = "disabled" if running else "normal"
        for w in (
            self.run_btn, self.mode_remove_btn, self.mode_cutout_btn,
            self.btn_rect_mode, self.btn_free_mode, self.btn_draw_safe, self.btn_draw_remove,
            self.btn_undo_pt, self.btn_close_poly, self.btn_clear_safe, self.btn_clear_remove,
            self.btn_plan_free, self.btn_prev_step, self.btn_next_step,
            self.btn_reset, self.btn_show_all, self.btn_import_wp, self.quit_btn,
            self.btn_add_image, self.btn_get_image, self.btn_save_view,
            self.btn_define_wp
        ):
            w.configure(state=state_main)
        self.point_table.set_enabled(not running)
        self.chk_fill_vertical.configure(state=state_main)
        self.chk_zigzag.configure(state=state_main)
        self.chk_save_run.configure(state=state_main)
        self.chk_reverse.configure(state=state_main)
        for ent in self.entry_order:
            ent.configure(state=state_main)
        self._sync_isolate_controls(running)
        if running:
            self.ent_run_name.configure(state="disabled")
        else:
            self._refresh_run_name_state()
        self.stop_btn.configure(state=("normal" if running else "disabled"))
        if running:
            self.progress.grid()
            self.btn_extract_waypoints.configure(state="disabled")
        else:
            self.progress.grid_remove()
            self._refresh_extract_button_state()

    def _on_run(self):
        if self.plan is None:
            if self.work_mode == WorkMode.FREE_FEATURE:
                self._set_status("Press Plan the cut first.")
                return
            self.update_preview()
        if self.plan is None:
            return
        if self.work_mode == WorkMode.DEFINED and self._defined_incomplete:
            self._set_status(self._defined_status())
            return

        # The speeds and offsets are read straight from the boxes, and an
        # imported path is drawn without them, so check them before firing.
        try:
            p = self._collect_params()
            self._validate_common(p)
        except ValueError as e:
            self._set_status(f"Check the settings — {e}")
            return

        # Show the coordinates the stage will actually be sent to, so an offset
        # that puts the cut somewhere unexpected is visible before firing.
        x0, y0 = self.plan.waypoints[0][0], self.plan.waypoints[0][1]
        ox, oy = self.stage_offset
        left = self._leftover_um2(p)
        if left is not None:
            left_txt = f"It will leave {left:.1f} µm² uncut."
        elif self.work_mode in (WorkMode.IMPORTED, WorkMode.DEFINED):
            left_txt = "Uncut area: not measured, because this path has no shape behind it."
        else:
            left_txt = "The uncut area could not be worked out."
        if not messagebox.askyesno(
            "Ready to fire the laser",
            f"This cuts the real sample.\n\n"
            f"{len(self.plan.waypoints)} waypoints, {self.plan.safe_segments} line scans, "
            f"{self.plan.fast_cut_um + self.plan.safe_cut_um:.0f} µm of cutting.\n"
            f"{left_txt}\n\n"
            f"It starts at {x0:.2f}, {y0:.2f} µm on screen,\n"
            f"which is {x0 + ox + p['delta_x']:.2f}, {y0 + oy + p['delta_y']:.2f} µm on the "
            f"WITec stage.\n"
            f"(stage offset {ox:+.2f}, {oy:+.2f};  laser offset "
            f"{p['delta_x']:+.2f}, {p['delta_y']:+.2f})\n\nGo ahead?"
        ):
            return

        self._run_started = datetime.datetime.now()
        self._set_running_ui(True)
        self.progress["value"] = 0
        self.progress["maximum"] = len(self.plan.waypoints)
        self._set_status("Starting...")
        self._worker = RunWorker(self.plan.waypoints, p, self.stage_offset, self._q)
        self._worker.start()

    def _refresh_extract_button_state(self):
        """Rectangle mode: enabled whenever there is a plan, since the preview
        rebuilds it on every change. Free mode: also needs the plan to be the
        current one, so it cannot hand out pre-edit waypoints."""
        ready = self.plan is not None and bool(self.plan.waypoints)
        if ready and self.work_mode == WorkMode.FREE_FEATURE:
            ready = not self._free_plan_dirty
        if ready and self.work_mode == WorkMode.DEFINED:
            ready = not self._defined_incomplete
        self.btn_extract_waypoints.configure(state="normal" if ready else "disabled")

    def _write_waypoint_block(self, f):
        """Displayed coordinates, the same numbers the preview draws. The offsets
        are written separately rather than folded in, so this stays a plain
        `WAYPOINTS = [...]` block that simple_waypoint_plot.py can read."""
        f.write("WAYPOINTS = [\n")
        for x, y, laser_on, cut_type in self.plan.waypoints:
            f.write(f"    ({x:.6f}, {y:.6f}, {laser_on}, {cut_type!r}),\n")
        f.write("]\n")

    def _write_offset_block(self, f, p):
        """The two offsets, kept apart: the stage offset is where the displayed
        origin sits, the laser offset is crosshair-to-beam calibration."""
        ox, oy = self.stage_offset
        f.write("# WITec coordinate = waypoint + stage offset + laser offset\n")
        f.write(f"stage_offset_x_um={ox:.6f}\n")
        f.write(f"stage_offset_y_um={oy:.6f}\n")
        f.write(f"laser_offset_x_um={p['delta_x']:.6f}\n")
        f.write(f"laser_offset_y_um={p['delta_y']:.6f}\n")
        f.write(f"witec_x_um=x_um{ox + p['delta_x']:+.6f}\n")
        f.write(f"witec_y_um=y_um{oy + p['delta_y']:+.6f}\n")

    def _on_extract_waypoints(self):
        if self.plan is None or not self.plan.waypoints:
            self._set_status("There is no path to save yet.")
            return

        run_data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_data")
        os.makedirs(run_data_dir, exist_ok=True)
        default_name = f"waypoints_{datetime.datetime.now().strftime('%Y-%m-%d-%H%M%S')}.txt"

        path = filedialog.asksaveasfilename(
            title="Save the waypoints",
            initialdir=run_data_dir,
            initialfile=default_name,
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if not path:
            return

        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"# Waypoints extracted on {datetime.datetime.now().isoformat(timespec='seconds')}\n")
                f.write("# (x_um, y_um, laser_on, cut_type)  cut_type: 'fast' = stage move, 'safe' = line scan\n")
                f.write("# Point simple_waypoint_plot.py's SOURCE_FILE at this file.\n")
                f.write("# Import this file back into the app for the shape and the settings\n"
                        "# as well as the path.\n")
                if self.reverse_var.get():
                    f.write("# Cut in reverse order. The waypoints below are already in the\n"
                            "# order they are cut, so nothing needs reversing again.\n")
                self._write_offset_block(f, self._collect_params())
                f.write("\n")
                write_design(f, self._design())
                f.write("\n")
                self._write_waypoint_block(f)
            self._set_status(f"Saved to {path}")
        except Exception as e:
            self._set_status(f"Could not save the waypoints — {e}")
            messagebox.showerror("Could not save", str(e))

    def _on_stop(self):
        if self._worker is not None:
            self._worker.abort()
            self._set_status("Stopping...")

    def _poll_worker_queue(self):
        try:
            while True:
                item = self._q.get_nowait()
                tag = item[0]
                if tag == "progress":
                    _, cur, total = item
                    self.progress["maximum"] = total
                    self.progress["value"] = cur
                    self._set_status(f"Cutting — waypoint {cur} of {total}")
                elif tag == "failed":
                    # Modal: this is the one failure that may need doing something
                    # at the instrument, and a status line can go unseen.
                    self._set_status(item[1])
                    messagebox.showerror("The run failed", item[1])
                elif tag == "timing":
                    self._save_timing_data(item[1], item[2], item[3])
                elif tag == "done":
                    self._set_running_ui(False)
                    self._worker = None
        except queue.Empty:
            pass
        self.root.after(80, self._poll_worker_queue)

    def _save_timing_data(self, events: List[Tuple[float, float, int, str]],
                          missed: int, aborted: bool):
        if self.plan is None:
            return

        # A missed position means the cut landed wherever the stage stopped.
        note = (f"  ⚠ {missed} moves did not reach their target and were accepted "
                f"anyway, so those cuts landed wherever the stage stopped."
                if missed else "")
        total = events[-1][1] if events else 0.0
        # The last waypoint the stage actually reached: the whole plan, unless
        # Stop was pressed part way. Shutter events do not count -- the laser can
        # open for a move that never happened.
        executed = max((i for _s, _e, i, what in events
                        if not what.startswith("laser")), default=-1) + 1
        outcome = (f"Stopped after {total:.1f} s, at waypoint {executed} of "
                   f"{len(self.plan.waypoints)}." if aborted
                   else f"Done in {total:.1f} s.")

        if not self.save_run_var.get():
            self._set_status(f"{outcome} (Save run data is unticked, so no log "
                             f"was written.)" + note)
            return

        p = self._collect_params()
        now = datetime.datetime.now()
        started = self._run_started or now
        filename = self._run_data_path()
        safe_pts, remove_pts = self._plan_regions(p)
        if self.work_mode == WorkMode.RECTANGLE and is_axis_aligned(p["rotation_deg"]):
            planner = "spiral"
        elif self.work_mode in (WorkMode.RECTANGLE, WorkMode.FREE_FEATURE):
            planner = "free"
        else:
            planner = "none"     # imported or typed in, cut as it stands

        kinds: Dict[str, Tuple[float, int]] = {}
        for t_start, t_end, _i, what in events:
            secs, n = kinds.get(what, (0.0, 0))
            kinds[what] = (secs + t_end - t_start, n + 1)
        in_calls = sum(secs for secs, _n in kinds.values())

        try:
            with open(filename, "w", encoding="utf-8") as f:
                f.write("=" * 70 + "\n")
                f.write(f" FLAKE CUTTER RUN LOG{' -- STOPPED PART WAY' if aborted else ''}"
                        f"   {now.isoformat(timespec='seconds')}\n")
                f.write("=" * 70 + "\n")

                f.write(f"app_version={self.version_info}\n")
                f.write(f"run_started={started.isoformat(timespec='milliseconds')}\n")
                f.write(f"run_finished={now.isoformat(timespec='milliseconds')}\n")
                f.write(f"stopped_by_user={aborted}\n")

                f.write("\n[1] WHAT WAS CUT\n")
                f.write(f"work_mode={self.work_mode.name}\n")
                if self._imported_from:
                    f.write(f"imported_from={self._imported_from}\n")
                f.write(f"cut_mode={self.current_mode.name}\n")
                f.write(f"planner={planner}\n")
                f.write(f"fill_vertical={bool(self.fill_vertical_var.get())}\n")
                f.write(f"zigzag_safe_edge={bool(self.zigzag_var.get())}\n")
                f.write(f"isolate_first={bool(self.isolate_var.get())}\n")
                f.write(f"reverse_order={bool(self.reverse_var.get())}\n")

                f.write("\n[2] SHAPE AS PLANNED\n")
                f.write("# The two outlines the planner was handed, in displayed\n"
                        "# coordinates. In rectangle mode they come from the parameters in\n"
                        "# [3], already rotated; in free mode they are the drawn points.\n"
                        "# An empty keep outline means nothing was protected. Import this\n"
                        "# log back into the app and the shape comes with it.\n")
                write_outline(f, "REMOVE_OUTLINE", remove_pts)
                write_outline(f, "KEEP_OUTLINE", safe_pts)

                f.write("\n[3] PARAMETERS AS ENTERED\n")
                f.write("# Every box in the window, exactly as it read when Run was pressed.\n")
                for key, val in p.items():
                    f.write(f"{key}={val}\n")

                f.write("\n[4] COORDINATE OFFSETS\n")
                self._write_offset_block(f, p)

                f.write("\n[5] IMAGE CALIBRATION\n")
                f.write("# WITec Control's own calibration for the objective in use. A shape\n"
                        "# drawn on a microscope image is placed with these, so a run can be\n"
                        "# re-read if any of them is ever found to be wrong.\n")
                snap = self._image_snapshot
                if snap is None:
                    f.write("microscope_image=none loaded\n")
                else:
                    f.write(f"objective={snap.objective}\n")
                    f.write(f"camera_field_x_um={snap.width_um:.4f}\n")
                    f.write(f"camera_field_y_um={snap.height_um:.4f}\n")
                    f.write(f"camera_rotation_deg={snap.rotation_deg:.4f}\n")
                    f.write(f"microscope_image_stage_x_um={snap.stage_x:.4f}\n")
                    f.write(f"microscope_image_stage_y_um={snap.stage_y:.4f}\n")
                    f.write(f"microscope_image_file={snap.path}\n")
                f.write(f"probe_position_x={image_acquisition.PROBE_POSITION[0]:.4f}\n")
                f.write(f"probe_position_y={image_acquisition.PROBE_POSITION[1]:.4f}\n")
                # A flipped microscope image no longer matches the stage, which
                # matters for anything drawn on it.
                flipped = [
                    f"{lay.name} ({' and '.join(a for a, on in (('horizontally', lay.flip_x), ('vertically', lay.flip_y)) if on)})"
                    for lay in self.layers.values()
                    if lay.key.startswith("microscope_") and (lay.flip_x or lay.flip_y)]
                f.write(f"microscope_images_flipped={'; '.join(flipped) or 'none'}\n")
                # Which overlay image a cut may have been traced from, and how it
                # was placed.
                aligned = [lay for lay in self.layers.values() if lay.align is not None]
                for lay in aligned:
                    a = lay.align
                    n = len(a.overlay_pts)
                    if a.reference_key is not None and a.reference_key in self.layers:
                        f.write(f"overlay_alignment={lay.name} -> "
                                f"{self.layers[a.reference_key].name}, {a.model}, "
                                f"{n} pairs, rms {a.rms:.3f} um\n")
                    else:
                        f.write(f"overlay_alignment={lay.name} -> (reference deleted, "
                                f"placement kept), {a.model}, {n} pairs\n")
                if not aligned:
                    f.write("overlay_alignment=none\n")

                f.write("\n[6] PLAN GEOMETRY\n")
                f.write(f"total_waypoints={len(self.plan.waypoints)}\n")
                f.write(f"waypoints_executed={executed}\n")
                if aborted:
                    f.write("# the run was stopped part way, so the lengths and the uncut\n"
                            "# area below are the whole plan, not the part that was cut\n")
                f.write(f"fast_cut_um={self.plan.fast_cut_um:.3f}\n")
                f.write(f"safe_cut_um={self.plan.safe_cut_um:.3f}\n")
                f.write(f"line_scans={self.plan.safe_segments}\n")
                f.write(f"travel_um={self.plan.travel_um:.3f}\n")
                left = self._leftover_um2(p)
                f.write(f"unablated_um2={left:.4f}\n" if left is not None
                        else "unablated_um2=not measurable\n")

                f.write("\n[7] PLANNER WARNINGS\n")
                for w in self.plan.warnings:
                    f.write(f"{w}\n")
                if not self.plan.warnings:
                    f.write("none\n")

                f.write("\n[8] MEASURED TIME\n")
                f.write("# Measured, never estimated. The clock is read immediately either\n"
                        "# side of every SDK call that takes time -- each shutter operation,\n"
                        "# each stage move, each line scan -- so a call's own duration is\n"
                        "# separated from the time the app spent between calls.\n")
                f.write(f"total_s={total:.4f}\n")
                f.write(f"in_sdk_calls_s={in_calls:.4f}\n")
                f.write(f"between_calls_s={total - in_calls:.4f}\n")
                f.write(f"missed_moves={missed}\n")
                f.write(f"ignore_position_not_reached={hardware.IGNORE_POSITION_NOT_REACHED}\n")
                for what in sorted(kinds):
                    secs, n = kinds[what]
                    f.write(f"{what}_s={secs:.4f}  n={n}\n")

                f.write("\n[9] EVENT LOG\n")
                f.write("# Every timed call, in the order it happened. t_start and t_end are\n"
                        "# seconds from run_started; x_um and y_um are the waypoint the call\n"
                        "# was working towards.\n")
                f.write("#  t_start      t_end      dur_s     wp         x_um         y_um  event\n")
                for t_start, t_end, i, what in events:
                    if 0 <= i < len(self.plan.waypoints):
                        x, y = self.plan.waypoints[i][0], self.plan.waypoints[i][1]
                        where = f"{x:>13.4f}{y:>13.4f}"
                    else:
                        where = " " * 26
                    f.write(f"{t_start:>9.4f}{t_end:>11.4f}{t_end - t_start:>11.4f}"
                            f"{i:>7}{where}  {what}\n")

                f.write("\n[10] WAYPOINTS\n")
                f.write("# (x_um, y_um, laser_on, cut_type)   "
                        "'fast' = stage move, 'safe' = line scan\n")
                f.write("# Displayed coordinates -- add the offsets in [4] for WITec ones.\n")
                self._write_waypoint_block(f)

            self._set_status(f"{outcome} Run log saved to {filename}" + note)
            print(f"Saved run data to {filename}")
            # Fresh name for the next cut, so two runs cannot overwrite each other.
            self.run_name_var.set(self._default_run_name())
        except Exception as e:
            print(f"Failed to save run data: {e}")
            self._set_status(f"Could not save the run log — {e}")
