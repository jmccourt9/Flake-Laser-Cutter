"""Rectangle-mode path planning: an inward spiral to clear a rectangle
(REMOVE) or an outward spiral to cut a kerf around one (CUTOUT).

An axis-aligned spiral is all horizontal and vertical moves, so it runs
entirely in fast mode. A rectangle turned to any angle that is not a multiple
of 90 degrees cannot be, so it is handed to the free planner instead, which
outlines it with line scans and fills it with axis-aligned lines.
"""

import math
from typing import Dict, List, Tuple

from geometry import Point, _dist, _rect_from_centre, _rotate_points
from plan_types import FAST, Mode, PassType, PlanResult, SegmentOp, build_plan

# How far off a multiple of 90 degrees a rectangle may be and still count as
# axis-aligned, in degrees.
ROTATION_TOL_DEG = 1e-6


def _inward_spiral(cx: float, cy: float, w: float, h: float, beam: float,
                   overlap: float, margin: float) -> List[Point]:
    """Concentric rectangles sweeping inward to clear a (w x h) rectangle."""
    clearance = beam / 2.0 + margin
    spacing = beam - overlap
    if spacing <= 0:
        raise ValueError("Overlap must be smaller than the spot size.")
    wx = w / 2.0 - clearance
    hy = h / 2.0 - clearance
    if wx < 0 or hy < 0:
        raise ValueError("The rectangle is too small for this spot size.")

    # Fit a whole number of rings into the shorter half-axis, so every step is
    # the same size and the innermost ring lands exactly on the centre instead of
    # after a short leftover step.
    rings = int(math.ceil(min(wx, hy) / spacing)) if min(wx, hy) > 1e-9 else 0
    step = min(wx, hy) / rings if rings else 0.0

    pts = [(cx - wx, cy - hy)]
    for _ in range(rings):
        # Bottom, right, top, then down the left edge onto the next ring's row.
        # There is deliberately no step across to the next ring's left edge: the
        # next bottom edge sweeps straight through it.
        pts += [(cx + wx, cy - hy), (cx + wx, cy + hy), (cx - wx, cy + hy)]
        hy_n = max(0.0, hy - step)
        pts.append((cx - wx, cy - hy_n))
        wx, hy = max(0.0, wx - step), hy_n

    # One straight sweep along whatever the rings left over -- the last step onto
    # the centre of a square, or the rest of the long axis of an elongated
    # rectangle. The spiral is still on the previous ring's left edge, so square
    # up in x first; for anything but a tall rectangle that corner is the end.
    if hy <= 1e-9:
        end = (cx + wx, cy) if pts[-1][0] <= cx else (cx - wx, cy)
    else:
        end = (cx, cy + hy) if pts[-1][1] <= cy else (cx, cy - hy)
    for q in ((end[0], pts[-1][1]), end):
        if _dist(pts[-1], q) > 1e-9:
            pts.append(q)

    return pts


def _outward_spiral(cx: float, cy: float, w: float, h: float, beam: float,
                    overlap: float, kerf: float, margin: float) -> List[Point]:
    """Concentric rectangles sweeping outward from just outside a kept (w x h)
    region to the kerf boundary, cutting it free from its surroundings."""
    clearance = beam / 2.0 + margin
    spacing = beam - overlap
    if spacing <= 0:
        raise ValueError("Overlap must be smaller than the spot size.")
    wx = w / 2.0 + clearance
    hy = h / 2.0 + clearance
    span = kerf - 2.0 * clearance
    if span < 0:
        raise ValueError("The kerf is too narrow for this spot size.")

    # Fit a whole number of rings into the span, so every step is the same size
    # and the outermost ring lands exactly on the kerf boundary. Stepping by
    # `spacing` and clamping delivers a narrower kerf than asked for.
    rings = int(math.ceil(span / spacing))
    step = span / rings if rings else 0.0

    pts = [(cx - wx, cy - hy)]
    for _ in range(rings):
        # Bottom, right, top, then down the left edge onto the next ring's row.
        # There is deliberately no step across to the next ring's left edge: the
        # next bottom edge sweeps straight through it.
        pts += [(cx + wx, cy - hy), (cx + wx, cy + hy), (cx - wx, cy + hy)]
        pts.append((cx - wx, cy - hy - step))
        wx += step
        hy += step
    # The outermost ring, closed on its own bottom left corner.
    pts += [(cx + wx, cy - hy), (cx + wx, cy + hy), (cx - wx, cy + hy), (cx - wx, cy - hy)]

    return pts


def _rect_corners(cx: float, cy: float, w: float, h: float, rot: float) -> List[Point]:
    x0, x1, y0, y1 = _rect_from_centre(cx, cy, w, h)
    return _rotate_points([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], cx, cy, rot)


def is_axis_aligned(rotation_deg: float) -> bool:
    """A rectangle at 0, 90, 180 or 270 degrees is still axis-aligned, so the
    spiral is still all horizontal and vertical moves."""
    return abs(rotation_deg) % 90.0 < ROTATION_TOL_DEG or \
        90.0 - (abs(rotation_deg) % 90.0) < ROTATION_TOL_DEG


def rect_regions(params: Dict[str, float], mode: Mode) -> Tuple[List[Point], List[Point]]:
    """(SAFE, REMOVE) outlines for a rectangle plan -- the same two the free
    planner is handed, so a caller can measure a rectangle plan the same way."""
    cx, cy = params["center_x"], params["center_y"]
    w, h, kerf, rot = params["rect_w"], params["rect_h"], params["kerf_width"], params["rotation_deg"]
    if mode == Mode.REMOVE:
        return [], _rect_corners(cx, cy, w, h, rot)
    return (_rect_corners(cx, cy, w, h, rot),
            _rect_corners(cx, cy, w + 2 * kerf, h + 2 * kerf, rot))


def build_plan_rectangle(params: Dict[str, float], mode: Mode,
                         vertical_fill: bool = False,
                         zigzag_safe_edge: bool = False,
                         isolate_first: bool = False) -> PlanResult:
    cx, cy = params["center_x"], params["center_y"]
    w, h = params["rect_w"], params["rect_h"]
    kerf = params["kerf_width"]
    rot = params["rotation_deg"]

    if not is_axis_aligned(rot):
        # Delegate: the free planner already knows how to outline an arbitrary
        # polygon with line scans and fill it with axis-aligned lines. In CUTOUT
        # the rotated middle rectangle is the SAFE polygon, so the safe-edge
        # zigzag applies there; in REMOVE there is nothing to protect.
        from path_free import build_plan_free
        safe, remove = rect_regions(params, mode)
        return build_plan_free(params, safe, remove, vertical_fill, zigzag_safe_edge,
                               isolate_first and mode == Mode.CUTOUT)

    beam, overlap, margin = params["beam_size"], params["overlap"], params["beam_margin_um"]
    if mode == Mode.REMOVE:
        spiral = _inward_spiral(cx, cy, w, h, beam, overlap, margin)
    else:
        spiral = _outward_spiral(cx, cy, w, h, beam, overlap, kerf, margin)

    pts = _rotate_points(spiral, cx, cy, rot)

    # NaN is the only value that compares unequal to itself.
    for x, y in pts:
        if x != x or y != y:
            raise ValueError("The rectangle numbers do not make sense -- check them.")

    # Waypoint 0 IS the first spiral point -- repeating it would command a move
    # to where the stage already is, with the laser on, which is a dwell burn.
    ops = [SegmentOp(pts[i - 1], pts[i], True, PassType.SPIRAL, FAST)
           for i in range(1, len(pts)) if _dist(pts[i - 1], pts[i]) > 1e-10]
    if _dist(pts[-1], pts[0]) > 1e-10:
        ops.append(SegmentOp(pts[-1], pts[0], False, PassType.TRAVEL, FAST))

    return build_plan(ops)
