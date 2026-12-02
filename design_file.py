"""The design behind a path: the mode it was drawn in, the numbers in the boxes
and the shape itself.

Written into the waypoint file and the run log, so either can be imported back
and carried on with -- redraw a corner, turn the rectangle, re-plan. A file
without it still gives up its waypoints; the path is then all there is.

Everything is plain `key=value` lines and `NAME = [(x, y), ...]` blocks, so the
reader finds them wherever they sit in the file and ignores the rest.
"""

import re
from typing import Dict, List, Optional, Tuple

Point = Tuple[float, float]

FLAGS = ("work_mode", "cut_mode")
SWITCHES = ("fill_vertical", "zigzag_safe_edge", "isolate_first")
OUTLINES = (("REMOVE_OUTLINE", "remove_pts"), ("KEEP_OUTLINE", "keep_pts"))


def write_outline(f, name: str, pts: List[Point]) -> None:
    """One shape, as the corners that were clicked."""
    f.write(f"{name} = [\n")
    for x, y in pts:
        f.write(f"    ({x:.6f}, {y:.6f}),\n")
    f.write("]\n")


def write_design(f, design: Dict) -> None:
    """The whole design as one block. `design` carries work_mode, cut_mode, the
    two switches, a `params` dict of every box, and in free mode the drawn
    `remove_pts` and `keep_pts`."""
    for key in FLAGS + SWITCHES:
        if key in design:
            f.write(f"{key}={design[key]}\n")
    for key, value in design.get("params", {}).items():
        f.write(f"{key}={value}\n")
    for name, field in OUTLINES:
        if design.get(field) is not None:
            write_outline(f, name, design[field])


def _read_outline(text: str, name: str) -> Optional[List[Point]]:
    block = re.search(rf"^\s*{name}\s*=\s*\[(.*?)^\s*\]", text, re.S | re.M)
    if block is None:
        return None
    return [(float(x), float(y)) for x, y in
            re.findall(r"\(\s*([-+\d.eE]+)\s*,\s*([-+\d.eE]+)\s*\)", block.group(1))]


def read_design(text: str) -> Dict:
    """What a file says about the design behind its waypoints.

    Anything missing is simply absent, so a bare waypoint list gives {} and the
    caller falls back to the path alone. Every numeric `key=value` line becomes
    a parameter; the caller takes the keys it has boxes for and ignores the rest,
    which is what lets a run log -- full of measured numbers -- be read too.
    """
    design: Dict = {}
    for key in FLAGS:
        m = re.search(rf"^\s*{key}\s*=\s*(\w+)", text, re.M)
        if m:
            design[key] = m.group(1)
    for key in SWITCHES:
        m = re.search(rf"^\s*{key}\s*=\s*(\w+)", text, re.M)
        if m:
            design[key] = m.group(1).lower() in ("true", "1", "yes", "on")

    params: Dict[str, float] = {}
    for key, value in re.findall(r"^\s*([A-Za-z_]\w*)\s*=\s*(-?[\d.]+(?:[eE][-+]?\d+)?)\s*$",
                                 text, re.M):
        try:
            params[key] = float(value)
        except ValueError:
            continue
    if params:
        design["params"] = params

    for name, field in OUTLINES:
        pts = _read_outline(text, name)
        if pts is not None:
            design[field] = pts
    return design
