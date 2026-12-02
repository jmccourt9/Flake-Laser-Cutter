"""Entry point for the Flake Cutter. Run this file."""

import tkinter as tk

from gui_app import FlakeCutterApp

# ======================================================================
# Spot size at each laser power:
# 40% - 0.66 um - RECOMMENDED POWER
# 45% - 0.74 um
# 50% - 0.82 um
# 55% - 0.88 um
# 60% - 0.90 um
# ======================================================================

# PARAMETERS -- the values the boxes start with. Change them in the window while
# you work; edit them here only to change what every session starts from.

PARAMETERS = {
    # Rectangle mode
    "center_x": 0.0,
    "center_y": 0.0,
    "rect_w": 25.0,
    "rect_h": 25.0,
    "kerf_width": 15.0,      # width of the ring cut around a rectangle you keep
    "rotation_deg": 0.0,     # anything off a multiple of 90 is planned as a free shape

    # Laser and motion
    "cut_speed": 50.0,       # um/s with the laser on
    "travel_speed": 50.0,    # um/s with the laser off
    "beam_size": 0.66,       # um; 0.66 is for 40% power
    "overlap": 0.20,         # um; spot size minus overlap is the step between cut lines
    "beam_margin_um": 0,     # um of extra clearance, for ablation past the spot
                             # itself. Negative cuts into the shape you keep.

    # Crosshair-to-laser offset, added to every move. Measured from a burn mark.
    # WITec Control reports -0.23 in X and -0.41 in Y, which the marks do not support.
    "delta_x": -0.6,          # um
    "delta_y": -0.9,          # um

    # Line scans along the edges. 0 means none, and the fast fill runs right up to
    # the edge. Each pass is one line deeper than the last.
    "safe_layers_outer": 0,            # just inside the edge being removed
    "safe_layers_inner": 0,            # just outside the shape being kept
    "safe_edge_gap_um": 0.0,           # extra gap the fill keeps from that shape;
                                       # negative lets the fill cut into it
    "isolation_width_um": 2.0,         # width of the band cut around the keep shape first
    "drift_allowance_um": 1.0,         # how far each band scan runs past its corners, and
                                       # how far the fill overlaps the band

    # Line scans
    "linescan_points": 2,
    "linescan_integration_time": 0.001,  # s per point; a scan takes points x this
    # A scan costs about 8.7 s plus 2.3 s per second asked for here, so going
    # below 0.01 s saves nothing more. See speed_analysis/README.md.
}

# ======================================================================

APP_VERSION_INFO = "Last update on 2026/10/26."

def main():
    root = tk.Tk()
    FlakeCutterApp(root, parameters=PARAMETERS, version_info=APP_VERSION_INFO)
    root.mainloop()


if __name__ == "__main__":
    main()
