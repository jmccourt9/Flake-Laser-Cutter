"""Shared shapes and parameters for the planner tests.

`run` is not imported because it pulls in the tkinter GUI, so the planner
parameters are copied here literally.
"""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

L_SHAPE = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]


def square(side):
    h = side / 2.0
    return [(-h, -h), (h, -h), (h, h), (-h, h)]


def regular_polygon(n_sides, radius, rotation_rad=math.pi / 2):
    return [(radius * math.cos(rotation_rad + 2 * math.pi * i / n_sides),
             radius * math.sin(rotation_rad + 2 * math.pi * i / n_sides))
            for i in range(n_sides)]


def big_square(half=30):
    return [(-half, -half), (half, -half), (half, half), (-half, half)]


@pytest.fixture
def PARAMS():
    return {
        "beam_size": 0.66, "overlap": 0.20, "beam_margin_um": 0,
        "safe_layers_outer": 0, "safe_layers_inner": 0, "safe_edge_gap_um": 0.0,
        "isolation_width_um": 2.0, "drift_allowance_um": 1.0,
    }
