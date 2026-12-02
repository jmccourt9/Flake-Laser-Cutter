import math
import re

import pytest

from conftest import big_square, square
from path_free import _overshoot_edge, build_plan_free, isolation_ring_count


def test_ring_count_defaults():
    assert isolation_ring_count(2.0, 0.66, 0.46) == 4


def test_ring_count_minimum_is_one():
    assert isolation_ring_count(0.66, 0.66, 0.46) == 1


def test_ring_count_exact_multiple_does_not_round_up():
    assert isolation_ring_count(0.66 + 2 * 0.46, 0.66, 0.46) == 3


@pytest.mark.parametrize("keep, width, drift, message", [
    ([], 2.0, 1.0, "Isolate first needs an area to keep."),
    (square(10), 0.5, 0.0, "Isolation width must be at least the spot size (0.66 µm)."),
    (square(10), 2.0, -0.1, "Drift allowance must be between 0 and 1.54 µm"),
    (square(10), 2.0, 1.7, "Drift allowance must be between 0 and 1.54 µm"),
])
def test_isolate_validation(PARAMS, keep, width, drift, message):
    p = dict(PARAMS, isolation_width_um=width, drift_allowance_um=drift)
    with pytest.raises(ValueError, match=re.escape(message)):
        build_plan_free(p, keep, big_square(), isolate_first=True)


def test_drift_at_limit_is_accepted(PARAMS):
    p = dict(PARAMS, drift_allowance_um=2.0 - 0.33 - 0.13)
    build_plan_free(p, square(10), big_square(), isolate_first=True)


def test_isolate_off_is_unchanged(PARAMS):
    before = build_plan_free(PARAMS, square(10), big_square())
    assert build_plan_free(PARAMS, square(10), big_square(), isolate_first=False).waypoints == before.waypoints


# ---- Task 2: the isolation band -------------------------------------------

from shapely.geometry import LineString, Polygon

from conftest import L_SHAPE, regular_polygon
from geometry import _dist


def scans(plan):
    wps = plan.waypoints
    return [(tuple(wps[i - 1][:2]), tuple(wps[i][:2]))
            for i in range(1, len(wps)) if wps[i][3] == "safe"]


def ring0(plan, keep, c=0.33, s=0.46):
    poly = Polygon(keep)
    return [(a, b) for a, b in scans(plan)
            if LineString([a, b]).interpolate(0.5, normalized=True).distance(poly) <= c + s / 2]


def mitre_edge_lengths(keep, d):
    ring = Polygon(keep).buffer(d, join_style=2, mitre_limit=10).exterior.coords
    return [((ring[i][0], ring[i][1]), (ring[i + 1][0], ring[i + 1][1]))
            for i in range(len(ring) - 1)]


def matched(ring, mitre):
    """Pair each scan with the mitre edge it is collinear with; yields
    ((a, b), mitre_length)."""
    out = []
    for a, b in ring:
        la = _dist(a, b)
        u = ((b[0] - a[0]) / la, (b[1] - a[1]) / la)
        for p, q in mitre:
            lm = _dist(p, q)
            v = ((q[0] - p[0]) / lm, (q[1] - p[1]) / lm)
            perp = abs((a[0] - p[0]) * v[1] - (a[1] - p[1]) * v[0])
            if u[0] * v[0] + u[1] * v[1] > 0.999999 and perp < 1e-6:
                out.append(((a, b), lm))
                break
    return out


def test_first_laser_on_move_is_a_ring0_scan(PARAMS):
    plan = build_plan_free(PARAMS, square(10), big_square(), isolate_first=True)
    i = next(k for k, wp in enumerate(plan.waypoints) if wp[2])
    assert plan.waypoints[i][3] == "safe"
    assert LineString([plan.waypoints[i-1][:2], plan.waypoints[i][:2]]).distance(Polygon(square(10))) == pytest.approx(0.33, abs=1e-6)


def test_band_has_n_rings_of_scans(PARAMS):
    plan = build_plan_free(PARAMS, regular_polygon(5, 5), big_square(), isolate_first=True)
    assert len(scans(plan)) == 4 * 5


def test_convex_overshoot_is_exactly_e(PARAMS):
    plan = build_plan_free(PARAMS, square(10), big_square(), isolate_first=True)
    c, e = 0.33, 1.0
    for a, b in ring0(plan, square(10)):
        assert _dist(a, b) == pytest.approx(10 + 2 * c + 2 * e, abs=1e-6)


def test_concave_corner_gets_no_overshoot(PARAMS):
    plan = build_plan_free(PARAMS, L_SHAPE, big_square(), isolate_first=True)
    ring = ring0(plan, L_SHAPE)
    mitre = mitre_edge_lengths(L_SHAPE, 0.33)
    extra = sorted(_dist(a, b) - m for (a, b), m in matched(ring, mitre))
    assert extra == pytest.approx([1.0, 1.0, 2.0, 2.0, 2.0, 2.0], abs=1e-5)


def test_consecutive_scans_cross_and_are_joined_by_laser_off_moves(PARAMS):
    plan = build_plan_free(PARAMS, regular_polygon(6, 5), big_square(), isolate_first=True)
    wps = plan.waypoints
    safe_idx = [i for i, wp in enumerate(wps) if wp[3] == "safe"]
    seg = lambda i: LineString([wps[i-1][:2], wps[i][:2]])
    for i, j in zip(safe_idx, safe_idx[1:6]):
        assert j == i + 2 and wps[i + 1][2] is False
        assert seg(i).intersects(seg(j))
    assert seg(safe_idx[5]).intersects(seg(safe_idx[0]))


def test_keep_touching_remove_edge_warns_and_is_legal(PARAMS):
    keep = [(25, -5), (35, -5), (35, 5), (25, 5)]
    plan = build_plan_free(PARAMS, keep, big_square(), isolate_first=True)
    assert any("cannot be fully isolated" in w for w in plan.warnings)


def test_repaired_bow_tie_gets_two_closed_bands(PARAMS):
    bow = [(-6, -4), (6, 4), (6, -4), (-6, 4)]
    plan = build_plan_free(PARAMS, bow, big_square(), isolate_first=True)
    assert not any("cannot be fully isolated" in w for w in plan.warnings)


def test_thin_room_warns(PARAMS):
    keep = [(-28.6, -5), (28.6, -5), (28.6, 5), (-28.6, 5)]
    plan = build_plan_free(PARAMS, keep, big_square(), isolate_first=True)
    assert any("thinner than asked" in w for w in plan.warnings)


# ---- Task 3: fill cut back to the band -------------------------------------

from shapely.ops import unary_union


def laser_on_segments(plan):
    wps = plan.waypoints
    return [((tuple(wps[i - 1][:2]), tuple(wps[i][:2])), wps[i][3])
            for i in range(1, len(wps)) if wps[i][2]]


def fast_laser_on(plan):
    return [seg for seg, kind in laser_on_segments(plan) if kind == "fast"]


def phase(entry, keep, B=0.33 + 3 * 0.46 + 0.33):
    seg, kind = entry
    if kind != "safe":
        return "fill"
    mid = LineString(seg).interpolate(0.5, normalized=True)
    return "band" if mid.distance(Polygon(keep)) <= B else "outer"


def worst_overlap(plan, keep, B, r=0.33):
    footprint = unary_union([LineString(s).buffer(r) for s in fast_laser_on(plan)]).buffer(1e-6)
    t, best = 0.0, None
    for i in range(0, 400):
        t = i * 0.01
        ring = Polygon(keep).buffer(B - t, join_style=2, mitre_limit=10).exterior
        if not footprint.covers(ring):
            break
        best = t
    return best if best is not None else -1.0


@pytest.mark.parametrize("sides", [5, 6])
def test_fill_overlaps_band_by_at_least_drift(PARAMS, sides):
    keep = regular_polygon(sides, 5)
    plan = build_plan_free(PARAMS, keep, big_square(15), isolate_first=True)
    B = 0.33 + 3 * 0.46 + 0.33
    assert worst_overlap(plan, keep, B) >= 1.0


@pytest.mark.parametrize("sides", [5, 6])
@pytest.mark.parametrize("rot", [0.1, 0.37])
@pytest.mark.parametrize("half", [15.0, 15.17])
def test_fill_overlap_holds_across_rotations_and_sizes(PARAMS, sides, rot, half):
    keep = regular_polygon(sides, 5, rot)
    plan = build_plan_free(PARAMS, keep, big_square(half), isolate_first=True)
    assert worst_overlap(plan, keep, 0.33 + 3 * 0.46 + 0.33) >= 1.0


def test_fill_stays_outside_band_core(PARAMS):
    keep = regular_polygon(5, 5)
    plan = build_plan_free(PARAMS, keep, big_square(15), isolate_first=True)
    assert min(LineString(seg).distance(Polygon(keep)) for seg in fast_laser_on(plan)) >= 0.91 - 1e-6


def test_order_band_then_outer_scans_then_fill(PARAMS):
    p = dict(PARAMS, safe_layers_outer=1)
    plan = build_plan_free(p, square(10), big_square(15), isolate_first=True)
    kinds = [phase(e, square(10)) for e in laser_on_segments(plan)]
    assert kinds == sorted(kinds, key=["band", "outer", "fill"].index)


def test_inner_settings_are_ignored(PARAMS):
    plain = build_plan_free(PARAMS, square(10), big_square(), isolate_first=True)
    noisy = build_plan_free(dict(PARAMS, safe_layers_inner=3, safe_edge_gap_um=0.5),
                            square(10), big_square(), zigzag_safe_edge=True, isolate_first=True)
    assert noisy.waypoints == plain.waypoints


def test_negative_gap_is_ignored_with_isolate_first(PARAMS):
    plain = build_plan_free(PARAMS, square(10), big_square(), isolate_first=True)
    odd = build_plan_free(dict(PARAMS, safe_edge_gap_um=-0.2, safe_layers_inner=-1),
                          square(10), big_square(), isolate_first=True)
    assert odd.waypoints == plain.waypoints


import io

from design_file import read_design, write_design
from path_rectangle import build_plan_rectangle
from plan_types import Mode


def test_rotated_rectangle_cutout_forwards_isolate(PARAMS):
    p = dict(PARAMS, center_x=0, center_y=0, rect_w=10, rect_h=10, kerf_width=8, rotation_deg=30)
    plan = build_plan_rectangle(p, Mode.CUTOUT, isolate_first=True)
    first_on = next(i for i, wp in enumerate(plan.waypoints) if wp[2])
    assert plan.waypoints[first_on][3] == "safe"


def test_design_round_trip_carries_isolate_first():
    buf = io.StringIO()
    write_design(buf, {"work_mode": "FREE_FEATURE", "isolate_first": True,
                       "params": {"isolation_width_um": 2.5, "drift_allowance_um": 0.8}})
    d = read_design(buf.getvalue())
    assert d["isolate_first"] is True and d["params"]["isolation_width_um"] == 2.5


def test_old_design_without_new_keys_reads_as_off():
    d = read_design("work_mode=FREE_FEATURE\nzigzag_safe_edge=False\nbeam_size=0.66\n")
    assert d.get("isolate_first", False) is False and "isolation_width_um" not in d["params"]


def _tip_triangle(deg):
    half = 10 * math.tan(math.radians(deg / 2))
    return [(-half, 0), (half, 0), (0, 10)]


def test_sharp_tip_warns_and_is_legal(PARAMS):
    plan = build_plan_free(PARAMS, _tip_triangle(5), big_square(), isolate_first=True)
    assert any("corner sharper than about 11.5" in w for w in plan.warnings)
    plan = build_plan_free(PARAMS, _tip_triangle(15), big_square(), isolate_first=True)
    assert not any("corner sharper" in w for w in plan.warnings)


def test_rotated_rectangle_remove_ignores_isolate(PARAMS):
    p = dict(PARAMS, center_x=0, center_y=0, rect_w=10, rect_h=10, kerf_width=8, rotation_deg=30)
    on = build_plan_rectangle(p, Mode.REMOVE, isolate_first=True)
    off = build_plan_rectangle(p, Mode.REMOVE, isolate_first=False)
    assert on.waypoints == off.waypoints


def test_convex_overshoot_is_exactly_e_hexagon(PARAMS):
    keep = regular_polygon(6, 5)
    plan = build_plan_free(PARAMS, keep, big_square(), isolate_first=True)
    ring = ring0(plan, keep)
    pairs = matched(ring, mitre_edge_lengths(keep, 0.33))
    assert len(pairs) == 6
    for (a, b), lm in pairs:
        assert _dist(a, b) == pytest.approx(lm + 2 * 1.0, abs=1e-6)


def test_overshoot_edge_picks_piece_containing_edge():
    from shapely.geometry import box
    clip = box(0, -1, 4, 1).union(box(6, -1, 10, 1))
    a, b = (1.0, 0.0), (3.0, 0.0)
    # Extending by 5 would bridge the gap, but only the piece holding the edge is kept.
    p0, p1 = _overshoot_edge(a, b, 5.0, clip)
    assert p0[0] == pytest.approx(0.0) and p1[0] == pytest.approx(4.0)
    # Oriented a->b even when given right to left, in the second box.
    q0, q1 = _overshoot_edge((9.0, 0.0), (7.0, 0.0), 5.0, clip)
    assert q0[0] == pytest.approx(10.0) and q1[0] == pytest.approx(6.0)
    # Clip leaves only the edge: no overshoot survives.
    r0, r1 = _overshoot_edge(a, b, 1.0, box(1, -1, 3, 1))
    assert r0 == pytest.approx(a) and r1 == pytest.approx(b)
