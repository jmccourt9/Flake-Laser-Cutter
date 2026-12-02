# Isolate the Kept Area First — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an "isolate keep area first" option to the free-shape planner. It cuts a closed band of overshooting line-scan rings around the kept area before anything else, then the existing outer line scans and raster fill, with the fill overlapping the band by the drift allowance.

**Architecture:** All planning logic goes in `path_free.py`, behind a new `isolate_first` keyword on `build_plan_free`. Band rings reuse `_offset_paths` / `_order_paths`, and each edge is extended by the drift allowance and clipped to the legal region. `path_rectangle.py` forwards the flag for rotated rectangles. The GUI, `run.py` defaults, `design_file.py` and the run log only carry the switch and the two new parameters.

**Tech Stack:** Python ≥3.10, shapely, numpy, tkinter; pytest (new, run through `uv run --with pytest`).

**Spec:** `docs/superpowers/specs/2026-12-02-isolate-first-design.md`

## Global Constraints

- New switch `isolate_first` (default off). New parameters `isolation_width_um` (default 2.0) and `drift_allowance_um` (default 1.0).
- Symbols: `c` = clearance (beam radius + margin), `r` = beam radius, `s` = beam_size − overlap, `e` = `drift_allowance_um`.
- Ring count: `n = max(1, ceil((isolation_width_um − beam_size) / s) + 1)`. Compute the ceil with a `1e-9` slack so an exact multiple does not round up.
- Ring k is `_offset_paths(geom.safe_poly, c + k·s, legal_clip, beam_size)`, for k = 0 … n−1.
- Band outer footprint edge: `B = c + (n−1)·s + r`. The fill region is cut back from the kept shape by `B − e − m`, with row margin `m = max(0, s − r)` (ruling R5; not `B − e + r`).
- Each band edge `Vi → Vi+1` is scanned from `Vi − e·u` to `Vi+1 + e·u`, clipped to `legal_clip`, keeping the piece that contains the original edge.
- With `isolate_first`, `safe_layers_inner`, `safe_edge_gap_um` and `zigzag_safe_edge` are ignored.
- Validation (`ValueError`): no kept shape → `"Isolate first needs an area to keep."`; `isolation_width_um < beam_size` → `f"Isolation width must be at least the spot size ({beam_size:.3g} µm)."`; drift allowance not in `[0, isolation_width_um − beam_size/2 − m]` → `f"Drift allowance must be between 0 and {limit:.3g} µm (isolation width minus half the spot size and the fill row margin)."`
- Warnings (exact copy): ring 0 not closed around every kept polygon → `"The area to keep touches the edge of the area to remove, so it cannot be fully isolated: the isolation band is open there."`; some ring k ≥ 1 is clipped open or missing → `f"The isolation band is thinner than asked in places: only {m} of {n} rings close all the way round."` (m = number of rings whose every path is closed). A ring counts as closed when it is non-empty and every path in it has `_dist(p[0], p[-1]) < 1e-12`. Clipping is the only thing that opens one.
- `_assert_ops_legal(ops, geom, allow_safe, allow_remove)` must still run on every plan; when `isolate_first` is on, `allow_safe = c`.
- Band ops use the existing `PassType.OUTLINE` with `cut_type = SAFE`. No new PassType.
- Any `.venv` created under `~/Documents` is Dropbox-ignored right after it is created: `xattr -w com.dropbox.ignored 1 .venv; xattr -w 'com.apple.fileprovider.ignore#P' 1 .venv`.

## Review Focus

- **"Cut in reverse order" ticked with isolate-first on:** `reverse_plan` would cut the band last, defeating the feature. The user should see a warning in the status bar. (Task 4, manual check.)
- **Kept shape touching or crossing the remove outline:** the plan must still be legal and must carry the "cannot be fully isolated" warning. (Task 2 test.)
- **Kept outline that crosses itself and is repaired into two polygons:** the band around them is closed (one ring may enclose both), with no isolation warning. (Task 2 test.)
- **Kept shape so close to the remove edge that not all rings fit:** the "thinner than asked" warning, and the plan still legal. (Task 2 test.)
- **A design file or run log saved before this feature:** reads back with isolate off and the defaults, with no error. (Task 4 test.)

---

### Task 1: Test harness, ring count and validation

**Files:**
- Create: `tests/conftest.py`, `tests/test_isolate_first.py`
- Modify: `path_free.py` (new helper and `build_plan_free` signature, around `:719-737`)

**Interfaces:**
- Produces: `isolation_ring_count(width: float, beam_size: float, spacing: float) -> int` in `path_free.py`.
- Produces: `build_plan_free(params, safe_poly_pts, remove_poly_pts, vertical_fill=False, zigzag_safe_edge=False, isolate_first=False) -> PlanResult`. When `isolate_first` is true, it reads `params["isolation_width_um"]` and `params["drift_allowance_um"]`.
- Produces (tests): `PARAMS` dict fixture in `tests/conftest.py`, a copy of `run.PARAMETERS` plus `isolation_width_um=2.0` and `drift_allowance_um=1.0` (import `run` is unsafe: it imports tkinter GUI code, so copy the planner-relevant keys literally: `beam_size=0.66, overlap=0.20, beam_margin_um=0, safe_layers_outer=0, safe_layers_inner=0, safe_edge_gap_um=0.0`). Shape helpers `square(side)`, `regular_polygon(n_sides, radius, rotation_rad=pi/2)`, `L_SHAPE = [(0,0),(10,0),(10,4),(4,4),(4,10),(0,10)]`, and `big_square(half=30)` for the remove outline. `conftest.py` inserts the repo root into `sys.path`.

- [ ] **Step 1: Create the environment.** From the worktree root run `uv sync`, then immediately `xattr -w com.dropbox.ignored 1 .venv; xattr -w 'com.apple.fileprovider.ignore#P' 1 .venv`. Check: `xattr -l .venv` lists both attributes.

- [ ] **Step 2: Write the failing tests**

```python
from path_free import isolation_ring_count, build_plan_free

def test_ring_count_defaults():
    assert isolation_ring_count(2.0, 0.66, 0.46) == 4

def test_ring_count_minimum_is_one():
    assert isolation_ring_count(0.66, 0.66, 0.46) == 1

def test_ring_count_exact_multiple_does_not_round_up():
    assert isolation_ring_count(0.66 + 2 * 0.46, 0.66, 0.46) == 3

@pytest.mark.parametrize("keep, width, drift, message", [
    ([], 2.0, 1.0, "Isolate first needs an area to keep."),
    (square(10), 0.5, 0.0, "Isolation width must be at least the spot size (0.66 µm)."),
    (square(10), 2.0, -0.1, "Drift allowance must be between 0 and 1.67 µm"),
    (square(10), 2.0, 1.7, "Drift allowance must be between 0 and 1.67 µm"),
])
def test_isolate_validation(PARAMS, keep, width, drift, message):
    p = dict(PARAMS, isolation_width_um=width, drift_allowance_um=drift)
    with pytest.raises(ValueError, match=re.escape(message)):
        build_plan_free(p, keep, big_square(), isolate_first=True)

def test_drift_at_limit_is_accepted(PARAMS):
    p = dict(PARAMS, drift_allowance_um=2.0 - 0.33)
    build_plan_free(p, square(10), big_square(), isolate_first=True)

def test_isolate_off_is_unchanged(PARAMS):
    before = build_plan_free(PARAMS, square(10), big_square())
    assert build_plan_free(PARAMS, square(10), big_square(), isolate_first=False).waypoints == before.waypoints
```

- [ ] **Step 3: Run:** `uv run --with pytest pytest tests/test_isolate_first.py -v`. Expected: FAIL with ImportError on `isolation_ring_count`.

- [ ] **Step 4: Implement `isolation_ring_count` and the validation.** Add the `isolate_first` keyword to `build_plan_free`. Validation runs before any geometry work except `prepare_free_geometry`, and raises with the exact messages in Global Constraints. "No kept shape" means `geom.safe_poly.is_empty`. Behaviour when on is otherwise unchanged for now.

- [ ] **Step 5: Run the same command.** Expected: all PASS.

- [ ] **Step 6: Commit** `tests/ path_free.py` with message `Isolate first: ring count, validation and test harness`.

---

### Task 2: The isolation band with corner overshoot

**Files:**
- Modify: `path_free.py` (new helpers after `_emit_outline`, `:397-407`; band emission inside `build_plan_free`)
- Test: `tests/test_isolate_first.py`

**Interfaces:**
- Consumes: `isolation_ring_count`, `build_plan_free(..., isolate_first=True)` from Task 1.
- Produces: `_overshoot_edge(a: Point, b: Point, e: float, clip) -> Optional[Tuple[Point, Point]]` returns the clipped extended segment oriented a→b, or None if clipping leaves nothing.
- Produces: `_emit_band(rings: List[List[Point]], ops: List[SegmentOp], cursor: Optional[Point], e: float, clip) -> Optional[Point]` emits, per edge, a laser-off `TRAVEL`/`FAST` op to the scan start when the cursor is elsewhere, then one `SegmentOp(p0, p1, True, PassType.OUTLINE, SAFE)`.

`_overshoot_edge` algorithm: `u = (b − a)/|b − a|`; `ext = LineString([a − e·u, b + e·u]).intersection(clip)`. Of the resulting line pieces, keep the one that contains (within `_TOL`) the midpoint of `a`–`b`. Take its two end coordinates and orient them so `(p1 − p0)·u > 0`.

Band placement in `build_plan_free` when `isolate_first`: emit ring k = 0 … n−1 **before** the outer-layer loop. For each k: `paths = _offset_paths(geom.safe_poly, c + k*s, legal_clip, beam_size)`; stop at the first empty `paths`; `cursor = _emit_band(_order_paths(paths, cursor), ops, cursor, e, legal_clip)`. Then the existing loop runs only for `(geom.remove_poly, outer_layers, -1.0)`. Warnings: use the closure rule in Global Constraints. Ring 0 not closed gives the "cannot be fully isolated" warning; any ring k ≥ 1 not closed (or missing because `paths` came back empty) gives the "thinner than asked" warning. Do not compare against the number of kept polygons: two kept triangles touching at a point share one band ring.

- [ ] **Step 1: Write the failing tests.** Helpers in the test file: `scans(plan)` returns the list of `(start, end)` for waypoints with `cut_type == "safe"`, using the previous waypoint as start. `ring0(plan, keep)` returns the scans whose midpoint is within `c + s/2` of `Polygon(keep)`.

```python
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
    mitre = mitre_edge_lengths(L_SHAPE, 0.33)  # edge lengths of Polygon(L).buffer(0.33, join_style=2, mitre_limit=10)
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
    assert seg(safe_idx[5]).intersects(seg(safe_idx[0]))   # the closing join crosses too

def test_keep_touching_remove_edge_warns_and_is_legal(PARAMS):
    keep = [(25, -5), (35, -5), (35, 5), (25, 5)]          # crosses the x = 30 remove edge
    plan = build_plan_free(PARAMS, keep, big_square(), isolate_first=True)
    assert any("cannot be fully isolated" in w for w in plan.warnings)

def test_repaired_bow_tie_gets_two_closed_bands(PARAMS):
    bow = [(-6, -4), (6, 4), (6, -4), (-6, 4)]
    plan = build_plan_free(PARAMS, bow, big_square(), isolate_first=True)
    assert not any("cannot be fully isolated" in w for w in plan.warnings)

def test_thin_room_warns(PARAMS):
    keep = [(-28.6, -5), (28.6, -5), (28.6, 5), (-28.6, 5)]   # 1.4 um from the remove edge
    plan = build_plan_free(PARAMS, keep, big_square(), isolate_first=True)
    assert any("thinner than asked" in w for w in plan.warnings)
```

`mitre_edge_lengths` and `matched` are test helpers. `matched` pairs each scan with the mitre edge it is collinear with (same direction, perpendicular offset < 1e-6).

- [ ] **Step 2: Run:** `uv run --with pytest pytest tests/test_isolate_first.py -v`. Expected: the new tests FAIL; the first scan is not ring 0, or the scan counts and lengths are wrong.

- [ ] **Step 3: Implement `_overshoot_edge`, `_emit_band` and the band placement and warnings** as specified above.

- [ ] **Step 4: Run the same command.** Expected: all PASS. Legality is covered because `build_plan_free` raises from `_assert_ops_legal` on any violation.

- [ ] **Step 5: Commit** with message `Isolate first: overshooting line-scan band cut before everything else`.

---

### Task 3: Fill cut back to the band, and ignored settings

**Files:**
- Modify: `path_free.py` (`build_plan_free`, `:742-790`)
- Test: `tests/test_isolate_first.py`

**Interfaces:**
- Consumes: Task 2's band emission.
- Produces: no new names. When `isolate_first` is on, `build_plan_free` sets `inner_layers = 0`, `safe_edge_gap = 0`, `zigzag = False` and `allow_safe = c`, and builds `fill_region = remove.buffer(-(c + outer_setback)) − safe.buffer(B − e)` (both mitred).

- [ ] **Step 1: Write the failing tests**

```python
def worst_overlap(plan, keep, B):
    """Deepest t such that the fill footprint covers the offset curve at B − t all round."""
    # fill footprint = union of laser-on FAST segments buffered by r; scan t from 0 in 0.01 steps

@pytest.mark.parametrize("sides", [5, 6])
def test_fill_overlaps_band_by_at_least_drift(PARAMS, sides):
    keep = regular_polygon(sides, 5)
    plan = build_plan_free(PARAMS, keep, big_square(15), isolate_first=True)
    B = 0.33 + 3 * 0.46 + 0.33
    assert worst_overlap(plan, keep, B) >= 1.0

def test_fill_stays_outside_band_core(PARAMS):
    keep = regular_polygon(5, 5)
    plan = build_plan_free(PARAMS, keep, big_square(15), isolate_first=True)
    # Fill centrelines sit at least B − e = 0.33 + 3·0.46 + 0.33 − 1.0 = 1.04 µm from the kept shape.
    assert min(LineString(seg).distance(Polygon(keep)) for seg in fast_laser_on(plan)) >= 1.04 - 1e-6

def test_order_band_then_outer_scans_then_fill(PARAMS):
    p = dict(PARAMS, safe_layers_outer=1)
    plan = build_plan_free(p, square(10), big_square(15), isolate_first=True)
    kinds = [phase(seg, square(10)) for seg in laser_on_segments(plan)]   # "band" | "outer" | "fill"
    assert kinds == sorted(kinds, key=["band", "outer", "fill"].index)

def test_inner_settings_are_ignored(PARAMS):
    plain = build_plan_free(PARAMS, square(10), big_square(), isolate_first=True)
    noisy = build_plan_free(dict(PARAMS, safe_layers_inner=3, safe_edge_gap_um=0.5),
                            square(10), big_square(), zigzag_safe_edge=True, isolate_first=True)
    assert noisy.waypoints == plain.waypoints
```

`phase` classifies a SAFE segment as `"band"` if its midpoint is within `B` of the kept shape, otherwise `"outer"`; FAST laser-on segments are `"fill"`.

- [ ] **Step 2: Run** the test file. Expected: `test_fill_stays_outside_band_core` FAILS, because the fill still runs up to 0.33 µm from the kept shape. `test_inner_settings_are_ignored` also FAILS. The overlap test may already pass at this stage, since the fill covers the whole band; it guards the cut-back made in Step 3.

- [ ] **Step 3: Implement** the setting overrides, `allow_safe = c`, and the `B − e` fill cut-back.

- [ ] **Step 4: Run the whole file.** Expected: all PASS.

- [ ] **Step 5: Commit** with message `Isolate first: fill overlaps the band by the drift allowance`.

---

### Task 4: Settings, rectangles, design file, run log, GUI and README

**Files:**
- Modify: `path_rectangle.py:122-137`, `run.py` (PARAMETERS), `design_file.py:18`, `gui_app.py` (`FREE_GEOMETRY_KEYS` `:139`, fill frame `:552-588`, `_design` `:736`, `_apply_design` `:766`, free plan call `:1076`, rectangle plan call `:1497`, run log `:2448`, status after planning), `README.md` (Free shape section)
- Test: `tests/test_isolate_first.py`

**Interfaces:**
- Consumes: `build_plan_free(..., isolate_first=...)`.
- Produces: `build_plan_rectangle(params, mode, vertical_fill=False, zigzag_safe_edge=False, isolate_first=False)`, which forwards to `build_plan_free` only when rotated, and ignores the flag for axis-aligned spirals. `design_file.SWITCHES = ("fill_vertical", "zigzag_safe_edge", "isolate_first")`. `self.isolate_var: tk.BooleanVar` in the GUI.

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2: Run** the test file. Expected: the first test FAILS with an unexpected keyword argument `isolate_first`; the second FAILS because `isolate_first` is not read back.

- [ ] **Step 3: Implement the plumbing.**
  - `run.PARAMETERS`: add `"isolation_width_um": 2.0` and `"drift_allowance_um": 1.0` under the line-scan block, each with a one-line comment.
  - `FREE_GEOMETRY_KEYS`: add both keys.
  - Fill frame: checkbox "Isolate keep area first" at row 8, column 0, with command `self._on_isolate_toggle`. Entries "Isolation width (µm)" at row 9 and "Drift allowance (µm)" at row 10.
  - `_on_isolate_toggle`: set the two new entries to `state="normal"` when ticked and `"disabled"` otherwise, and the inverse for the `safe_layers_inner` and `safe_edge_gap_um` entries and `chk_zigzag`. Then call `_on_fill_option_change()`. Also call it at the end of `_apply_design` so a loaded design shows the right state. `_add_entry` returns `(label, entry)`, so keep references to the entries.
  - Tooltip on the checkbox: "Cuts a band of line scans around the shape you are keeping before anything else, so it is cut free from the surrounding flake first. Each scan runs past its corners by the drift allowance, and the fill overlaps the band by the same amount. Replaces line scans on the keep edge, the extra gap and the zigzag while ticked."
  - Pass `isolate_first=bool(self.isolate_var.get())` at both planner calls, add it to `_design()`, restore it in `_apply_design`, and write `isolate_first=...` in the run log after `zigzag_safe_edge`.
  - Reverse-order warning: whenever a plan's status is set while `isolate_var` and `reverse_var` are both ticked, append `"Cut in reverse order is on, so the isolation band will be cut last."` to the warnings passed to `_set_status`. That covers after planning (`:1079`), after `_on_reverse_toggle` and in rectangle mode.
  - README: one paragraph under "Four ways to define a cut → Free shape" describing the option, its two settings, and that it replaces keep-edge line scans, the gap and the zigzag.

- [ ] **Step 4: Run the test file.** Expected: all PASS. Then run the import smoke test `uv run python -c "import gui_app, path_rectangle, design_file"`, which should print nothing and exit 0.

- [ ] **Step 5: Manual GUI check.** Run `uv run run.py`. Draw a pentagon to keep inside a square to remove, tick "Isolate keep area first", and plan. The preview should show four blue rings crossing at the corners before the red fill, with the inner keep-edge entries greyed out. Tick "Cut in reverse order": the status bar should show the reverse-order warning. Save waypoints, then import the file: the checkbox and both values should come back.

- [ ] **Step 6: Commit** with message `Isolate first: GUI, defaults, design file, run log and README`.
