# Isolate the kept area first — design

Date: 2026-12-02 · Branch: `jordan/isolate-first` · Status: approved by Jordan

## Why

Rhombohedral (ABC) graphene domains cut out with the free-shape planner sometimes
revert to Bernal (ABA) stacking at some point during the cut. The working
hypothesis is that laser heating drives domain-wall motion. Today the free-shape
plan keeps the domain mechanically and thermally attached to the surrounding
sheet for almost the whole cut: the raster fill sweeps past it on both sides,
line after line, and in-plane conduction through the graphene carries that heat
into the domain. When and where the reversion happens is not known, and checking
with Raman spectra partway through a cut is not possible, so the change is to the
cut path only.

The aim is to cut the domain free first, with as little exposure close to it as
possible, and only then clear the excess material.

## Goals

- An option for free shapes (and rotated rectangles, which use the same planner)
  that cuts a closed **isolation band** around the kept area before anything else.
- The band is thick enough that stage drift between cutting the band and cutting
  the fill cannot leave a strip of uncut material between them.
- The innermost ring of the band is the first laser-on cut in the plan, so the
  domain is detached as early as possible.

## Non-goals

- Axis-aligned rectangle cutouts. Their outward spiral already starts with the
  ring next to the kept rectangle.
- Pausing for, or integrating, Raman checks.
- Repeating the isolation loop as separate passes (the band's thickness replaces this).
- Ordering the fill by distance from the domain, and cutting a moat first then
  clearing inward (considered and rejected, below).

## Anti-goals

- Any extra laser exposure right against the domain beyond what the band needs:
  no fast-move staircase there (each fast move dwells ~0.15 s with the shutter
  open, `speed_analysis/README.md`), and the fill must not come back to the
  domain edge.
- Weakening the existing legality guarantee (`_assert_ops_legal`): no laser-on
  centreline may come closer to the kept shape than the clearance.

## Approaches considered

- **A. Isolation band of line-scan rings first, then the existing plan
  (chosen).** Reuses the inner-safe-layer offset rings, which are accurate at any
  angle and have no stage-corner dwells. Costs about 10 s per edge per ring.
- **B. Isolation loop as a fast staircase** (reuse `zigzag_safe_edge`). Faster
  for shapes with many edges, but puts a corner dwell every step right against
  the domain. Rejected.
- **C. Moat first, then clear inward.** Detaches the domain from the large sheet
  without the laser coming close at first, but the final cut at the domain edge
  then happens on a small island that cannot spread heat into the sheet. Rejected.

## Design

### Settings

| Key | Kind | Default | Meaning |
| --- | --- | --- | --- |
| `isolate_first` | switch (like `zigzag_safe_edge`) | off | Cut the isolation band before anything else. |
| `isolation_width_um` | parameter | 2.0 | Width of material the band ablates, measured outward from the inner edge of ring 0's footprint. |
| `drift_allowance_um` | parameter | 1.0 | How much stage drift the band tolerates. Two uses: how far the fill's footprint overlaps into the band, and how far each band line overshoots its corners (below). |

The 1 µm default comes from the README's "expect roughly 1 µm of offset".

The switch goes in `design_file.SWITCHES`. Both parameters go in
`run.PARAMETERS` and `gui_app.FREE_GEOMETRY_KEYS`, and like the other params they
are written to the design block and run log. A file without them reads back as
"off" with the defaults.

### Geometry

Let `c` = clearance (beam radius + margin), `r` = beam radius,
`s` = spacing (beam size − overlap).

- **Ring count:** `n = max(1, ceil((isolation_width_um − beam_size) / s) + 1)`,
  the fewest rings whose combined footprint `(n−1)·s + beam_size` is at least the
  requested width. With the defaults (0.66 µm spot, 0.46 µm pitch, 2 µm width)
  that is n = 4.
- **Ring k** (k = 0 … n−1) is the kept shape's boundary offset by `c + k·s`,
  exactly as inner safe layer k is today (`_offset_paths(geom.safe_poly, c + k·s, legal_clip, beam_size)`).
- **Band outer footprint edge:** `B = c + (n−1)·s + r` from the kept shape.
- **Fill:** its region is cut back from the kept shape by
  `B − drift_allowance_um − m` (row margin `m`, next bullet) instead of the
  current `c + inner_setback`. The `B − drift_allowance_um` part is already
  one beam radius further in than a plain `drift_allowance_um` overlap needs.
  The extra `r` makes up for the raster's ragged inner edge: along a slanted
  edge the fill lines end on the boundary only at each scan line, and
  `_emit_fill` pulls run ends back by up to `r` where rows join, so the
  footprint scallops inward between lines.
  Measured on a pentagon (10 µm kept, defaults): cut back by `B − d + r`, the
  worst-case overlap was only 0.73 µm for d = 1 µm; cut back by `B − d`, it was
  1.07 µm for that one placement.
- **Row margin (added during implementation):** the fill's scan rows are
  anchored to the bounds of the whole fill region, not to the band, so the row
  nearest a band edge can sit up to one pitch inside it. Cut back by `B − d`
  alone, a sweep of 80 placements (3–8 sided shapes, four rotations, four
  region sizes) found 48 below the promised overlap, worst 0.87 µm at d = 1.
  The fill is therefore cut back by `B − d − m` with `m = max(0, s − r)`
  (0.13 µm at the defaults). With it the same sweep found none below d, at
  d = 1 (worst 1.00 µm) and at d = 0.5 (worst 0.51 µm).
  The fill's closest centreline is then `c + (n−1)·s + r − d − m` from the
  kept shape (0.91 µm at the defaults), and its closest burn 0.58 µm, still
  outside the clearance.

### Corner overshoot (no gaps where line scans meet)

Each straight edge of a ring is one line scan. Without overshoot, consecutive
scans only touch end to end at the ring's corner, and their two end caps
(0.66 µm discs) stop overlapping if the stage drifts about 0.66 µm between
them. The weakest point is the ring's closing join, which is cut 40–60 s after
the ring's first scan. A second unknown is whether a WITec line scan burns all
the way to its endpoints; `speed_analysis/README.md` notes that the beam's
motion within a scan was never measured.

So every band line is extended past both of its corners by
`e = drift_allowance_um`, and neighbouring lines cross at each corner instead
of touching:

- For ring edge `Vi → Vi+1` with unit direction `u`, the scan runs from
  `Vi − e·u` to `Vi+1 + e·u`.
- The extended segment is clipped to the same region the ring is clipped to
  (`legal_clip`). The piece containing the original edge is kept. This trims the
  overshoot to zero wherever it would come too close to the kept shape, which
  happens at **concave** corners of the kept shape: there the extended line
  heads toward the kept shape's other edge. At **convex** corners the extension
  moves away from the kept shape and is kept whole. The clip also stops the
  outermost ring's overshoot from leaving the remove region.
- For a ring that came back as an open polyline (clipped where the kept shape
  meets the remove outline), interior corners get overshoot as above. The two
  free ends are only extended as far as the clip allows.
- Consecutive scans no longer share an endpoint, so a laser-off `TRAVEL`/`FAST`
  move goes from one scan's overshoot end to the next scan's overshoot start.
  Each scan is a `SAFE` op whose start is the preceding waypoint, which is how
  `hardware.cut` builds a line scan. A redundant `SetVideo` before that travel
  costs under 0.1 s (`speed_analysis/README.md`).
- With overshoot on every corner, the closing join is covered like any other.
  Ring start positions stay as `_order_paths` chooses them.

What it buys: at a convex corner, the join tolerates roughly an extra `e` of
drift on top of the 0.66 µm it has today (exactly `e` more at 90°, less at
shallower turns). It no longer matters whether the burn reaches a scan's exact
endpoint.

Known limits, accepted:
- **Concave corners** get no overshoot, so their joins keep today's ~0.66 µm
  tolerance.
- **Nearly straight corners** (an outline clicked as many short steps) gain
  little, because nearly parallel lines barely cross.

### Order of the plan when `isolate_first` is on

1. Band rings, innermost (ring 0) first, working outward, each cut as
   overshooting line scans (above). Rings within one layer are ordered for short
   travel as now (`_order_paths`), before the overshoot is applied. Ring 0's
   first scan is the first laser-on op of the plan.
2. Outer (remove-edge) line-scan layers, if `safe_layers_outer` ≠ 0, as now.
3. Raster fill, as now, over the reduced region.

When `isolate_first` is on, `safe_layers_inner`, `safe_edge_gap_um` and
`zigzag_safe_edge` are ignored: the band takes their place. The GUI disables
those three controls while the switch is ticked *(my call: disabling rather than
hiding keeps the layout stable)*.

### Validation (raised as `ValueError` from the planner, so any caller gets it)

- `isolation_width_um` must be ≥ the spot size (one ring minimum).
- `0 ≤ drift_allowance_um ≤ isolation_width_um − beam_size/2 − m`. This keeps
  the fill's centreline at least `c` from the kept shape: it needs
  `(n−1)·s + r ≥ d + m`, and the ring count guarantees `(n−1)·s + r ≥ width − r`.
  At the defaults the limit is 1.54 µm. Error: "Drift allowance must be between
  0 and {limit} µm (isolation width minus half the spot size and the fill row
  margin)."
- No kept shape drawn → error: "Isolate first needs an area to keep."

### Warnings (in `PlanResult.warnings`, shown in the status bar as now)

- If ring 0 does not come back as closed rings around every kept polygon (it was
  clipped because the kept shape touches or crosses the remove outline), warn
  that the domain cannot be fully isolated.
- If a deeper ring is clipped open or comes back empty (the band is wider than
  the room available), warn that the band is thinner than asked in places.
  A ring is clipped rather than emptied when it only runs out of room along part
  of its length, so "closed" (every path a closed ring) is the test, not
  "non-empty". It is also not "one ring per kept polygon": two kept triangles
  touching at a point share one band ring.

### Legality

`_assert_ops_legal` keeps its current `allow_safe = c`. The band rings sit at
`c + k·s ≥ c`, their overshoots are clipped to the legal region, and the fill
sits further out than ring 0. The existing check therefore covers the new path
unchanged, and still raises if an overshoot were ever mis-clipped.

### GUI

A checkbox "Isolate keep area first" in the fill frame, beside "Zigzag keep
edge first", with a tooltip explaining the order and the drift overlap. Two
entries, "Isolation width (µm)" and "Drift allowance (µm)", are active only when
it is ticked. The checkbox triggers re-planning like the existing switches
(`_on_fill_option_change`). The design block and run log record `isolate_first`
next to `zigzag_safe_edge` (`gui_app.py:742`, `:767`, `:2448`).

### Cost

One line scan (~9.6 s including setup) per kept-shape edge per ring, plus one
~0.15 s laser-off move between scans for the overshoot. Overshoot barely
lengthens a scan: about 0.01 s per extra µm. A six-edged domain with the default
4 rings adds 24 scans, about 4 minutes.

### Between rings

Neighbouring rings overlap by `beam_size − s` (0.2 µm at the defaults) along
straight edges. At a convex corner their spacing stretches by `1/sin(α)`, where
α is half the corner angle. Uncut material appears only when
`(s − r)/sin α > r`, i.e. corners sharper than about 46° at the defaults.
Measured with the planner's own offsets for a square, a hexagon, a 60° triangle
and a kite with a 45° tip, the only uncut material is a ~20 nm sliver at the
kite's tip, enclosed between two cut rings. That is not a bridge, so nothing is
added for it.

## Left to the builder

- Whether band rings get their own `PassType` (e.g. `ISOLATE`) for a distinct
  preview colour, or reuse `OUTLINE`.
- Test layout. The repo has no tests yet. Add pytest tests for the planner only
  (no GUI, no hardware), run with `uv run --with pytest pytest`, covering:
  ring 0 being the first laser-on op; the ring count; the worst-case fill-to-band overlap
  being at least the drift allowance, measured as the deepest offset of the
  band's outer edge that the fill footprint still covers all the way round
  (pentagon and hexagon, 10 µm, defaults); overshoot of exactly `e` past each convex
  corner (square, hexagon); zero overshoot at concave corners (an L-shaped kept
  area); the laser-off move between consecutive scans; adjacent scans crossing
  at convex corners; the validation errors; the touching-edge warning; and the
  legality check passing.
- README: a short paragraph under "Four ways to define a cut → Free shape".
