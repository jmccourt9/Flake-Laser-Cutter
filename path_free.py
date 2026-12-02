"""Free-feature path planning.

Given a REMOVE polygon and an optional SAFE polygon to protect:

  legal   = (REMOVE - SAFE) eroded by the beam radius. Every laser-on centreline
            lies inside it, which is what keeps the beam FOOTPRINT off the
            protected material and inside the remove region.
  outline = offset rings along the REMOVE and SAFE edges, cut with line scans
            (any angle, accurate, slow). Layer 0 lies on the legal boundary and
            each further layer is one line spacing deeper. A ring that runs into
            the other edge's exclusion zone stops there.
  fill    = axis-aligned scan lines over whatever the outline layers left, cut
            with fast moves. The laser stays on between scan lines wherever an
            axis-aligned path inside the region exists, even when that re-cuts:
            a shutter operation costs more instrument time than re-cutting
            material that is being ablated away anyway.

All offsets are mitre-joined, so a straight drawn edge stays a straight cut.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from geometry import Point, _dist
from plan_types import (
    FAST, SAFE, PassType, PlanResult, SegmentOp, build_plan,
)

try:
    from shapely.geometry import Polygon, LineString
    from shapely.geometry import Point as _SPoint
    from shapely.geometry.polygon import orient
    from shapely.ops import unary_union, polygonize
    from shapely.prepared import prep
    SHAPELY_AVAILABLE = True
except Exception:
    SHAPELY_AVAILABLE = False

# One offset vertex per drawn corner, so a drawn triangle offsets to a triangle.
# At mitre_limit 10 only a corner sharper than 11.5 degrees is bevelled, and each
# bevel is a sliver edge costing a whole line scan. Mitring only errs outward, so
# the clearance is still exactly the offset either way.
_MITRE = dict(join_style=2, mitre_limit=10.0)

# Slack, um, for an offset meant to land exactly on the clearance boundary.
# Clipping a ring that lies exactly on the legal boundary is unreliable, so the
# clip region is inflated by this and the audit allows the same amount back.
_TOL = 1e-6

# How far under the floor (um) a laser-on move may measure before it counts as too
# short. A move meant to be exactly one pitch or one grid step lands a few ULP
# under it, and without this slack the planner drops the laser rather than make it.
_LEN_TOL = 1e-9

# Scan lines clipped per band in _scan_runs. One probe against the whole region
# costs O(vertices) and the safe-edge staircase makes that thousands, so the region
# is clipped to a band once and that band's probes run against the simpler piece.
_BAND = 64


# ----------------------------------------------------------------------
# Geometry preparation -- built exactly once per plan
# ----------------------------------------------------------------------

@dataclass
class FreeGeometry:
    safe_poly: "Polygon"
    remove_poly: "Polygon"
    cut_region: "Polygon"
    legal: "Polygon"       # centreline region: cut_region eroded by the beam radius
    clearance: float       # beam radius + margin, um
    warnings: List[str] = field(default_factory=list)


def _clean_polygon(pts: List[Point]) -> Tuple["Polygon", bool]:
    """Raw click-list -> valid polygon, plus whether it had to be repaired. A
    self-intersecting outline gets reinterpreted -- a bow-tie becomes two
    triangles -- so the caller has to be able to say so."""
    if not pts or len(pts) < 3:
        return Polygon(), False

    poly = Polygon(pts)
    if poly.is_valid:
        return poly.buffer(0), False

    try:
        from shapely.validation import make_valid
        union_poly = unary_union(_geom_polygons(make_valid(poly))).buffer(0)
        if not union_poly.is_empty:
            return union_poly, True
    except ImportError:
        pass

    merged_lines = unary_union(LineString(pts + [pts[0]]))
    return unary_union(list(polygonize(merged_lines))).buffer(0), True


def prepare_free_geometry(safe_pts: List[Point], remove_pts: List[Point],
                          beam_size: float, beam_margin: float = 0.0) -> FreeGeometry:
    """Clean the drawn polygons and erode the cut region by the beam radius."""
    if not SHAPELY_AVAILABLE:
        raise RuntimeError("Free shapes need shapely. Install it with:  pip install shapely")
    if len(remove_pts) < 3:
        raise ValueError("Draw the area to remove first.")
    if beam_size <= 0:
        raise ValueError("Spot size must be greater than 0.")

    warnings: List[str] = []

    remove_poly, remove_repaired = _clean_polygon(remove_pts)
    if remove_poly.is_empty or not remove_poly.is_valid:
        raise ValueError("The area to remove is not a valid shape.")
    if remove_repaired:
        warnings.append("The area to remove crossed itself and was repaired -- check the preview.")

    safe_poly, safe_repaired = _clean_polygon(safe_pts)
    if safe_repaired:
        warnings.append("The area to keep crossed itself and was repaired -- check the preview.")

    cut_region = remove_poly.difference(safe_poly).buffer(0)
    if cut_region.is_empty:
        raise ValueError("The area to keep covers all of the area to remove, so there is nothing to cut.")

    # The whole point: a centreline this far inside the cut region puts the
    # beam edge exactly on the boundary, never across it.
    clearance = beam_size / 2.0 + beam_margin
    legal = cut_region.buffer(-clearance, **_MITRE).buffer(0)
    if legal.is_empty:
        raise ValueError(
            f"Nothing can be cut: the area is everywhere narrower than the "
            f"{2 * clearance:.2f} um the spot needs to stay clear of what you are keeping."
        )

    return FreeGeometry(safe_poly=safe_poly, remove_poly=remove_poly,
                        cut_region=cut_region, legal=legal,
                        clearance=clearance, warnings=warnings)


# ----------------------------------------------------------------------
# Shapely -> plain-Python extraction helpers
# ----------------------------------------------------------------------

def _geom_polygons(geom) -> List["Polygon"]:
    if geom.is_empty:
        return []
    gt = geom.geom_type
    if gt == "Polygon":
        return [geom]
    if gt in ("MultiPolygon", "GeometryCollection"):
        out = []
        for g in geom.geoms:
            out.extend(_geom_polygons(g))
        return out
    return []


def _polylines_from_geom(geom) -> List[List[Point]]:
    """Every line inside a geometry, keeping all vertices."""
    out: List[List[Point]] = []
    if geom.is_empty:
        return out
    gt = geom.geom_type
    if gt in ("LineString", "LinearRing"):
        coords = [(float(x), float(y)) for x, y in geom.coords]
        if len(coords) >= 2:
            out.append(coords)
    elif gt == "Polygon":
        out.extend(_polylines_from_geom(geom.boundary))
    elif gt in ("MultiLineString", "MultiPolygon", "GeometryCollection"):
        for g in geom.geoms:
            out.extend(_polylines_from_geom(g))
    # Points (tangential intersections) are dropped: nothing to cut along a
    # zero-length contact.
    return out


# ----------------------------------------------------------------------
# Outline pass -- offset rings along the edges, cut with line scans
# ----------------------------------------------------------------------

def _rotate_ring_to_nearest(ring: List[Point], cursor: Optional[Point]) -> List[Point]:
    """Start a closed ring at whichever vertex is nearest the cursor, so the
    approach travel is as short as possible."""
    if cursor is None or len(ring) < 3:
        return ring
    body = ring[:-1] if _dist(ring[0], ring[-1]) < 1e-12 else ring[:]
    k = min(range(len(body)), key=lambda i: _dist(cursor, body[i]))
    rotated = body[k:] + body[:k]
    return rotated + [rotated[0]]


def _trim_stubs(line: List[Point], min_len: float) -> List[Point]:
    """Drop sub-spot segments from the ends of a clipped outline path. A line scan
    takes the same time whatever its length, so a stub of a few tens of
    nanometres gets a whole edge's dose over a fraction of the distance -- a burn
    pit at the crossing."""
    if _dist(line[0], line[-1]) < 1e-9:
        return line             # a closed ring has no ends to trim
    while len(line) > 2 and _dist(line[0], line[1]) < min_len:
        line = line[1:]
    while len(line) > 2 and _dist(line[-2], line[-1]) < min_len:
        line = line[:-1]
    return line


def _offset_paths(poly, d: float, keep, min_len: float) -> List[List[Point]]:
    """The boundary of `poly` offset by `d`, clipped to `keep`. An offset of
    +-clearance lands exactly on the legal boundary; a larger magnitude is one
    layer deeper. A ring that is already legal is emitted whole, keeping one line
    scan per drawn corner; one that runs into the other edge's exclusion zone is
    clipped there and comes back as open polylines."""
    if poly.is_empty:
        return []
    ring = poly.buffer(d, **_MITRE)
    if ring.is_empty:
        return []
    edge = ring.boundary
    lines = _polylines_from_geom(edge if keep.covers(edge) else edge.intersection(keep))
    out = [_trim_stubs(line, min_len) for line in lines if len(line) >= 2]
    return [line for line in out if LineString(line).length >= min_len]


def _order_paths(paths: List[List[Point]], cursor: Optional[Point]) -> List[List[Point]]:
    """Nearest-first, to keep the approach travel short. A closed ring is rotated
    to start at the vertex nearest the cursor; an open polyline is reversed if
    its far end is the nearer one."""
    ordered: List[List[Point]] = []
    remaining = list(paths)
    cur = cursor
    while remaining:
        if cur is None:
            pick = 0
        else:
            pick = min(range(len(remaining)),
                       key=lambda i: min(_dist(cur, p) for p in remaining[i]))
        path = remaining.pop(pick)
        if _dist(path[0], path[-1]) < 1e-12:
            path = _rotate_ring_to_nearest(path, cur)
        elif cur is not None and _dist(cur, path[-1]) < _dist(cur, path[0]):
            path = path[::-1]
        ordered.append(path)
        cur = path[-1]
    return ordered


# ----------------------------------------------------------------------
# Fill pass -- axis-aligned scan lines, greedily chained
# ----------------------------------------------------------------------

def _scan_positions(region, spacing: float, vertical: bool) -> List[float]:
    """The scan-line coordinates for a region. Both extreme lines land exactly on
    the bounds, so nothing is left uncut at the far edge, and the pitch only ever
    comes out at or below `spacing`. A region thinner than one step gets a single
    line through its middle.

    The safe-edge loop is built on these same coordinates, so its treads sit on
    the fill lines and every riser is exactly one pitch."""
    minx, miny, maxx, maxy = region.bounds
    lo, hi = (minx, maxx) if vertical else (miny, maxy)
    steps = int(np.ceil((hi - lo) / spacing)) if hi - lo > 1e-12 else 0
    if not steps:
        return [0.5 * (lo + hi)]
    return [float(v) for v in np.linspace(lo, hi, steps + 1)]


def _scan_runs(region, positions: List[float], vertical: bool, min_run: float):
    """Runs of material along each scan line, ordered along the line.

    One entry per scan line, each a list of (u_start, u_end, point_start,
    point_end) where u is the coordinate along the line. Endpoints are snapped to
    the exact scan-line coordinate so the cut is axis-aligned to the bit.

    `min_run` is the shortest move worth commanding, and is not the beam size: on
    a band only a little wider than the spot every run is shorter than one, so
    that floor would drop them all and leave the band uncut.

    The region is clipped to a band of _BAND scan lines at a time, because every
    probe otherwise pays for the whole outline and the safe-edge staircase makes
    that thousands of vertices.
    """
    minx, miny, maxx, maxy = region.bounds

    lines = []
    for start in range(0, len(positions), _BAND):
        chunk = [float(v) for v in positions[start:start + _BAND]]
        lo, hi = chunk[0] - _TOL, chunk[-1] + _TOL
        band = (Polygon([(lo, miny - 2.0), (hi, miny - 2.0), (hi, maxy + 2.0), (lo, maxy + 2.0)])
                if vertical else
                Polygon([(minx - 2.0, lo), (maxx + 2.0, lo), (maxx + 2.0, hi), (minx - 2.0, hi)]))
        near = region.intersection(band)

        for v in chunk:
            if vertical:
                probe = LineString([(v, miny - 1.0), (v, maxy + 1.0)])
            else:
                probe = LineString([(minx - 1.0, v), (maxx + 1.0, v)])

            row = []
            for coords in _polylines_from_geom(near.intersection(probe)):
                p0, p1 = coords[0], coords[-1]
                if vertical:
                    p0, p1 = (v, p0[1]), (v, p1[1])
                    u0, u1 = p0[1], p1[1]
                else:
                    p0, p1 = (p0[0], v), (p1[0], v)
                    u0, u1 = p0[0], p1[0]
                if u0 > u1:
                    p0, p1, u0, u1 = p1, p0, u1, u0
                if u1 - u0 < min_run - _LEN_TOL:
                    continue
                row.append((u0, u1, p0, p1))
            row.sort(key=lambda r: r[0])
            lines.append(row)

    return lines


def _chain_runs(lines, cursor: Optional[Point], vertical: bool) -> List[Tuple[Point, Point]]:
    """Order the runs so the laser stays down for as long as possible.

    Walk from one scan line to the next while some unvisited run overlaps the
    current one along the line; when none does, close the chain and jump to the
    nearest unvisited run. For a region with a protected island in it this sweeps
    one side, carries on over the top and comes back down the other -- one
    interruption, found rather than hard-coded, and it stays correct for
    off-centre islands, several islands and concave outlines.
    """
    across = 0 if vertical else 1   # the coordinate that separates the scan lines
    visited = [[False] * len(row) for row in lines]
    unvisited = [len(row) for row in lines]
    remaining = sum(len(row) for row in lines)
    out: List[Tuple[Point, Point]] = []
    cur = cursor

    while remaining > 0:
        seed = None
        best_d = None
        for i, row in enumerate(lines):
            if not unvisited[i]:
                continue
            # Every run on this scan line is at least this far off, so once that
            # reaches the best distance so far the line cannot win. `>=` keeps the
            # first run found on a tie.
            if (best_d is not None
                    and abs(row[0][2][across] - cur[across]) >= best_d):
                continue
            for j, (_u0, _u1, p0, p1) in enumerate(row):
                if visited[i][j]:
                    continue
                if cur is None:
                    seed = (i, j)
                    break
                d = min(_dist(cur, p0), _dist(cur, p1))
                if best_d is None or d < best_d:
                    best_d, seed = d, (i, j)
            if seed is not None and cur is None:
                break
        if seed is None:
            break

        i, j = seed
        while True:
            visited[i][j] = True
            unvisited[i] -= 1
            remaining -= 1
            u0, u1, p0, p1 = lines[i][j]

            if cur is not None and _dist(cur, p1) < _dist(cur, p0):
                entry, exit_ = p1, p0
            else:
                entry, exit_ = p0, p1
            out.append((entry, exit_))
            cur = exit_

            nxt, nxt_d = None, None
            if i + 1 < len(lines):
                for jj, (v0, v1, q0, q1) in enumerate(lines[i + 1]):
                    if visited[i + 1][jj]:
                        continue
                    if min(u1, v1) < max(u0, v0) - 1e-9:   # no overlap along the line
                        continue
                    d = min(_dist(cur, q0), _dist(cur, q1))
                    if nxt_d is None or d < nxt_d:
                        nxt_d, nxt = d, jj
            if nxt is None:
                break
            i, j = i + 1, nxt

    return out


# ----------------------------------------------------------------------
# Plan assembly
# ----------------------------------------------------------------------

def _emit_outline(rings: List[List[Point]], ops: List[SegmentOp],
                  cursor: Optional[Point]) -> Optional[Point]:
    for ring in rings:
        if cursor is None:
            cursor = ring[0]
        if _dist(cursor, ring[0]) > 1e-10:
            ops.append(SegmentOp(cursor, ring[0], False, PassType.TRAVEL, FAST))
        for i in range(1, len(ring)):
            ops.append(SegmentOp(ring[i - 1], ring[i], True, PassType.OUTLINE, SAFE))
        cursor = ring[-1]
    return cursor


def _has_sharp_convex_corner(shape, limit_deg: float) -> bool:
    """True if any convex vertex of the polygon(s) has an interior angle below
    `limit_deg`."""
    for poly in getattr(shape, "geoms", [shape]):
        if poly.geom_type != "Polygon" or poly.is_empty:
            continue
        pts = list(orient(poly).exterior.coords)[:-1]
        n = len(pts)
        for i in range(n):
            p, q, nx = pts[i - 1], pts[i], pts[(i + 1) % n]
            u = (p[0] - q[0], p[1] - q[1])
            v = (nx[0] - q[0], nx[1] - q[1])
            cross = v[0] * u[1] - v[1] * u[0]   # > 0 for a convex vertex of a CCW ring
            if cross <= 0:
                continue
            ang = math.degrees(math.atan2(cross, u[0] * v[0] + u[1] * v[1]))
            if ang < limit_deg:
                return True
    return False


def _overshoot_edge(a: Point, b: Point, e: float, clip) -> Optional[Tuple[Point, Point]]:
    """The line scan for band edge a->b: the edge extended `e` past both ends so
    that drift cannot open a gap where two scans meet, then clipped to `clip`.
    At a convex corner the extension lies in the legal region and survives; at a
    concave corner it points into the kept shape's exclusion zone and is clipped
    away. Clipping can also split the line; only the piece holding the original
    edge is kept. Oriented a->b, or None if nothing is left."""
    length = _dist(a, b)
    if length < 1e-12:
        return None
    u = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
    ext = LineString([(a[0] - e * u[0], a[1] - e * u[1]),
                      (b[0] + e * u[0], b[1] + e * u[1])]).intersection(clip)
    mid = _SPoint((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
    pieces = [g for g in getattr(ext, "geoms", [ext])
              if g.geom_type == "LineString" and not g.is_empty]
    for piece in pieces:
        if piece.distance(mid) <= _TOL:
            p0, p1 = piece.coords[0][:2], piece.coords[-1][:2]
            if (p1[0] - p0[0]) * u[0] + (p1[1] - p0[1]) * u[1] < 0:
                p0, p1 = p1, p0
            return (p0, p1)
    return None


def _emit_band(rings: List[List[Point]], ops: List[SegmentOp],
               cursor: Optional[Point], e: float, clip) -> Optional[Point]:
    """One line scan per edge of each ring. Consecutive scans cross rather than
    meet at a vertex (each overshoots the corner), so each is its own laser-off
    move to the next scan's start instead of a continuous polyline."""
    for ring in rings:
        for i in range(1, len(ring)):
            scan = _overshoot_edge(ring[i - 1], ring[i], e, clip)
            if scan is None:
                continue
            if cursor is not None and _dist(cursor, scan[0]) > 1e-10:
                ops.append(SegmentOp(cursor, scan[0], False, PassType.TRAVEL, FAST))
            ops.append(SegmentOp(scan[0], scan[1], True, PassType.OUTLINE, SAFE))
            cursor = scan[1]
    return cursor


def _legal_corner(a: Point, b: Point, floor: float, region_test) -> Optional[Point]:
    """Corner of a two-leg axis-aligned laser-on path from a to b that stays
    inside the fill region, or None if the laser has to go off for the jump.

    The shorter of the two corners wins when both are legal, and there is no
    limit on how long the detour may be: what makes one unacceptable is leaving
    the region, not its length, and the containment test below decides that. A
    leg shorter than `floor` is refused, because a sub-spot laser-on move is a
    dwell burn.
    """
    best = None
    for corner in ((b[0], a[1]), (a[0], b[1])):
        legs = (_dist(a, corner), _dist(corner, b))
        if any(0.0 < leg < floor - _LEN_TOL for leg in legs):
            continue
        total = legs[0] + legs[1]
        if best is not None and total >= best[0]:
            continue
        if (region_test.covers(LineString([a, corner]))
                and region_test.covers(LineString([corner, b]))):
            best = (total, corner)
    return best[1] if best is not None else None


def _emit_link(ops: List[SegmentOp], cursor: Point, target: Point,
               floor: float, region_test) -> None:
    """Get from `cursor` to `target` with the laser on if any axis-aligned path
    inside the region does, and off only when none does. Shared by the fill and
    the safe-edge zigzag so both obey the same rule."""
    if _dist(cursor, target) <= 1e-10:
        return
    corner = _legal_corner(cursor, target, floor, region_test)
    if corner is None:
        ops.append(SegmentOp(cursor, target, False, PassType.TRAVEL, FAST))
    else:
        ops.append(SegmentOp(cursor, corner, True, PassType.FILL, FAST))
        ops.append(SegmentOp(corner, target, True, PassType.FILL, FAST))


def _collapse(path: List[Point]) -> List[Point]:
    """Merge consecutive collinear segments into one, so a riser spanning many
    scan lines is one move rather than one per line."""
    out = [path[0]]
    for q in path[1:]:
        if _dist(out[-1], q) <= 1e-12:
            continue
        if len(out) >= 2 and any(abs(out[-2][ax] - out[-1][ax]) < 1e-12
                                 and abs(out[-1][ax] - q[ax]) < 1e-12 for ax in (0, 1)):
            out[-1] = q
        else:
            out.append(q)
    return out


def _outside(excl):
    """A test for points clear of the protected zone, used to decide which way a
    step's corner should go."""
    ready = prep(excl)
    return lambda pt: not ready.contains(_SPoint(pt))


def _stair_edge(a: Point, b: Point, floor: float, outside) -> List[Point]:
    """Axis-aligned steps from a to b, tracking the straight line between them.

    Tread and riser come straight from the edge's own slope, so the steps run
    parallel to it: long treads along a shallow edge, tall risers along a steep
    one. The step count is the most the floor allows, which is what makes the
    staircase hug as closely as it legally can. Each corner goes on whichever side
    is clear of the protected zone, so the path never crosses the edge inwards.

    An edge always gets at least one step, because the count comes from its
    SHORTER side and a nearly axis-aligned edge has almost no room for one however
    long it is. Only an edge shorter than the floor in both directions is skipped,
    and it is carried into the next one.
    """
    dx, dy = b[0] - a[0], b[1] - a[1]
    if abs(dx) < _LEN_TOL or abs(dy) < _LEN_TOL:
        # Already axis-aligned: cut it as it is.
        return [b] if max(abs(dx), abs(dy)) >= floor else []

    if max(abs(dx), abs(dy)) < floor:
        return []
    n = max(1, int(min(abs(dx), abs(dy)) / floor))

    out: List[Point] = []
    p = a
    for k in range(1, n + 1):
        q = (a[0] + dx * k / n, a[1] + dy * k / n)
        corner = (q[0], p[1])
        if not outside(corner):
            corner = (p[0], q[1])
        out += [corner, q]
        p = q
    return out


def _loop_paths(excl, floor: float, region_test) -> List[List[Point]]:
    """A staircase hugging `excl`, split into the pieces inside the fill region.

    A protected shape crossing the REMOVE outline simply drops the part of the loop
    that would fall outside, so the loop stops and picks up again on the far side.
    """
    outside = _outside(excl)
    out: List[List[Point]] = []
    for ring in _polylines_from_geom(excl.boundary):
        stair = [ring[0]]
        for b in ring[1:]:
            stair.extend(_stair_edge(stair[-1], b, floor, outside))
        stair = _collapse(stair)

        run: List[Point] = []
        for a, b in zip(stair, stair[1:]):
            if region_test.covers(LineString([a, b])):
                run = run or [a]
                run.append(b)
            elif run:
                out.append(run)
                run = []
        if run:
            out.append(run)
    return out


def _emit_zigzag(chains: List[List[Point]], ops: List[SegmentOp],
                 cursor: Optional[Point], floor: float, region_test) -> Optional[Point]:
    for chain in chains:
        if cursor is None:
            cursor = chain[0]
        else:
            _emit_link(ops, cursor, chain[0], floor, region_test)
        for i in range(1, len(chain)):
            ops.append(SegmentOp(chain[i - 1], chain[i], True, PassType.FILL, FAST))
        cursor = chain[-1]
    return cursor


def _survives(far: float, u: float, sign: float, floor: float) -> bool:
    """Whether a run from `far` to `u` still runs `sign`-wards and is long enough
    to be worth commanding."""
    return (u - far) * sign > 0 and abs(u - far) >= floor - _LEN_TOL


def _emit_fill(runs: List[Tuple[Point, Point]], ops: List[SegmentOp],
               cursor: Optional[Point], r: float, floor: float, vertical: bool,
               region_test) -> Optional[Point]:
    """Cut every run, and keep the laser on between them wherever it is legal to.

    Two consecutive runs rarely end at the same coordinate along the scan lines --
    on an off-axis edge they differ by spacing/tan(angle). Three ways across, in
    order of preference:

      1. Offset at most the beam radius: step across at the coordinate inside
         *both* runs and pull whichever run reaches past it back to that. The
         pull is free, because a pass's end cap already ablates a beam radius
         beyond its endpoint. When the next run heads the same way as this one
         -- two pieces of one scan line either side of a gap -- moving its start
         back stretches it instead, so that stretch must stay inside the region
         too.
      2. Otherwise a two-leg laser-on detour, of any length, if one fits inside
         the region.
      3. Otherwise the laser goes off, which is then unavoidable: a protected
         zone is in the way, the region is concave there, or the next run belongs
         to a different chain.

    Only 3 costs two shutter operations, so 2 beats it even though it re-cuts.
    """
    along = 1 if vertical else 0

    def at(point: Point, u: float) -> Point:
        return (point[0], u) if vertical else (u, point[1])

    for entry, exit_ in runs:
        if cursor is None:
            cursor = entry
        elif _dist(cursor, entry) > 1e-10:
            prev = ops[-1] if ops else None
            step = None
            if (prev is not None and prev.pass_type is PassType.FILL
                    and abs(entry[along] - cursor[along]) <= r):
                back = 1.0 if prev.end[along] >= prev.start[along] else -1.0
                u = min(cursor[along] * back, entry[along] * back) * back
                # Both runs must survive the pull with at least `floor` left --
                # a run is only allowed to be that short in the first place
                # because the pull cannot then shave it away to nothing -- and
                # the step between them must stay inside the region.
                fwd = 1.0 if exit_[along] >= entry[along] else -1.0
                if (_survives(prev.start[along], u, back, floor)
                        and _survives(exit_[along], u, -fwd, floor)
                        and region_test.covers(LineString([at(cursor, u), at(entry, u)]))
                        and region_test.covers(LineString([at(entry, u), entry]))):
                    step = u
            if step is not None:
                prev.end = at(cursor, step)
                entry = at(entry, step)
                ops.append(SegmentOp(prev.end, entry, True, PassType.FILL, FAST))
            else:
                _emit_link(ops, cursor, entry, floor, region_test)
        ops.append(SegmentOp(entry, exit_, True, PassType.FILL, FAST))
        cursor = exit_
    return cursor


def _allowed_region(geom: FreeGeometry, safe_clearance: float,
                    remove_clearance: float):
    """Where a laser-on centreline may lie for these clearances: the region
    _assert_ops_legal accepts, including the slack it allows, so a ring lying
    exactly on an offset boundary is kept whole. A negative clearance moves the
    outline instead of the distance, exactly as that check does."""
    # Half the check's own slack on a grown outline, so a ring clipped exactly
    # onto it still passes at machine precision.
    grow = (-remove_clearance + 0.5 * _TOL if remove_clearance < 0
            else -max(remove_clearance - _TOL, 0.0))
    region = geom.remove_poly.buffer(grow, **_MITRE)
    if not geom.safe_poly.is_empty:
        block = (geom.safe_poly if safe_clearance >= 0 else
                 geom.safe_poly.buffer(safe_clearance, **_MITRE))
        region = region.difference(block.buffer(max(safe_clearance, 0.0) - _TOL, **_MITRE))
    return region.buffer(0)


def _assert_ops_legal(ops: List[SegmentOp], geom: FreeGeometry,
                      safe_clearance: Optional[float] = None,
                      remove_clearance: Optional[float] = None) -> None:
    """Every laser-on centreline must keep the beam footprint off the protected
    material and inside the remove region. The erosion rule makes that hold by
    construction, so a failure here is a planner bug and is raised.

    `safe_clearance` is what the SAFE edge asks for, which is less than the
    REMOVE edge's whenever safe_edge_gap_um is negative.

    Checked as distances, not as containment in `legal`: an offset ring lies
    exactly on that boundary, and where the drawn SAFE and REMOVE outlines cross
    it lies on `legal`'s *exterior* rather than around a hole, which GEOS reports
    as outside at machine precision.
    """
    if safe_clearance is None:
        safe_clearance = geom.clearance
    if remove_clearance is None:
        remove_clearance = geom.clearance

    # A negative clearance is the user asking to cut past an outline rather than
    # short of it. The polygon moves rather than the distance: the remove region
    # grows by what was asked, the kept shape shrinks by it, and the cut has to
    # respect the moved outline exactly as it would the original.
    # The grown outline carries the clipping slack too: the fill is cut to
    # exactly this boundary, so its outermost line lies on it.
    remove_allow = (geom.remove_poly if remove_clearance >= 0 else
                    geom.remove_poly.buffer(-remove_clearance + _TOL, **_MITRE))
    safe_block = (geom.safe_poly if safe_clearance >= 0 or geom.safe_poly.is_empty
                  else geom.safe_poly.buffer(safe_clearance, **_MITRE))
    # The fill is clipped to exactly this boundary, so a fill line may lie along
    # it; pull the depth test in by the same slack the clipping uses, or every
    # such line reads as a cut right through the shape.
    too_deep = safe_block.buffer(-2.0 * _TOL) if safe_clearance < 0 else safe_block
    floor = max(remove_clearance, 0.0) - 2.0 * _TOL
    safe_floor = max(safe_clearance, 0.0) - 2.0 * _TOL

    for op in ops:
        if not op.laser_on:
            continue
        seg = LineString([op.start, op.end])
        gap = (seg.distance(safe_block) if not safe_block.is_empty
               else float("inf"))
        edge = seg.distance(remove_allow.boundary)
        # Only when the user asked to cut in: distance cannot tell how deep a
        # centreline went once it is inside, so measure the length that is.
        deep = (seg.intersection(too_deep).length
                if safe_clearance < 0 and not too_deep.is_empty else 0.0)
        if not remove_allow.covers(seg):
            why, asked = "leaves the remove region", remove_clearance
        elif gap < safe_floor:
            why = f"comes {gap:.6f} um from the protected material"
            asked = safe_clearance
        elif deep > _TOL:
            why = f"cuts {deep:.6f} um further into the shape being kept than asked"
            asked = safe_clearance
        elif edge < floor:
            why = f"comes {edge:.6f} um from the remove outline"
            asked = remove_clearance
        else:
            continue
        raise RuntimeError(
            f"Planner produced an illegal cut -- it {why}, against a required "
            f"{asked:.4f} um: {op.pass_type.value} "
            f"({op.start[0]:.4f},{op.start[1]:.4f}) -> ({op.end[0]:.4f},{op.end[1]:.4f})."
        )


def leftover_um2(waypoints, safe_pts: List[Point], remove_pts: List[Point],
                 params: Dict[str, float]) -> Optional[float]:
    """Material inside REMOVE and outside SAFE that no laser-on footprint covers.

    Costs about 70 ms on a 500-waypoint plan, too slow for a preview that
    re-plans on every keystroke, so it is asked for only at the run confirmation
    and for the run log. None if it cannot be worked out.
    """
    if not SHAPELY_AVAILABLE or len(remove_pts) < 3 or len(waypoints) < 2:
        return None
    geom = prepare_free_geometry(safe_pts, remove_pts, params["beam_size"],
                                 params["beam_margin_um"])
    r = params["beam_size"] / 2.0
    burn = [LineString([(waypoints[i - 1][0], waypoints[i - 1][1]),
                        (waypoints[i][0], waypoints[i][1])]).buffer(r)
            for i in range(1, len(waypoints)) if waypoints[i][2]]
    if not burn:
        return float(geom.cut_region.area)
    return float(geom.cut_region.difference(unary_union(burn)).area)


def isolation_ring_count(width: float, beam_size: float, spacing: float) -> int:
    """How many rings an isolation band of `width` needs.

    One ring is one spot wide and each further ring adds one line spacing, so the
    band is `beam_size + (n - 1) * spacing` wide. The 1e-9 slack keeps a width
    that is an exact multiple from rounding up to an extra ring on float noise.
    """
    return max(1, math.ceil((width - beam_size) / spacing - 1e-9) + 1)


def build_plan_free(
    params: Dict[str, float],
    safe_poly_pts: List[Point],
    remove_poly_pts: List[Point],
    vertical_fill: bool = False,
    zigzag_safe_edge: bool = False,
    isolate_first: bool = False,
) -> PlanResult:
    beam_size = params["beam_size"]
    r = beam_size / 2.0
    overlap = params["overlap"]
    spacing = beam_size - overlap
    if spacing <= 0:
        raise ValueError("Overlap must be smaller than the spot size.")
    outer_layers = int(params["safe_layers_outer"])
    inner_layers = int(params["safe_layers_inner"])
    safe_edge_gap = params["safe_edge_gap_um"]

    geom = prepare_free_geometry(safe_poly_pts, remove_poly_pts,
                                 beam_size, params["beam_margin_um"])
    warnings = list(geom.warnings)

    if isolate_first:
        if geom.safe_poly.is_empty:
            raise ValueError("Isolate first needs an area to keep.")
        iso_width = params["isolation_width_um"]
        if iso_width < beam_size:
            raise ValueError(
                f"Isolation width must be at least the spot size ({beam_size:.3g} µm).")
        # Past this limit the fill's closest centreline (B - e - m from the kept
        # shape) would be less than the clearance c away from it, and
        # _assert_ops_legal would raise.
        tip_deg = math.degrees(2.0 * math.asin(1.0 / _MITRE["mitre_limit"]))
        if _has_sharp_convex_corner(geom.safe_poly, tip_deg):
            warnings.append(
                f"The area to keep has a corner sharper than about {tip_deg:.1f}°: a "
                "small patch of material ahead of that tip will be left uncut. It is "
                "enclosed by the isolation band, so the domain is still isolated.")
        drift_limit = iso_width - r - max(0.0, spacing - r)
        # Tiny slack: the limit itself is a legal value and float noise must not reject it.
        if not 0.0 <= params["drift_allowance_um"] <= drift_limit + 1e-9:
            raise ValueError(
                f"Drift allowance must be between 0 and {drift_limit:.3g} µm "
                "(isolation width minus half the spot size and the fill row margin).")
        # The band replaces what these settings were for, so they must not act.
        inner_layers, safe_edge_gap, zigzag_safe_edge = 0, 0.0, False

    ops: List[SegmentOp] = []
    cursor: Optional[Point] = None

    # The fill takes over one line spacing past the deepest safe layer. Since
    # spacing < beam_size that leaves no gap, and with zero layers and no extra
    # gap it is all of `legal`, so the fill runs right up to the edge.
    # Only layers on the fill's own side push it back; a mirrored one sits past
    # the edge and leaves the fill where it was.
    outer_setback = max(outer_layers, 0) * spacing
    inner_setback = max(inner_layers, 0) * spacing + safe_edge_gap
    # Built from the two edges separately rather than by cutting into `legal`,
    # because safe_edge_gap_um is allowed to be negative: the fill then comes
    # closer to the shape being kept than the clearance, which is how you cut
    # into it. For a gap of zero or more this is exactly `legal` cut back.
    safe_clearance = geom.clearance + inner_setback
    if isolate_first:
        # The fill stops partway into the band (outer edge B) and is cut back by
        # B - e - m, so its beam footprints overlap the band by at least the drift
        # allowance e. Row quantisation is the reason for m: fill rows are anchored
        # to the fill region's bounds, so the row nearest a band edge can sit up to
        # one pitch inside it, and its footprint covers only r of that. Cutting back
        # a further m = s - r keeps the overlap at least e.
        e = params["drift_allowance_um"]
        n_rings = isolation_ring_count(iso_width, beam_size, spacing)
        band_edge = geom.clearance + (n_rings - 1) * spacing + r
        m = max(0.0, spacing - r)
        safe_clearance = band_edge - e - m

    # A mirrored layer is the user asking to cut that far past an edge, which is
    # what a negative clearance means to the legality check.
    allow_safe, allow_remove = min(geom.clearance, safe_clearance), geom.clearance
    if inner_layers < 0:
        allow_safe = min(allow_safe, -(geom.clearance + (-inner_layers - 1) * spacing))
    if isolate_first:
        allow_safe = geom.clearance   # the band stays on the legal boundary
    if outer_layers < 0:
        allow_remove = min(allow_remove, -(geom.clearance + (-outer_layers - 1) * spacing))

    # Layer 0 of each edge sits on the legal boundary and each further layer is
    # one spacing deeper into the band, so both edges are cut starting from the
    # edge itself and working inwards -- outside-in along the REMOVE outline,
    # inside-out around the SAFE outline. Layers are emitted in that order; only
    # the rings within one layer are reordered for short travel.
    #
    # A negative layer count mirrors the rings to the other side of that edge:
    # inside the shape being kept, or outside the remove outline, each further
    # one deeper again. Those lie outside `legal` on purpose, so they are clipped
    # to the wider region the check allows them, which still stops a ring where
    # it would reach the other edge's material.
    legal_clip = geom.legal.buffer(_TOL)
    mirror_clip = _allowed_region(geom, allow_safe, allow_remove)
    layer_sets = [(geom.remove_poly, outer_layers, -1.0),
                  (geom.safe_poly, inner_layers, 1.0)]
    if isolate_first:
        # The band replaces the inner layers: it is cut first so the kept flake
        # is detached before anything else is touched.
        closed = []
        for k in range(n_rings):
            paths = _offset_paths(geom.safe_poly, geom.clearance + k * spacing,
                                  legal_clip, beam_size)
            if not paths:
                break
            closed.append(all(_dist(p[0], p[-1]) < 1e-12 for p in paths))
            cursor = _emit_band(_order_paths(paths, cursor), ops, cursor, e, legal_clip)
        if not closed or not closed[0]:
            warnings.append(
                "The area to keep is too close to, or outside, the edge of the area "
                "to remove, so it cannot be fully isolated: the isolation band is "
                "open there.")
        elif sum(closed) < n_rings:
            warnings.append(
                "The isolation band is thinner than asked in places: only "
                f"{sum(closed)} of {n_rings} rings close all the way round.")
        layer_sets = layer_sets[:1]
    for poly, layers, sign in layer_sets:
        mirrored = layers < 0
        for k in range(abs(layers)):
            d = (-sign if mirrored else sign) * (geom.clearance + k * spacing)
            paths = _offset_paths(poly, d, mirror_clip if mirrored else legal_clip, beam_size)
            if not paths:
                break   # offsets only grow in magnitude, nothing deeper survives
            cursor = _emit_outline(_order_paths(paths, cursor), ops, cursor)

    fill_region = geom.remove_poly.buffer(-(geom.clearance + outer_setback), **_MITRE)
    if not geom.safe_poly.is_empty:
        fill_region = fill_region.difference(
            geom.safe_poly.buffer(safe_clearance, **_MITRE))
    fill_region = fill_region.buffer(0)

    if not fill_region.is_empty:
        # Fixed once, from the region before the loop cuts into it, so the loop's
        # treads land on the fill lines and every riser is exactly one pitch.
        positions = _scan_positions(fill_region, spacing, vertical_fill)

        # Shortest move worth commanding with the laser on. Taken from the pitch
        # `positions` actually produced, not from `spacing`: a step between scan
        # lines is exactly one pitch, so a floor of `spacing` would refuse every
        # step the fill needs and drop the laser at every row.
        pitch = positions[1] - positions[0] if len(positions) > 1 else spacing
        floor = min(r, pitch)

        # One loop around the SAFE edge first, so the material against the
        # protected shape is gone before the long fill lines run. Pointless when
        # inner safe layers are asked for: those line scans already follow that
        # edge, more accurately.
        if zigzag_safe_edge and inner_layers == 0 and not geom.safe_poly.is_empty:
            excl = geom.safe_poly.buffer(safe_clearance, **_MITRE)
            # Tested against the region as it stands: the loop runs exactly where
            # the fill is about to be cut back from.
            whole = prep(fill_region.buffer(_TOL))
            chains = [c for c in _loop_paths(excl, floor, whole) if len(c) > 1]
            if chains:
                cursor = _emit_zigzag(chains, ops, cursor, floor, whole)
                # The fill comes up to one beam radius from the loop's own
                # centreline, so the two footprints overlap by half a spot.
                loop = unary_union([LineString(c).buffer(r, **_MITRE) for c in chains])
                fill_region = fill_region.difference(loop).buffer(0)

        if not fill_region.is_empty:
            region_test = prep(fill_region.buffer(_TOL))
            cursor = _emit_fill(
                _chain_runs(_scan_runs(fill_region, positions, vertical_fill, floor),
                            cursor, vertical_fill),
                ops, cursor, r, floor, vertical_fill, region_test)

    if not ops:
        raise ValueError("Nothing to cut for these settings.")

    _assert_ops_legal(ops, geom, allow_safe, allow_remove)
    return build_plan(ops, warnings)
