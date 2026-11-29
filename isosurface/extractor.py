"""Core isosurface extraction via Marching Tetrahedra with explicit ambiguity.

Why tetrahedra
--------------
Each cube is split into six tetrahedra all sharing the same body diagonal
(Freudenthal subdivision).  On any shared cell face the two incident cells use
the *same* face diagonal, so the surface points produced on either side of the
face coincide and connect identically: the mesh is crack-free by construction,
not by post-hoc stitching.  A tetrahedron has no ambiguous case (its isosurface
is one triangle for a 1/3 split or two triangles for a 2/2 split), so face and
body saddle ambiguities cannot create inconsistent local topology.

The bilinear asymptotic decider and the trilinear body critical point are still
evaluated: they are recorded as the *evidence* behind saddle regions and drive
the in-body probe gating in :mod:`isosurface.probe`.

Fixed deterministic conventions (see :mod:`isosurface.rules`):
* inside iff ``scalar >= isovalue`` (equality is inside);
* an edge crosses only when endpoint inside-flags differ, hence an edge with
  both endpoints exactly on the surface is a degenerate edge and is skipped;
* interpolation uses world coordinates (grid axes), honoring non-uniform
  spacing -- grid indices are never used as positions.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .grid import Grid
from .rules import (
    WELD_TOL,
    edge_crosses,
    face_ambiguous,
    face_corner_values,
    face_decide,
    interp_param,
    is_inside,
    lerp,
    trilinear_critical,
)
from .topology import (
    CORNER_DELTA,
    EDGE_AXIS,
    EDGE_FIXED_CORNER,
    EDGE_VERTS,
    FACE_CORNERS,
    FACE_DEFS,
)

# Freudenthal 6-tetra subdivision; every tetra contains body diagonal 0-6.
TETRAHEDRA: Tuple[Tuple[int, int, int, int], ...] = (
    (0, 1, 2, 6),
    (0, 2, 3, 6),
    (0, 3, 7, 6),
    (0, 7, 4, 6),
    (0, 4, 5, 6),
    (0, 5, 1, 6),
)


@dataclass
class Vertex:
    pos: Tuple[float, float, float]
    normal: Tuple[float, float, float]
    source: str            # "edge" | "grid-vertex"
    source_ref: Tuple
    on_boundary: bool
    residual: float = 0.0


@dataclass
class Triangle:
    verts: Tuple[int, int, int]
    cell: int
    tetra: int
    sources: Tuple[str, ...]


@dataclass
class Mesh:
    vertices: List[Vertex]
    triangles: List[Triangle]
    isovalue: float
    grid_shape: Tuple[int, int, int]
    weld_tolerance: float
    spatial_weld_merges: List[Tuple[int, int]]
    face_decisions: Dict[int, bool]
    body_critical: Dict[int, Tuple[Tuple[float, float, float], float]]
    tetra_patch_count: Dict[int, int]
    duplicate_facets: List[Tuple[int, int]] = field(default_factory=list)


def _sub(a, b):
    return tuple(a[d] - b[d] for d in range(3))


def _add(a, b):
    return tuple(a[d] + b[d] for d in range(3))


def _scale(a, s):
    return tuple(v * s for v in a)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _norm(a):
    n = _dot(a, a) ** 0.5
    if n == 0.0:
        return (0.0, 0.0, 0.0)
    return _scale(a, 1.0 / n)


def _trilinear_grad(values8: Sequence[float], p: Sequence[float]
                    ) -> Tuple[float, float, float]:
    x, y, z = p
    c000, c100, c110, c010, c001, c101, c111, c011 = values8
    gx = ((c100 - c000) * (1 - y) * (1 - z)
          + (c110 - c010) * y * (1 - z)
          + (c101 - c001) * (1 - y) * z
          + (c111 - c011) * y * z)
    gy = ((c010 - c000) * (1 - x) * (1 - z)
          + (c110 - c100) * x * (1 - z)
          + (c011 - c001) * (1 - x) * z
          + (c111 - c101) * x * z)
    gz = ((c001 - c000) * (1 - x) * (1 - y)
          + (c101 - c100) * x * (1 - y)
          + (c011 - c010) * (1 - x) * y
          + (c111 - c110) * x * y)
    return (gx, gy, gz)


def _grid_extent(grid: Grid) -> float:
    """Largest world-space span of the grid, used to scale tolerances."""
    spans = (grid.xs[-1] - grid.xs[0],
             grid.ys[-1] - grid.ys[0],
             grid.zs[-1] - grid.zs[0])
    return max(abs(s) for s in spans) or 1.0


def extract(grid: Grid, isovalue: float,
            weld_tol: Optional[float] = None) -> Mesh:
    if weld_tol is None:
        # Scale the auxiliary weld tolerance with the data so a fixed absolute
        # epsilon neither swallows distinct vertices on a tiny grid nor exceeds
        # the coordinate resolution on a huge one.  Topology never depends on
        # this value: the primary weld is exact by grid edge id.
        weld_tol = WELD_TOL * _grid_extent(grid)
    nx, ny, nz = grid.shape
    ncx, ncy, ncz = grid.cell_count
    vertices: List[Vertex] = []
    edge_vertex: Dict[Tuple[int, int, int, int], int] = {}
    grid_vertex: Dict[Tuple[int, int, int], int] = {}
    triangles: List[Triangle] = []
    face_decisions: Dict[int, bool] = {}
    body_critical: Dict[int, object] = {}
    tetra_patch_count: Dict[int, int] = {}

    def on_domain_boundary(i, j, k):
        return (i == 0 or j == 0 or k == 0
                or i == nx - 1 or j == ny - 1 or k == nz - 1)

    def _register_grid_vertex(i, j, k):
        key = (i, j, k)
        if key in grid_vertex:
            return grid_vertex[key]
        vid = len(vertices)
        vertices.append(Vertex(pos=grid.world(i, j, k),
                               normal=(0.0, 0.0, 0.0),
                               source="grid-vertex", source_ref=key,
                               on_boundary=on_domain_boundary(i, j, k)))
        grid_vertex[key] = vid
        return vid

    def cell_edge_global(ci, cj, ck, ca, cb):
        """Global key for the segment joining two cube corners of a cell.

        Cube edges map to the axis-aligned global edge registry.  Face/body
        diagonals (introduced by tetrahedralization) get a deterministic key
        from the sorted global grid-vertex ids of their endpoints, so adjacent
        tetrahedra and adjacent cells share the exact same diagonal vertex.
        """
        da, db = CORNER_DELTA[ca], CORNER_DELTA[cb]
        differing = [d for d in range(3) if da[d] != db[d]]
        ia, ja, ka = ci + da[0], cj + da[1], ck + da[2]
        ib, jb, kb = ci + db[0], cj + db[1], ck + db[2]
        if len(differing) == 1:
            axis = differing[0]
            if axis == 0:
                low = (min(ia, ib), ja, ka)
            elif axis == 1:
                low = (ia, min(ja, jb), ka)
            else:
                low = (ia, ja, min(ka, kb))
            return (axis, *low)
        # Diagonal: distinct key namespace (-1) so it can never collide with
        # an axis-aligned edge key; identity is the sorted endpoint vertex ids.
        va_id = grid.vertex_id(ia, ja, ka)
        vb_id = grid.vertex_id(ib, jb, kb)
        lo, hi = sorted((va_id, vb_id))
        return (-1, lo, hi, 0)  # axis -1 marks a diagonal segment

    def get_edge_vertex(ci, cj, ck, ca, cb):
        gkey = cell_edge_global(ci, cj, ck, ca, cb)
        if gkey in edge_vertex:
            return edge_vertex[gkey]
        if gkey[0] == -1:
            # Diagonal segment between two grid vertices.
            _, lo_id, hi_id, _ = gkey
            a = grid.vertex_ijk(lo_id)
            b = grid.vertex_ijk(hi_id)
            pa, pb = grid.world(*a), grid.world(*b)
            va, vb = grid.scalar(*a), grid.scalar(*b)
            boundary = (on_domain_boundary(*a)
                        and on_domain_boundary(*b))
            end_plus = b
        else:
            axis, gi, gj, gk = gkey
            if axis == 0:
                pa, pb = grid.world(gi, gj, gk), grid.world(gi + 1, gj, gk)
                va = grid.scalar(gi, gj, gk)
                vb = grid.scalar(gi + 1, gj, gk)
                end_plus = (gi + 1, gj, gk)
            elif axis == 1:
                pa, pb = grid.world(gi, gj, gk), grid.world(gi, gj + 1, gk)
                va = grid.scalar(gi, gj, gk)
                vb = grid.scalar(gi, gj + 1, gk)
                end_plus = (gi, gj + 1, gk)
            else:
                pa, pb = grid.world(gi, gj, gk), grid.world(gi, gj, gk + 1)
                va = grid.scalar(gi, gj, gk)
                vb = grid.scalar(gi, gj, gk + 1)
                end_plus = (gi, gj, gk + 1)
            boundary = (on_domain_boundary(gi, gj, gk)
                        and on_domain_boundary(*end_plus))
        t = interp_param(va, vb, isovalue)
        start_ijk = a if gkey[0] == -1 else (gi, gj, gk)
        # Exact-threshold endpoint: weld to the on-surface grid vertex.
        if t == 0.0 and is_inside(va, isovalue):
            vid = _register_grid_vertex(*start_ijk)
            edge_vertex[gkey] = vid
            return vid
        if t == 1.0 and is_inside(vb, isovalue):
            vid = _register_grid_vertex(*end_plus)
            edge_vertex[gkey] = vid
            return vid
        pos = lerp(pa, pb, t)
        vid = len(vertices)
        vertices.append(Vertex(pos=pos, normal=(0.0, 0.0, 0.0),
                               source="edge", source_ref=gkey,
                               on_boundary=boundary))
        edge_vertex[gkey] = vid
        return vid

    def global_face_id(ci, cj, ck, face):
        axis, sign = FACE_DEFS[face]
        lo = [ci, cj, ck]
        if sign == +1:
            lo[axis] += 1
        return (axis, lo[0], lo[1], lo[2])

    for ci in range(ncx):
        for cj in range(ncy):
            for ck in range(ncz):
                cid = grid.cell_id(ci, cj, ck)
                corner_ijk = [(ci + d[0], cj + d[1], ck + d[2])
                              for d in CORNER_DELTA]
                vals = [grid.scalar(*c) for c in corner_ijk]
                inside = [is_inside(v, isovalue) for v in vals]
                if all(inside) or not any(inside):
                    continue

                crit = trilinear_critical(vals)
                if crit is not None:
                    body_critical[cid] = crit

                # Record saddle evidence for every ambiguous shared face.
                for face in range(6):
                    fcorners = FACE_CORNERS[face]
                    fins = [inside[c] for c in fcorners]
                    if face_ambiguous(fins):
                        fid = global_face_id(ci, cj, ck, face)
                        if fid not in face_decisions:
                            fvals = face_corner_values(vals, face)
                            face_decisions[fid] = face_decide(
                                fvals, isovalue)

                cell_origin = grid.world(ci, cj, ck)
                cell_span = (grid.xs[ci + 1] - grid.xs[ci],
                             grid.ys[cj + 1] - grid.ys[cj],
                             grid.zs[ck + 1] - grid.zs[ck])

                def world_to_unit(pos):
                    return tuple((pos[d] - cell_origin[d]) / cell_span[d]
                                 for d in range(3))

                for ti, tetra in enumerate(TETRAHEDRA):
                    t_in = [inside[c] for c in tetra]
                    if all(t_in) or not any(t_in):
                        continue
                    # Surface vertex on each crossing tetra edge.
                    point: Dict[Tuple[int, int], int] = {}

                    def tv(a, b):
                        key = (a, b) if a < b else (b, a)
                        if key not in point:
                            # Degenerate-edge rule: equal endpoint scalars never
                            # cross (both exactly on the surface -> skipped).
                            if not edge_crosses(vals[a], vals[b], isovalue):
                                point[key] = -1
                            else:
                                point[key] = get_edge_vertex(
                                    ci, cj, ck, key[0], key[1])
                        return point[key]

                    in_corners = [c for c in tetra
                                  if inside[c]]
                    out_corners = [c for c in tetra
                                   if not inside[c]]
                    raw_tris: List[Tuple[int, int, int]] = []
                    if len(in_corners) == 1:
                        c = in_corners[0]
                        raw_tris.append(tuple(tv(c, o)
                                              for o in out_corners))
                    elif len(out_corners) == 1:
                        c = out_corners[0]
                        raw_tris.append(tuple(tv(c, o)
                                              for o in in_corners))
                    else:  # 2 inside / 2 outside -> quad split into 2 tris
                        a, b = in_corners
                        c, d = out_corners
                        ac, ad = tv(a, c), tv(a, d)
                        bc, bd = tv(b, c), tv(b, d)
                        raw_tris.append((ac, ad, bd))
                        raw_tris.append((ac, bd, bc))
                    # Drop any triangle touching a degenerate edge (no surface
                    # point exists there); require three distinct valid verts.
                    tri_verts = [t for t in raw_tris
                                 if all(v >= 0 for v in t)
                                 and len(set(t)) == 3]

                    tetra_patch_count[cid * 6 + ti] = len(tri_verts)
                    for tv3 in tri_verts:
                        tv3 = _orient_triangle(tv3, vertices, vals,
                                               world_to_unit)
                        triangles.append(Triangle(
                            verts=tv3, cell=cid, tetra=ti,
                            sources=tuple(vertices[x].source
                                          for x in tv3)))

                # Analytic normals from the trilinear gradient (one evaluation
                # per distinct edge point produced in this cell).
                seen = set()
                for tri in triangles:
                    if tri.cell != cid:
                        continue
                    for vid in tri.verts:
                        if vid in seen:
                            continue
                        seen.add(vid)
                        v = vertices[vid]
                        up = world_to_unit(v.pos)
                        g = _trilinear_grad(vals, up)
                        n = _norm(tuple(-g[d] for d in range(3)))
                        if v.source == "edge":
                            v.normal = n
                        else:  # grid-vertex: average over incident cells
                            if v.normal == (0.0, 0.0, 0.0):
                                v.normal = n
                            else:
                                v.normal = _norm(_add(v.normal, n))

    duplicates = _drop_duplicate_facets(triangles)
    spatial_merges = _spatial_weld(vertices, weld_tol)
    return Mesh(
        vertices=vertices,
        triangles=triangles,
        isovalue=isovalue,
        grid_shape=grid.shape,
        weld_tolerance=weld_tol,
        spatial_weld_merges=spatial_merges,
        face_decisions=face_decisions,
        body_critical=body_critical,
        tetra_patch_count=tetra_patch_count,
        duplicate_facets=duplicates,
    )


def _drop_duplicate_facets(triangles: List[Triangle]
                           ) -> List[Tuple[int, int]]:
    """Remove a facet emitted twice by the two tetrahedra that share it.

    When a tetrahedral face lies exactly *in* the level set (all three of its
    corners exactly on the isovalue) both tetrahedra adjacent to that face
    emit the identical triangle.  That is a genuine double emission, not a
    zero-thickness membrane: the two copies are the same three vertices in the
    same winding, so keeping one preserves the surface exactly.  Facets that
    merely coincide geometrically but come from different vertex sets are left
    untouched (those are distinct topological entities).

    Returns the (kept, dropped) triangle pairs for auditing.
    """
    seen: Dict[Tuple[int, int, int], int] = {}
    keep: List[Triangle] = []
    duplicates: List[Tuple[int, int]] = []
    for idx, tri in enumerate(triangles):
        key = tuple(sorted(tri.verts))
        if len(set(key)) < 3:
            continue  # degenerate; dropped (never emitted by caller anyway)
        if key in seen:
            duplicates.append((seen[key], idx))
            continue
        seen[key] = idx
        keep.append(tri)
    triangles[:] = keep
    return duplicates


def _orient_triangle(tri, vertices, vals, world_to_unit):
    """Orient so the geometric normal points toward lower field values."""
    p = [world_to_unit(vertices[i].pos) for i in tri]
    gn = _cross(_sub(p[1], p[0]), _sub(p[2], p[0]))
    centre = tuple(sum(p[d][c] for d in range(3)) / 3.0 for c in range(3))
    grad = _trilinear_grad(vals, centre)
    if _dot(gn, grad) > 0.0:
        return (tri[0], tri[2], tri[1])
    return tri


def _spatial_weld(vertices: List[Vertex], tol: float) -> List[Tuple[int, int]]:
    """Secondary weld merging numerically coincident, topologically-distinct
    vertices.  The primary weld is exact (by global edge id); this only merges
    points coincident within ``tol`` and records every merge for auditing.
    """
    if tol <= 0.0:
        return []
    merges: List[Tuple[int, int]] = []
    buckets: Dict[Tuple[int, int, int], List[int]] = {}
    remap: Dict[int, int] = {}

    def root(x):
        while x in remap:
            x = remap[x]
        return x

    def close(a, b):
        # Only merge points that are the *same topological entity* (identical
        # source reference) and merely differ numerically.  Vertices that sit
        # at the same world point but belong to distinct edges/diagonals must
        # stay separate, otherwise the mesh becomes non-manifold at exact-
        # threshold vertices.
        if vertices[a].source_ref != vertices[b].source_ref:
            return False
        return all(abs(vertices[a].pos[d] - vertices[b].pos[d]) <= tol
                   for d in range(3))

    for idx, v in enumerate(vertices):
        key = tuple(int(round(c / tol)) for c in v.pos)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for other in buckets.get(
                            (key[0] + dx, key[1] + dy, key[2] + dz), ()):
                        if close(idx, other):
                            ri, ro = root(idx), root(other)
                            if ri != ro:
                                keep, drop = ((ri, ro) if ro > ri
                                              else (ro, ri))
                                remap[drop] = keep
                                merges.append((keep, drop))
        buckets.setdefault(key, []).append(idx)
    return merges


def apply_weld(mesh: Mesh) -> None:
    """Apply recorded spatial weld merges to vertices and triangles in place."""
    if not mesh.spatial_weld_merges:
        return
    remap: Dict[int, int] = {}

    def root(x):
        while x in remap:
            x = remap[x]
        return x

    for keep, drop in mesh.spatial_weld_merges:
        rk, rd = root(keep), root(drop)
        if rk != rd:
            remap[max(rk, rd)] = min(rk, rd)
    for drop, keep in list(remap.items()):
        rkeep = root(keep)
        kv = mesh.vertices[rkeep]
        dv = mesh.vertices[drop]
        kv.normal = _norm(_add(kv.normal, dv.normal))
    for tri in mesh.triangles:
        tri.verts = tuple(root(v) for v in tri.verts)
    kept = sorted({root(i) for i in range(len(mesh.vertices))})
    index_map = {old: new for new, old in enumerate(kept)}
    mesh.vertices = [mesh.vertices[old] for old in kept]
    for tri in mesh.triangles:
        tri.verts = tuple(index_map[v] for v in tri.verts)
