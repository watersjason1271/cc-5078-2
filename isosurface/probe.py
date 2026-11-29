"""In-body path planning driven by the *actual* surface connectivity.

The probe travels through inside grid vertices (``scalar >= iso``).  Movement
across a cell face is allowed only when the two vertices are joined according
to the same face pairing used by the extractor: an ambiguous face is gated by
the bilinear asymptotic decider, so a saddle that splits the inside region
blocks the probe exactly where the generated surface pinches off.

This is deliberately not a naive 6-neighbour flood fill: on an ambiguous face,
diagonally opposite inside vertices are connected only when the saddle value
puts the central region on the inside.
"""

from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .grid import Grid
from .rules import face_ambiguous, face_corner_values, face_decide, is_inside
from .topology import FACE_CORNERS, FACE_DEFS

# Direction (axis, sign) -> local corner index delta of crossing that face.
_NEIGHBOUR_DELTA = {
    (0, -1): (-1, 0, 0), (0, +1): (1, 0, 0),
    (1, -1): (0, -1, 0), (1, +1): (0, 1, 0),
    (2, -1): (0, 0, -1), (2, +1): (0, 0, 1),
}


@dataclass
class ProbeResult:
    reachable: bool
    start: Tuple[int, int, int]
    goal: Tuple[int, int, int]
    path: List[Tuple[int, int, int]]
    visited: int
    # Faces whose decider decision blocked a potential move (saddle evidence).
    blocked_ambiguous_faces: List[Tuple[int, int, int, int]]
    bottleneck_faces: List[Tuple[int, int, int, int]]


def _face_local_corner_index(axis: int, sign: int, corner_ijk,
                             cell_ijk) -> int:
    """Map a global grid vertex to its local corner index on a cell face."""
    local = tuple(corner_ijk[d] - cell_ijk[d] for d in range(3))
    for idx, delta in enumerate([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                                 (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]):
        if delta == local:
            return idx
    raise ValueError("vertex not on cell")


def build_inside_graph(grid: Grid, isovalue: float,
                       face_cache: Optional[Dict] = None
                       ) -> Tuple[Dict[Tuple[int, int, int],
                                       List[Tuple[Tuple[int, int, int],
                                                  Tuple[int, int, int, int],
                                                  bool]]],
                                  List[Tuple[int, int, int, int]]]:
    """Adjacency of inside vertices.

    Each neighbour entry is (neighbour_ijk, face_id, via_saddle_gate).
    Also returns every ambiguous face id together with its decision for
    auditing.  ``face_id`` = (axis, fi, fj, fk).
    """
    nx, ny, nz = grid.shape
    if face_cache is None:
        face_cache = {}
    adj: Dict[Tuple[int, int, int], List] = {}
    ambiguous_audit: List[Tuple[int, int, int, int]] = []

    def inside(i, j, k):
        return is_inside(grid.scalar(i, j, k), isovalue)

    # 6-neighbour grid edges: two adjacent inside vertices are always
    # connected (the isosurface cannot separate vertices joined by an edge
    # whose endpoints are both inside).  This is the backbone the face-level
    # saddle gates augment with diagonal shortcuts.
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if not inside(i, j, k):
                    continue
                for axis, delta in ((0, 1), (1, 1), (2, 1)):
                    n = [i, j, k]
                    n[axis] += 1
                    if n[axis] >= (nx, ny, nz)[axis]:
                        continue
                    if inside(*n):
                        _add_edge(adj, (i, j, k), tuple(n),
                                  (-1, i, j, k), False)

    # Iterate over interior cell faces.  The normal-axis face index runs over
    # the internal lattice planes (1 .. shape[axis]-2, so cells exist on both
    # sides), while the two tangent indices run over the vertex range that
    # admits a +1 step along each tangent (0 .. shape[tangent]-2).
    dims = (nx, ny, nz)
    for axis in range(3):
        normal_range = range(1, dims[axis] - 1)
        tangents = [d for d in range(3) if d != axis]
        t0, t1 = tangents
        for fi in normal_range:
            for ft0 in range(dims[t0] - 1):
                for ft1 in range(dims[t1] - 1):
                    base = [0, 0, 0]
                    base[axis] = fi
                    base[t0] = ft0
                    base[t1] = ft1
                    face_id = (axis, base[0], base[1], base[2])
                    # Four vertices of the axis-normal face at lower coord,
                    # enumerated in the *same cyclic order* the extractor uses
                    # for FACE_CORNERS (low side), so face_ambiguous sees the
                    # diagonal-opposite pairing rather than axis lexicographic.
                    if axis == 0:
                        offsets = ((0, 0, 0), (0, 1, 0),
                                   (0, 1, 1), (0, 0, 1))
                    elif axis == 1:
                        offsets = ((0, 0, 0), (1, 0, 0),
                                   (1, 0, 1), (0, 0, 1))
                    else:
                        offsets = ((0, 0, 0), (0, 0, 1),
                                   (1, 0, 1), (1, 0, 0))
                    verts = []
                    for du, dv, dw in offsets:
                        q = [base[0] + du, base[1] + dv, base[2] + dw]
                        verts.append(tuple(q))
                    vals = [grid.scalar(*v) for v in verts]
                    fins = [is_inside(v, isovalue) for v in vals]
                    if not any(fins):
                        continue
                    # Cyclic neighbours on the face quad (0-1-2-3-0).
                    cyclic = ((0, 1), (1, 2), (2, 3), (3, 0))
                    if face_ambiguous(fins):
                        if face_id not in face_cache:
                            face_cache[face_id] = face_decide(
                                vals, isovalue)
                        saddle_inside = face_cache[face_id]
                        ambiguous_audit.append(face_id)
                        # Diagonally opposite inside corners.
                        inside_verts = [verts[t] for t in range(4) if fins[t]]
                        a, b = inside_verts
                        if saddle_inside:
                            # Central region inside: the two inside corners
                            # connect through the saddle -> diagonal edge.
                            _add_edge(adj, a, b, face_id, True)
                        else:
                            # Saddle outside: each inside corner is isolated on
                            # this face; only along-edge adjacency survives.
                            for t, u in cyclic:
                                if fins[t] and fins[u]:
                                    _add_edge(adj, verts[t], verts[u],
                                              face_id, False)
                    else:
                        # Non-ambiguous: connectivity follows the face edges
                        # only (never a diagonal across the face interior).
                        for t, u in cyclic:
                            if fins[t] and fins[u]:
                                _add_edge(adj, verts[t], verts[u], face_id,
                                          False)
    return adj, sorted(set(ambiguous_audit))


def _add_edge(adj, a, b, face_id, gate):
    adj.setdefault(a, []).append((b, face_id, gate))
    adj.setdefault(b, []).append((a, face_id, gate))


def plan_probe(grid: Grid, isovalue: float,
               start: Tuple[int, int, int],
               goal: Tuple[int, int, int],
               face_cache: Optional[Dict] = None) -> ProbeResult:
    nx, ny, nz = grid.shape
    for name, pt in (("start", start), ("goal", goal)):
        i, j, k = pt
        if not (0 <= i < nx and 0 <= j < ny and 0 <= k < nz):
            raise ValueError(f"{name} outside grid")
        if not is_inside(grid.scalar(i, j, k), isovalue):
            raise ValueError(f"{name} {pt} is not inside at isovalue "
                             f"{isovalue} (scalar={grid.scalar(i, j, k)})")
    adj, ambiguous = build_inside_graph(grid, isovalue, face_cache)
    for v in (start, goal):
        adj.setdefault(v, [])

    prev: Dict[Tuple[int, int, int], Tuple] = {start: None}
    q = deque([start])
    blocked = []
    bottleneck = []
    while q:
        cur = q.popleft()
        if cur == goal:
            break
        for nbr, face_id, gate in adj.get(cur, []):
            if gate:
                bottleneck.append(face_id)
            if nbr not in prev:
                prev[nbr] = (cur, face_id)
                q.append(nbr)

    # Determine which ambiguous faces blocked moves: ambiguous faces where the
    # decider said "outside" and both diagonal inside vertices exist.
    nx2, ny2, nz2 = grid.shape
    for face_id in ambiguous:
        axis, fi, fj, fk = face_id
        if (face_cache or {}).get(face_id, False):
            continue
        blocked.append(face_id)

    reachable = goal in prev
    path: List[Tuple[int, int, int]] = []
    if reachable:
        node = goal
        while node is not None:
            path.append(node)
            link = prev[node]
            node = link[0] if link else None
        path.reverse()
    return ProbeResult(
        reachable=reachable,
        start=start,
        goal=goal,
        path=path,
        visited=len(prev),
        blocked_ambiguous_faces=sorted(set(blocked)),
        bottleneck_faces=sorted(set(bottleneck)),
    )
