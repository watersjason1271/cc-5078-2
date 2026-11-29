"""Deterministic isosurface defect fixtures.

Each fixture is a hand-built scalar grid (not a sampled smooth field) chosen so
that a specific known failure mode of a naive extractor is *forced*, and so the
correct behaviour is unambiguous.  They are the minimal reproductions used by
the regression tests and by the kernel-driven viewer; they are intentionally
small enough to inspect by hand.

Why hand-built sign fields
--------------------------
Smooth analytic fields almost never land exactly on a threshold at a grid
vertex, and they almost never put a whole tetrahedral face exactly in the
level set.  The defects we guard against only appear on those exact
coincidences, so they must be constructed rather than sampled.

Fixed conventions (see :mod:`isosurface.rules`)
-----------------------------------------------
* inside iff ``scalar >= isovalue`` (equality is inside);
* an edge crosses only when endpoint inside-flags differ;
* corner order follows :data:`isosurface.topology.CORNER_DELTA`.
"""

from dataclasses import dataclass
from typing import Tuple

from .grid import Grid, make_uniform_grid

# Local corner -> (dx, dy, dz); duplicated here to keep the fixture literal
# readable without importing the table into every call site.
# 0:(0,0,0) 1:(1,0,0) 2:(1,1,0) 3:(0,1,0)
# 4:(0,0,1) 5:(1,0,1) 6:(1,1,1) 7:(0,1,1)
CORNER_ORDER = (
    (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
    (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
)


@dataclass(frozen=True)
class Fixture:
    name: str
    grid: Grid
    isovalue: float
    description: str
    # What a *correct* extraction must satisfy.
    expected_components: int
    expected_cracks: int
    expected_duplicate_triangles: int = 0
    expected_nonmanifold: int = 0


def _cell_from_corners(corner_values) -> Grid:
    """One-cell (2x2x2) grid whose eight corner values are given in the
    canonical CORNER_ORDER."""
    values = [[[0.0] * 2 for _ in range(2)] for _ in range(2)]
    for corner, value in enumerate(corner_values):
        dx, dy, dz = CORNER_ORDER[corner]
        values[dx][dy][dz] = value
    return make_uniform_grid(values)


def duplicate_facet_fixture() -> Fixture:
    """A tetrahedron face lies exactly *in* the level set.

    Corners 0:(0,0,0), 6:(1,1,1) and 7:(0,1,1) are exactly on the isovalue and
    all other corners are outside.  The shared triangle (0,6,7) is a face of
    two tetrahedra, so both emit it: without a facet-ownership rule the mesh
    contains the identical triangle twice, which the validator reports as a
    duplicate and as a non-manifold edge.

    Correct output: the single on-surface triangle is emitted once; no
    duplicate and no non-manifold edge remain.
    """
    grid = _cell_from_corners(
        (0.0, -1.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0))
    return Fixture(
        name="duplicate_facet",
        grid=grid,
        isovalue=0.0,
        description="tetra face lying in the level set; must be emitted once",
        expected_components=1,
        expected_cracks=0,
    )


def on_surface_plane_fixture() -> Fixture:
    """An entire interior grid plane sits exactly on the isovalue.

    Every vertex of the plane i == 1 has scalar 0 == isovalue, the neighbouring
    planes are outside.  The level set is the plane itself, a degenerate
    zero-thickness sheet triangulated edge-on.  A naive extractor emits each
    shared on-surface facet twice per pair of adjacent cells, producing a run
    of duplicate and non-manifold edges.

    Correct output: 8 triangles (a 2x2 strip), one connected component, no
    duplicate triangles, no non-manifold edges, no interior cracks.
    """
    n = 3
    values = [[[-1.0] * n for _ in range(n)] for _ in range(n)]
    for j in range(n):
        for k in range(n):
            values[1][j][k] = 0.0
    grid = make_uniform_grid(values)
    return Fixture(
        name="on_surface_plane",
        grid=grid,
        isovalue=0.0,
        description="interior grid plane exactly on isovalue",
        expected_components=1,
        expected_cracks=0,
    )


def z_ambiguous_face_fixture() -> Fixture:
    """A single z-normal interior face is diagonally ambiguous.

    The four corners of the z == 1 plane at (x,y) in {0,1}^2 alternate
    inside/outside around the face, which is exactly the diagonal pattern the
    bilinear asymptotic decider exists to resolve.  The old FACE_CORNERS table
    listed the z faces with the wrong corner sets, so the extractor never
    recorded a decision for any z-normal ambiguous face; the old probe likewise
    enumerated an x-y face for axis 2.  This fixture forces that case.

    Correct output: exactly one recorded face decision, on axis 2.
    """
    n = 3
    values = [[[-1.0] * n for _ in range(n)] for _ in range(n)]
    values[0][0][1] = 1.0
    values[1][0][1] = -1.0
    values[1][1][1] = 1.0
    values[0][1][1] = -1.0
    grid = make_uniform_grid(values)
    return Fixture(
        name="z_ambiguous_face",
        grid=grid,
        isovalue=0.0,
        description="diagonally ambiguous z-normal face (axis 2 decider)",
        expected_components=1,
        expected_cracks=0,
    )


def decider_tie_grid() -> Grid:
    """Grid whose every ambiguous face has its bilinear saddle exactly on the
    isovalue (a pure checkerboard).  Used to check that the decider's tie-break
    is invariant under the cyclic relabelling the two sharing cells apply."""
    n = 4
    values = [[[(1.0 if (i + j + k) % 2 == 0 else -1.0)
                for k in range(n)] for j in range(n)] for i in range(n)]
    return make_uniform_grid(values)


def all_fixtures() -> Tuple[Fixture, ...]:
    return (
        duplicate_facet_fixture(),
        on_surface_plane_fixture(),
        z_ambiguous_face_fixture(),
    )
