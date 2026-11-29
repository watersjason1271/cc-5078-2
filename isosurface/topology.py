"""Fixed Marching-Cubes local topology tables.

Conventions (local corner index -> (dx, dy, dz) with dx in {0,1}):

    0:(0,0,0) 1:(1,0,0) 2:(1,1,0) 3:(0,1,0)
    4:(0,0,1) 5:(1,0,1) 6:(1,1,1) 7:(0,1,1)

Edges connect corners whose local indices differ in exactly one bit.
Each face lists its four corners in cyclic order; consecutive corners (and the
last-to-first pair) share an edge, which is what makes these cycles usable for
linking edge-intersection points.
"""

from typing import Dict, List, Tuple

CORNER_DELTA: Tuple[Tuple[int, int, int], ...] = (
    (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
    (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
)

# edge index -> (corner a, corner b), differs in exactly one bit.
EDGE_VERTS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)

# Which local axis an edge varies along (0=x,1=y,2=z) and the fixed (i,j,k)
# offset of the edge's lower corner inside the cell.
EDGE_AXIS: Tuple[int, ...] = (
    0, 1, 0, 1,
    0, 1, 0, 1,
    2, 2, 2, 2,
)

# face normal axis and sign -> (axis, sign)
# Faces: x-low, x-high, y-low, y-high, z-low, z-high.
FACE_DEFS: Tuple[Tuple[int, int], ...] = (
    (0, -1), (0, +1), (1, -1), (1, +1), (2, -1), (2, +1),
)
FACE_CORNERS: Tuple[Tuple[int, int, int, int], ...] = (
    (0, 3, 7, 4),  # x low  (i = 0)
    (1, 5, 6, 2),  # x high (i = 1)
    (0, 1, 5, 4),  # y low  (j = 0)
    (3, 2, 6, 7),  # y high (j = 1)
    (0, 1, 2, 3),  # z low  (k = 0)
    (4, 5, 6, 7),  # z high (k = 1)
)

# Map (corner a, corner b) -> local edge index, for quick link construction.
EDGE_LOOKUP: Dict[frozenset, int] = {
    frozenset(pair): e for e, pair in enumerate(EDGE_VERTS)
}


def edge_between_corners(a: int, b: int) -> int:
    return EDGE_LOOKUP[frozenset((a, b))]


def face_edges(face: int) -> Tuple[int, ...]:
    """Local edge indices around a face in the same cyclic order."""
    corners = FACE_CORNERS[face]
    n = len(corners)
    return tuple(edge_between_corners(corners[t], corners[(t + 1) % n])
                 for t in range(n))


# Global edge axis for each local edge (see EDGE_AXIS) and the local corner
# whose (dx,dy,dz) gives the fixed coordinates of that global edge.
EDGE_FIXED_CORNER: Tuple[int, ...] = (
    0,  # e0 x-edge fixed at (0,0,0)
    1,  # e1 y-edge fixed at (1,0,0)
    3,  # e2 x-edge fixed at (0,1,0)
    0,  # e3 y-edge fixed at (0,0,0)
    4,  # e4 x-edge
    5,  # e5 y-edge
    7,  # e6 x-edge
    4,  # e7 y-edge
    0,  # e8 z-edge fixed (0,0,0)
    1,  # e9 z-edge fixed (1,0,0)
    2,  # e10 z-edge fixed (1,1,0)
    3,  # e11 z-edge fixed (0,1,0)
)
