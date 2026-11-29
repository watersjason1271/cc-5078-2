"""Deterministic rules for threshold comparisons, interpolation and ambiguity.

Nothing here is randomized.  When a value lies exactly on the threshold the
same convention is applied by every cell, so adjacent cells cannot disagree.

Fixed conventions
-----------------
* A grid vertex is *inside* when ``scalar >= isovalue`` (equality -> inside).
* An edge *crosses* only when the two endpoints have different inside status.
  An edge whose two endpoints are both exactly on the surface is therefore a
  degenerate edge: it produces no intersection and no link.
* An edge with one endpoint exactly on the threshold crosses at that endpoint
  (interpolation parameter exactly 0 or 1); the resulting point is welded to
  the grid vertex, never duplicated.
* Interpolation uses world coordinates (the grid axes), so non-uniform spacing
  is respected.  Grid indices are never used as positions.
"""

from typing import Optional, Sequence, Tuple

from .topology import FACE_CORNERS

# Absolute tolerance used only for the optional *spatial* weld pass.  The
# primary weld is exact and topological (by grid edge id); this tolerance never
# decides topology, it only merges points already guaranteed identical.
WELD_TOL = 1.0e-9


def is_inside(value: float, isovalue: float) -> bool:
    return value >= isovalue


def edge_crosses(va: float, vb: float, isovalue: float) -> bool:
    return is_inside(va, isovalue) != is_inside(vb, isovalue)


def interp_param(va: float, vb: float, isovalue: float) -> float:
    """Parameter t in [0,1] of the surface point along an edge."""
    denom = vb - va
    if denom == 0.0:
        # Degenerate edge (equal endpoints): no unique crossing; clamp to 0.
        return 0.0
    t = (isovalue - va) / denom
    if t < 0.0:
        return 0.0
    if t > 1.0:
        return 1.0
    return t


def lerp(pa: Sequence[float], pb: Sequence[float], t: float
         ) -> Tuple[float, float, float]:
    return tuple(pa[d] + t * (pb[d] - pa[d]) for d in range(3))


# ---------------------------------------------------------------------------
# Face ambiguity: bilinear asymptotic decider (Nielson & Hamann).
# ---------------------------------------------------------------------------

def bilinear_saddle(corner_vals: Sequence[float]
                    ) -> Optional[Tuple[float, float, float]]:
    """Saddle point of the bilinear interpolant on a quad.

    Corner order matches FACE_CORNERS (cyclic).  Returns (u, v, value) in unit
    face coordinates, or None when the gradients are parallel (no unique
    interior saddle).
    """
    f00, f10, f11, f01 = corner_vals  # corners c0..c3 of the face
    a = f00
    b = f10 - f00
    c = f01 - f00
    d = f11 - f10 - f01 + f00
    # f(u,v) = a + b u + c v + d u v
    # df/du = b + d v = 0 -> v = -b/d ; df/dv = c + d u = 0 -> u = -c/d
    if d == 0.0:
        return None
    u = -c / d
    v = -b / d
    if not (0.0 < u < 1.0 and 0.0 < v < 1.0):
        return None
    val = a + b * u + c * v + d * u * v
    return u, v, val


def face_ambiguous(corner_inside: Sequence[bool]) -> bool:
    """A face is ambiguous when inside corners are diagonally opposite."""
    c = corner_inside
    diag_a = c[0] == c[2]
    diag_b = c[1] == c[3]
    return diag_a and diag_b and c[0] != c[1]


def face_decide(corner_vals: Sequence[float], isovalue: float) -> bool:
    """Asymptotic decider for an ambiguous face.

    Returns True when the saddle value is above the isovalue (the central
    region belongs with the inside corners -> pair the two inside-corner
    boundary points together).  Returns False when it is below.  Exact ties are
    resolved by a fixed rule derived from the face's own values, so the two
    cells sharing the face always reach the identical decision.
    """
    saddle = bilinear_saddle(corner_vals)
    if saddle is None:
        # Degenerate/parallel-gradient face: fixed deterministic fallback based
        # on the average of the four corners (same on both sharing cells).
        return sum(corner_vals) / 4.0 >= isovalue
    val = saddle[2]
    if val > isovalue:
        return True
    if val < isovalue:
        return False
    # Exact tie (saddle lies on the surface): the bilinear saddle sits exactly
    # on the isovalue, so both pairings are geometrically valid in the limit.
    # Any deterministic rule is acceptable *provided both cells sharing the
    # face reach it*, i.e. it must be invariant under the face's cyclic
    # relabeling.  Comparing ``corner_vals[0]+[2]`` with ``[1]+[3]`` is not
    # (a rotation swaps the two diagonals and flips the result).  Group by the
    # inside/outside classification instead: the inside set is the same in
    # every relabeling because the four physical corner values are identical.
    inside = [v for v in corner_vals if v >= isovalue]
    outside = [v for v in corner_vals if v < isovalue]
    inside_sum = sum(inside)
    outside_sum = sum(outside)
    if inside_sum != outside_sum:
        return inside_sum > outside_sum
    # Perfectly symmetric tie: pick the inside pairing by fixed convention.
    return True


# ---------------------------------------------------------------------------
# Body ambiguity: interior critical point of the trilinear interpolant.
# ---------------------------------------------------------------------------

def trilinear_critical(values8: Sequence[float]
                       ) -> Optional[Tuple[Tuple[float, float, float], float]]:
    """Interior critical point of the trilinear interpolant in a cell.

    Solves the three coupled gradient equations by fixed-point/Newton
    iteration from the cell centre.  Deterministic (single seed, fixed
    iteration cap).  Returns ((x,y,z) in unit cube, value) or None if no
    critical point converges strictly inside the cell.
    """
    # Coefficients of f(x,y,z)=sum c_{ijk} x^i y^j z^k via corner expansion.
    # Use the standard trilinear Bernstein-like form from corner values.
    f = list(values8)
    # f = a0 + ax x + ay y + az z + axy xy + axz xz + ayz yz + axyz xyz
    a0 = f[0]
    ax = f[1] - f[0]
    ay = f[3] - f[0]
    az = f[4] - f[0]
    axy = f[2] - f[1] - f[3] + f[0]
    axz = f[5] - f[1] - f[4] + f[0]
    ayz = f[7] - f[3] - f[4] + f[0]
    axyz = f[6] - f[2] - f[5] + f[1] - f[7] + f[3] + f[4] - f[0]

    def func(p):
        x, y, z = p
        gx = ax + axy * y + axz * z + axyz * y * z
        gy = ay + axy * x + ayz * z + axyz * x * z
        gz = az + axz * x + ayz * y + axyz * x * y
        return (gx, gy, gz)

    def jac(p):
        x, y, z = p
        return ((0.0, axy + axyz * z, axz + axyz * y),
                (axy + axyz * z, 0.0, ayz + axyz * x),
                (axz + axyz * y, ayz + axyz * x, 0.0))

    x = y = z = 0.5
    for _ in range(64):
        g = func((x, y, z))
        j = jac((x, y, z))
        # Solve J * delta = -g via explicit 3x3 inverse (Cramer).
        det = (j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1])
               - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0])
               + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0]))
        if abs(det) < 1e-15:
            return None
        neg = tuple(-v for v in g)

        def cofactor(r: int, c: int) -> float:
            rows = [t for t in range(3) if t != r]
            cols = [t for t in range(3) if t != c]
            minor = ((j[rows[0]][cols[0]] * j[rows[1]][cols[1]])
                     - (j[rows[0]][cols[1]] * j[rows[1]][cols[0]]))
            return minor * (-1.0 if (r + c) % 2 else 1.0)

        # Cramer's rule: replace each column in turn with the RHS.
        delta = []
        for c in range(3):
            num = 0.0
            for r in range(3):
                num += cofactor(r, c) * neg[r]
            delta.append(num / det)
        dx, dy, dz = delta
        # Damped step to stay inside the unit cube.
        step = 1.0
        for _ in range(20):
            nx = x + step * dx
            ny = y + step * dy
            nz = z + step * dz
            if 1e-9 < nx < 1 - 1e-9 and 1e-9 < ny < 1 - 1e-9 and 1e-9 < nz < 1 - 1e-9:
                break
            step *= 0.5
        else:
            return None
        x, y, z = nx, ny, nz
        if abs(dx) < 1e-12 and abs(dy) < 1e-12 and abs(dz) < 1e-12:
            break
    g = func((x, y, z))
    if max(abs(v) for v in g) > 1e-8:
        return None
    val = (a0 + ax * x + ay * y + az * z + axy * x * y + axz * x * z
           + ayz * y * z + axyz * x * y * z)
    return (x, y, z), val


def face_corner_values(cell_values: Sequence[float], face: int
                       ) -> Tuple[float, float, float, float]:
    return tuple(cell_values[c] for c in FACE_CORNERS[face])
