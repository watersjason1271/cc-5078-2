"""Scalar rectilinear grid with non-uniform spacing and world transform.

A grid stores three coordinate *axes* rather than a cell size, so non-uniform
voxel spacing is represented exactly. Grid indices are never treated as real
space: every world position is obtained by indexing into the coordinate axes
(or interpolating between them).
"""

from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass(frozen=True)
class Grid:
    """Rectilinear scalar grid.

    ``values[i][j][k]`` is the scalar at vertex (i, j, k).  The axes give the
    world coordinate of each vertex along x, y, z and may be non-uniform.
    """

    xs: Tuple[float, ...]
    ys: Tuple[float, ...]
    zs: Tuple[float, ...]
    values: Tuple[Tuple[Tuple[float, ...], ...], ...]

    def __post_init__(self):
        nx, ny, nz = self.shape
        if len(self.xs) != nx or len(self.ys) != ny or len(self.zs) != nz:
            raise ValueError("axes length does not match values shape")
        for axis in (self.xs, self.ys, self.zs):
            if any(b <= a for a, b in zip(axis, axis[1:])):
                raise ValueError("coordinate axes must be strictly increasing")

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (len(self.values), len(self.values[0]), len(self.values[0][0]))

    @property
    def cell_count(self) -> Tuple[int, int, int]:
        nx, ny, nz = self.shape
        return (nx - 1, ny - 1, nz - 1)

    def scalar(self, i: int, j: int, k: int) -> float:
        return self.values[i][j][k]

    def world(self, i: int, j: int, k: int) -> Tuple[float, float, float]:
        return (self.xs[i], self.ys[j], self.zs[k])

    def total_cells(self) -> int:
        ncx, ncy, ncz = self.cell_count
        return ncx * ncy * ncz

    def cell_id(self, i: int, j: int, k: int) -> int:
        ncx, ncy, _ = self.cell_count
        return (i * ncy + j) * self.cell_count[2] + k

    def cell_ijk(self, cid: int) -> Tuple[int, int, int]:
        ncx, ncy, ncz = self.cell_count
        k = cid % ncz
        t = cid // ncz
        j = t % ncy
        i = t // ncy
        return i, j, k

    def vertex_id(self, i: int, j: int, k: int) -> int:
        nx, ny, nz = self.shape
        return (i * ny + j) * nz + k

    def vertex_ijk(self, vid: int) -> Tuple[int, int, int]:
        nx, ny, nz = self.shape
        k = vid % nz
        t = vid // nz
        j = t % ny
        i = t // ny
        return i, j, k

    # -- edge ids --------------------------------------------------------
    # Axis 0 = edge varying in x (fixed j,k), axis 1 varying in y, axis 2 z.
    def edge_id(self, axis: int, i: int, j: int, k: int) -> int:
        nx, ny, nz = self.shape
        base = 0
        if axis == 0:
            # (nx-1)*ny*nz edges
            return ((i * ny + j) * nz + k)
        base = (nx - 1) * ny * nz
        if axis == 1:
            return base + (i * (ny - 1) + j) * nz + k
        base += nx * (ny - 1) * nz
        return base + (i * ny + j) * (nz - 1) + k

    def total_edges(self) -> int:
        nx, ny, nz = self.shape
        return ((nx - 1) * ny * nz
                + nx * (ny - 1) * nz
                + nx * ny * (nz - 1))


def make_uniform_grid(
    values: Sequence[Sequence[Sequence[float]]],
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Grid:
    xs = tuple(origin[0] + i * spacing[0] for i in range(len(values)))
    ys = tuple(origin[1] + j * spacing[1] for j in range(len(values[0])))
    zs = tuple(origin[2] + k * spacing[2] for k in range(len(values[0][0])))
    return Grid(xs, ys, zs, tuple(tuple(tuple(row) for row in plane)
                                  for plane in values))


def make_rectilinear_grid(
    values: Sequence[Sequence[Sequence[float]]],
    xs: Sequence[float],
    ys: Sequence[float],
    zs: Sequence[float],
) -> Grid:
    return Grid(tuple(xs), tuple(ys), tuple(zs),
                tuple(tuple(tuple(row) for row in plane) for plane in values))
