"""Sample analytic fields onto (possibly non-uniform) rectilinear grids."""

from typing import Sequence, Tuple

from .fields import Field
from .grid import Grid, make_rectilinear_grid, make_uniform_grid


def sample_field(field: Field, xs: Sequence[float], ys: Sequence[float],
                 zs: Sequence[float]) -> Grid:
    values = [[[field.value((x, y, z)) for z in zs] for y in ys] for x in xs]
    return make_rectilinear_grid(values, xs, ys, zs)


def uniform_axes(lo: float, hi: float, n: int) -> Tuple[float, ...]:
    if n < 2:
        raise ValueError("need at least two samples per axis")
    step = (hi - lo) / (n - 1)
    return tuple(lo + i * step for i in range(n))


def nonuniform_axes(lo: float, hi: float, n: int,
                    cluster: float = 0.6) -> Tuple[float, ...]:
    """Monotone non-uniform axis clustered toward the centre.

    Uses a smooth monotone remap ``t -> (t**p adjusted symmetrically)`` so the
    spacing is always strictly increasing then decreasing (no repeated coords).
    Spacing is derived purely in world coordinates; indices are never positions.
    """
    if n < 2:
        raise ValueError("need at least two samples per axis")
    p = 1.0 + cluster  # >1: denser near the centre after symmetrization
    raw = []
    for i in range(n):
        t = i / (n - 1)
        # symmetric monotone warp around t=0.5
        if t <= 0.5:
            w = 0.5 * (2.0 * t) ** p
        else:
            w = 1.0 - 0.5 * (2.0 * (1.0 - t)) ** p
        raw.append(w)
    span = raw[-1] - raw[0]
    return tuple(lo + (r / span) * (hi - lo) for r in raw)


import math  # noqa: E402  (kept after helpers to preserve reading order)

math_sin = math.sin
math_pi = math.pi


def sample_uniform(field: Field, n: int, lo: float, hi: float) -> Grid:
    axes = uniform_axes(lo, hi, n)
    return sample_field(field, axes, axes, axes)


def sample_nonuniform(field: Field, n: int, lo: float, hi: float) -> Grid:
    axes = nonuniform_axes(lo, hi, n)
    return sample_field(field, axes, axes, axes)
