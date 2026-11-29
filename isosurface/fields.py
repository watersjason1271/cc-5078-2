"""Analytic scalar fields with exact value and gradient (for verification)."""

import math
from dataclasses import dataclass
from typing import Tuple


class Field:
    def value(self, p: Tuple[float, float, float]) -> float:
        raise NotImplementedError

    def gradient(self, p: Tuple[float, float, float]
                 ) -> Tuple[float, float, float]:
        raise NotImplementedError


@dataclass
class SphereField(Field):
    """f = R^2 - |p - centre|^2 ; inside where f >= iso (positive inside)."""
    radius: float = 1.0
    centre: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    def value(self, p):
        d2 = sum((p[d] - self.centre[d]) ** 2 for d in range(3))
        return self.radius ** 2 - d2

    def gradient(self, p):
        return tuple(-2.0 * (p[d] - self.centre[d]) for d in range(3))

    def exact_isosurface_radius(self, isovalue: float) -> float:
        # f = iso -> r^2 = R^2 - iso
        return math.sqrt(max(0.0, self.radius ** 2 - isovalue))


@dataclass
class SaddleField(Field):
    """Hyperbolic paraboloid ``f = x^2 - y^2 + tilt*z``.

    With ``tilt=0`` every z-constant face is a planar saddle whose four
    corners alternate sign around the diagonal, producing genuine ambiguous
    cell faces that exercise the asymptotic decider.  A small optional tilt
    keeps the 3-D gradient non-degenerate.
    """
    scale: float = 1.0
    tilt: float = 0.0

    def value(self, p):
        x, y, z = p
        return self.scale * (x * x - y * y) + self.tilt * z

    def gradient(self, p):
        x, y, _ = p
        return (2.0 * self.scale * x, -2.0 * self.scale * y, self.tilt)


@dataclass
class NeckField(Field):
    """Two lobes joined by a narrow neck along the x-axis.

    f(x,y,z) = lobe1 + lobe2 - 1 where each lobe is a Gaussian-like bump.
    The neck cross-section is controlled by ``neck``.  At a high isovalue the
    neck pinches off (two components); at a low isovalue it stays open and the
    probe passes through.
    """
    lobe_centres: Tuple[float, float] = (-1.4, 1.4)
    neck: float = 2.2
    sigma: float = 0.85
    offset: float = 0.85

    def _bump(self, x, cx, r2):
        dx = x - cx
        return math.exp(-(dx * dx + self.neck * r2)
                        / (2 * self.sigma ** 2))

    def value(self, p):
        x, y, z = p
        r2 = y * y + z * z
        return (self._bump(x, self.lobe_centres[0], r2)
                + self._bump(x, self.lobe_centres[1], r2) - self.offset)

    def gradient(self, p):
        x, y, z = p
        r2 = y * y + z * z
        gx = gy = gz = 0.0
        for cx in self.lobe_centres:
            dx = x - cx
            b = self._bump(x, cx, r2)
            k = -1.0 / (2 * self.sigma ** 2)
            gx += b * (2.0 * k * dx)
            gy += b * (2.0 * k * self.neck * y)
            gz += b * (2.0 * k * self.neck * z)
        return (gx, gy, gz)

    def neck_centre_value(self) -> float:
        return self.value((0.0, 0.0, 0.0))
