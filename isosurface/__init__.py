"""Scalar-grid isosurface extractor with ambiguity-aware topology."""

from .extractor import Mesh, Triangle, Vertex, apply_weld, extract
from .fields import NeckField, SaddleField, SphereField
from .grid import Grid, make_rectilinear_grid, make_uniform_grid
from .probe import ProbeResult, plan_probe
from .validate import ValidationReport, analytic_error, validate

__all__ = [
    "Grid", "make_uniform_grid", "make_rectilinear_grid",
    "extract", "apply_weld", "Mesh", "Vertex", "Triangle",
    "SphereField", "SaddleField", "NeckField",
    "plan_probe", "ProbeResult",
    "validate", "ValidationReport", "analytic_error",
]
