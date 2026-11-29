"""Computed mesh validation: adjacency, cracks, degeneracies, components.

Every check is numerical/topological and produces the cell ids responsible.
No inspection relies on rendering or screenshots.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from .extractor import Mesh, Triangle, _cross, _dot, _sub


@dataclass
class ValidationReport:
    vertex_count: int
    triangle_count: int
    manifold_edges: int
    boundary_edges: List[Tuple[int, int]]
    boundary_edge_cells: List[List[int]]
    nonmanifold_edges: List[Tuple[int, int]]
    nonmanifold_edge_cells: List[List[int]]
    degenerate_triangles: List[int]
    duplicate_triangles: List[Tuple[int, int]]
    components: List[List[int]]          # triangle indices per component
    component_cells: List[List[int]]
    flipped_triangles: List[int]
    cracks: List[Tuple[Tuple[int, int], List[int]]]
    # Interior boundary edges that are the open rim of a degenerate all-on-grid-
    # vertex patch (a tetra face lying exactly in the level set), not a hole
    # between two cells that should meet.  Reported separately so a genuine
    # crack is never hidden by the degenerate sheet.
    membrane_edges: List[Tuple[int, int]] = field(default_factory=list)

    @property
    def crack_free(self) -> bool:
        # A closed surface has no boundary edges in the interior; boundary
        # edges that lie on the domain border are expected for open surfaces.
        return not self.cracks and not self.nonmanifold_edges

    def summary(self) -> str:
        lines = [
            f"vertices={self.vertex_count} triangles={self.triangle_count}",
            f"manifold edges={self.manifold_edges}",
            f"boundary edges={len(self.boundary_edges)} "
            f"(interior cracks={len(self.cracks)}, "
            f"on-surface rims={len(self.membrane_edges)})",
            f"non-manifold edges={len(self.nonmanifold_edges)}",
            f"degenerate triangles={len(self.degenerate_triangles)}",
            f"duplicate triangles={len(self.duplicate_triangles)}",
            f"connected components={len(self.components)}",
            f"flipped triangles={len(self.flipped_triangles)}",
            f"crack-free (interior sealed)={self.crack_free}",
        ]
        return "\n".join(lines)


def _edge_key(a: int, b: int) -> Tuple[int, int]:
    return (a, b) if a < b else (b, a)


def validate(mesh: Mesh, domain_boundary_vertices: Sequence[bool]
             ) -> ValidationReport:
    edge_tris: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    edge_cells: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    degenerate: List[int] = []
    seen_tris: Dict[frozenset, int] = {}
    duplicates: List[Tuple[int, int]] = []
    flipped: List[int] = []

    for ti, tri in enumerate(mesh.triangles):
        a, b, c = tri.verts
        if len({a, b, c}) < 3:
            degenerate.append(ti)
        key = frozenset(tri.verts)
        if key in seen_tris:
            duplicates.append((seen_tris[key], ti))
        else:
            seen_tris[key] = ti
        for e in ((a, b), (b, c), (c, a)):
            ek = _edge_key(*e)
            edge_tris[ek].append(ti)
            edge_cells[ek].append(tri.cell)
        # orientation sanity: normal should oppose gradient (recorded normal
        # already points to lower values); check geometric vs stored normal.
        pa = mesh.vertices[a].pos
        pb = mesh.vertices[b].pos
        pc = mesh.vertices[c].pos
        gn = _cross(_sub(pb, pa), _sub(pc, pa))
        sn = tuple(sum(mesh.vertices[v].normal[d] for v in tri.verts)
                   for d in range(3))
        if _dot(gn, sn) < 0.0:
            flipped.append(ti)

    boundary, boundary_cells = [], []
    nonmanifold, nonmanifold_cells = [], []
    manifold = 0
    cracks: List[Tuple[Tuple[int, int], List[int]]] = []
    membrane: List[Tuple[int, int]] = []
    for ek, tris in edge_tris.items():
        if len(tris) == 2:
            manifold += 1
        elif len(tris) == 1:
            boundary.append(ek)
            cells = sorted(set(edge_cells[ek]))
            boundary_cells.append(cells)
            # An interior boundary edge (both endpoints off the domain border)
            # is either the rim of a degenerate on-surface patch or a genuine
            # crack between cells.  A tetra face lying exactly in the level set
            # contributes a triangle whose three vertices are all grid
            # vertices; its single-incident rim is not a hole.  Anything else
            # is a real crack and stays reported as one.
            if not domain_boundary_vertices[ek[0]] and not \
                    domain_boundary_vertices[ek[1]]:
                tri = mesh.triangles[tris[0]]
                if all(mesh.vertices[v].source == "grid-vertex"
                       for v in tri.verts):
                    membrane.append(ek)
                else:
                    cracks.append((ek, cells))
        else:
            nonmanifold.append(ek)
            nonmanifold_cells.append(sorted(set(edge_cells[ek])))

    components, component_cells = _triangle_components(mesh.triangles)

    return ValidationReport(
        vertex_count=len(mesh.vertices),
        triangle_count=len(mesh.triangles),
        manifold_edges=manifold,
        boundary_edges=boundary,
        boundary_edge_cells=boundary_cells,
        nonmanifold_edges=nonmanifold,
        nonmanifold_edge_cells=nonmanifold_cells,
        degenerate_triangles=degenerate,
        duplicate_triangles=duplicates,
        components=components,
        component_cells=component_cells,
        flipped_triangles=flipped,
        cracks=cracks,
        membrane_edges=membrane,
    )


def _triangle_components(tris: Sequence[Triangle]
                         ) -> Tuple[List[List[int]], List[List[int]]]:
    parent: Dict[int, int] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    vert_tris: Dict[int, List[int]] = defaultdict(list)
    for ti, tri in enumerate(tris):
        find(ti)
        for v in tri.verts:
            for other in vert_tris[v]:
                union(ti, other)
            vert_tris[v].append(ti)

    groups: Dict[int, List[int]] = defaultdict(list)
    for ti in range(len(tris)):
        groups[find(ti)].append(ti)
    comps = list(groups.values())
    comp_cells = [sorted({tris[t].cell for t in comp}) for comp in comps]
    return comps, comp_cells


# ---------------------------------------------------------------------------
# Surface-to-analytic-field error
# ---------------------------------------------------------------------------

def analytic_error(mesh: Mesh, field, samples_per_edge: int = 4
                   ) -> Dict[str, float]:
    """Sample triangle interiors and evaluate |f(position) - isovalue|.

    ``field.value(world_xyz)`` must be the analytic scalar function.  Also
    measures the angle between stored normals and -grad f (degrees).
    """
    max_val = 0.0
    sum_val = 0.0
    n = 0
    max_angle = 0.0
    for tri in mesh.triangles:
        p = [mesh.vertices[v].pos for v in tri.verts]
        for a in range(samples_per_edge + 1):
            for b in range(samples_per_edge + 1 - a):
                c = samples_per_edge - a - b
                wa, wb, wc = (a / samples_per_edge, b / samples_per_edge,
                              c / samples_per_edge)
                pt = tuple(wa * p[0][d] + wb * p[1][d] + wc * p[2][d]
                           for d in range(3))
                err = abs(field.value(pt) - mesh.isovalue)
                max_val = max(max_val, err)
                sum_val += err
                n += 1
        g = field.gradient(tri_centroid(mesh, tri))
        gn = (g[0], g[1], g[2])
        sn = mesh.vertices[tri.verts[0]].normal
        import math
        dot = _dot(sn, tuple(-x for x in gn))
        na = _dot(sn, sn) ** 0.5
        nb = _dot(gn, gn) ** 0.5
        if na > 0 and nb > 0:
            cosang = max(-1.0, min(1.0, dot / (na * nb)))
            max_angle = max(max_angle, math.degrees(math.acos(cosang)))
    return {"max_abs_field_error": max_val,
            "mean_abs_field_error": sum_val / max(1, n),
            "max_normal_angle_deg": max_angle}


def tri_centroid(mesh: Mesh, tri: Triangle) -> Tuple[float, float, float]:
    pts = [mesh.vertices[v].pos for v in tri.verts]
    return tuple(sum(p[d] for p in pts) / 3.0 for d in range(3))
