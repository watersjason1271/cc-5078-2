"""Mesh export with baked adjacency and full provenance.

OBJ carries positions and the analytic normals.  The JSON sidecar carries the
edge adjacency, per-vertex provenance, degenerate/centroid flags, the face
asymptotic-decider decisions and per-cell patch counts.  Adjacency is computed
and frozen at export time; nothing is stitched at render time.
"""

import json
from collections import defaultdict
from typing import Dict, List, Tuple

from .extractor import Mesh
from .validate import _edge_key


def write_obj(mesh: Mesh, path: str) -> None:
    lines = ["# isosurface extractor output",
             f"# isovalue {mesh.isovalue!r}",
             f"# weld_tolerance {mesh.weld_tolerance!r}"]
    for v in mesh.vertices:
        lines.append(f"v {v.pos[0]:.9g} {v.pos[1]:.9g} {v.pos[2]:.9g}")
    for v in mesh.vertices:
        lines.append(f"vn {v.normal[0]:.9g} {v.normal[1]:.9g} "
                     f"{v.normal[2]:.9g}")
    for tri in mesh.triangles:
        a, b, c = (i + 1 for i in tri.verts)
        lines.append(f"f {a}//{a} {b}//{b} {c}//{c}")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def build_edge_adjacency(mesh: Mesh) -> Dict[str, List[List[int]]]:
    edge_tris: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for ti, tri in enumerate(mesh.triangles):
        a, b, c = tri.verts
        for e in ((a, b), (b, c), (c, a)):
            edge_tris[_edge_key(*e)].append(ti)
    manifold, boundary, nonmanifold = [], [], []
    for ek, tris in sorted(edge_tris.items()):
        record = [ek[0], ek[1], *tris]
        if len(tris) == 2:
            manifold.append(record)
        elif len(tris) == 1:
            boundary.append(record)
        else:
            nonmanifold.append(record)
    return {"manifold": manifold, "boundary": boundary,
            "nonmanifold": nonmanifold}


def write_json_sidecar(mesh: Mesh, path: str,
                       component_cells: List[List[int]]) -> None:
    adjacency = build_edge_adjacency(mesh)
    payload = {
        "isovalue": mesh.isovalue,
        "weld_tolerance": mesh.weld_tolerance,
        "grid_shape": list(mesh.grid_shape),
        "vertex_count": len(mesh.vertices),
        "triangle_count": len(mesh.triangles),
        "spatial_weld_merges": [list(m) for m in mesh.spatial_weld_merges],
        "dropped_duplicate_facets": [list(p) for p in mesh.duplicate_facets],
        "vertices": [
            {"id": i,
             "position": list(v.pos),
             "normal": list(v.normal),
             "source": v.source,
             "source_ref": list(v.source_ref),
             "on_domain_boundary": v.on_boundary}
            for i, v in enumerate(mesh.vertices)
        ],
        "triangles": [
            {"verts": list(t.verts), "cell": t.cell, "tetra": t.tetra,
             "sources": list(t.sources)}
            for t in mesh.triangles
        ],
        "edge_adjacency": adjacency,
        "components_cells": component_cells,
        "face_decisions": [
            {"face": list(k), "saddle_inside": v}
            for k, v in sorted(mesh.face_decisions.items())
        ],
        "body_critical": [
            {"cell": cid,
             "unit_point": list(crit[0]),
             "value": crit[1]}
            for cid, crit in sorted(mesh.body_critical.items())
        ],
        "tetra_patch_count": [
            {"tetra_key": key, "triangles": n}
            for key, n in sorted(mesh.tetra_patch_count.items()) if n > 0
        ],
    }
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)


def write_mesh(mesh: Mesh, base_path: str,
               component_cells: List[List[int]]) -> Tuple[str, str]:
    obj_path = base_path + ".obj"
    json_path = base_path + ".json"
    write_obj(mesh, obj_path)
    write_json_sidecar(mesh, json_path, component_cells)
    return obj_path, json_path
