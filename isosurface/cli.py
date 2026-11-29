"""Command-line driver and end-to-end demonstration scenarios."""

import argparse
import json
import os
from typing import Dict, List, Tuple

from . import meshio
from .extractor import apply_weld, extract
from .fields import NeckField, SaddleField, SphereField
from .probe import plan_probe
from .sampling import sample_nonuniform, sample_uniform
from .validate import analytic_error, validate
from .viewer import render_png, write_html_viewer


def run_extraction(grid, isovalue, out_base, field=None,
                   do_render=True) -> Dict:
    mesh = extract(grid, isovalue)
    apply_weld(mesh)
    report = validate(mesh, [v.on_boundary for v in mesh.vertices])
    error = (analytic_error(mesh, field) if field is not None
             else None)
    obj, js = meshio.write_mesh(
        mesh, out_base, report.component_cells)
    png = None
    if do_render:
        png = out_base + ".png"
        render_png(mesh, png)
    result = {
        "obj": obj, "json": js, "png": png,
        "report": report.summary(),
        "cracks": [{"edge": list(e), "cells": c}
                   for e, c in report.cracks],
        "nonmanifold": [{"edge": list(e), "cells": c}
                        for e, c in zip(report.nonmanifold_edges,
                                        report.nonmanifold_edge_cells)],
        "degenerate_triangles": report.degenerate_triangles,
        "components": len(report.components),
        "component_cells": report.component_cells,
        "analytic_error": error,
        "face_decisions_count": len(mesh.face_decisions),
        "body_critical_count": len(mesh.body_critical),
        "weld_merges": [list(m) for m in mesh.spatial_weld_merges],
    }
    return {"mesh": mesh, "report": report, "error": error, "result": result}


def scenario_sphere(outdir: str) -> List[Dict]:
    field = SphereField(radius=1.6)
    grid = sample_uniform(field, n=20, lo=-2.2, hi=2.2)
    outputs = []
    for iso in (-0.6, 0.0, 0.8):
        base = os.path.join(outdir, f"sphere_iso{iso:+.2f}")
        outputs.append(run_extraction(grid, iso, base, field))
    return outputs


def scenario_saddle(outdir: str) -> List[Dict]:
    field = SaddleField(scale=1.0)
    # Non-uniform spacing to prove world transforms are honored.
    grid = sample_nonuniform(field, n=18, lo=-2.0, hi=2.0)
    outputs = []
    for iso in (-0.5, 0.0, 0.5):
        base = os.path.join(outdir, f"saddle_iso{iso:+.2f}")
        outputs.append(run_extraction(grid, iso, base, field))
    return outputs


def _nearest_inside_vertex(grid, world_target, isovalue):
    """Grid vertex closest to a world point that is inside at the isovalue."""
    from isosurface.rules import is_inside
    nx, ny, nz = grid.shape
    best = None
    best_d = float("inf")
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if not is_inside(grid.scalar(i, j, k), isovalue):
                    continue
                p = grid.world(i, j, k)
                d = sum((p[d] - world_target[d]) ** 2 for d in range(3))
                if d < best_d:
                    best_d, best = d, (i, j, k)
    if best is None:
        raise ValueError(f"no inside vertex near {world_target}")
    return best


def scenario_neck(outdir: str) -> Tuple[List[Dict], Dict]:
    field = NeckField()
    grid = sample_uniform(field, n=26, lo=-2.6, hi=2.6)
    outputs = []
    probe_summary = {}
    for iso in (-0.40, 0.05):
        base = os.path.join(outdir, f"neck_iso{iso:+.2f}")
        ext = run_extraction(grid, iso, base, field)
        outputs.append(ext)
        # Pick start/exit vertices actually inside each lobe at this iso.
        start = _nearest_inside_vertex(
            grid, (field.lobe_centres[0], 0.0, 0.0), iso)
        goal = _nearest_inside_vertex(
            grid, (field.lobe_centres[1], 0.0, 0.0), iso)
        probe = plan_probe(grid, iso, start, goal,
                           face_cache=dict(ext["mesh"].face_decisions))
        probe_summary[f"iso{iso:+.2f}"] = {
            "start": list(start),
            "goal": list(goal),
            "reachable": probe.reachable,
            "path_length": len(probe.path),
            "visited_vertices": probe.visited,
            "blocked_ambiguous_faces": [list(f)
                                        for f in probe.blocked_ambiguous_faces],
            "bottleneck_faces": [list(f)
                                 for f in probe.bottleneck_faces],
            "path": [list(p) for p in probe.path],
        }
    return outputs, probe_summary


def scenario_exact_threshold(outdir: str) -> Dict:
    """Field where a grid vertex lies exactly on the isovalue.

    The isovalue is taken from an interior grid vertex, so that vertex is
    exactly on the surface (tests the equality/degenerate-edge rules) while the
    isosurface still cuts many surrounding cells and produces a real mesh.
    """
    field = SphereField(radius=1.5)
    grid = sample_uniform(field, n=15, lo=-2.0, hi=2.0)
    iso = grid.scalar(9, 9, 9)
    ext = run_extraction(grid, iso,
                         os.path.join(outdir, "exact_threshold"), field)
    # Record which grid vertices sit exactly on the threshold for auditing.
    on_surface = [
        [i, j, k]
        for i in range(grid.shape[0])
        for j in range(grid.shape[1])
        for k in range(grid.shape[2])
        if grid.scalar(i, j, k) == iso
    ]
    ext["result"]["grid_vertices_exactly_on_iso"] = on_surface
    return ext["result"]


def scenario_ambiguity(outdir: str) -> Tuple[List[Dict], Dict]:
    """Deterministic checkerboard exercising the face asymptotic decider.

    Sign = (-1)^(i+j+k) makes every interior cell face diagonally ambiguous in
    cyclic order, so both decider outcomes occur and are recorded; the probe
    graph is built from the exact same decisions.  No analytic field error is
    computed (the input is a hand-built sign field, not a smooth function).
    """
    from isosurface.grid import make_uniform_grid
    from isosurface.probe import build_inside_graph
    n = 6
    values = [
        [[(1.0 if (i + j + k) % 2 == 0 else -1.0) for k in range(n)]
         for j in range(n)]
        for i in range(n)
    ]
    grid = make_uniform_grid(values)
    base = os.path.join(outdir, "ambiguity_checkerboard")
    ext = run_extraction(grid, 0.0, base, field=None)
    mesh = ext["mesh"]
    _, ambiguous = build_inside_graph(grid, 0.0, dict(mesh.face_decisions))
    outcomes = {True: 0, False: 0}
    for decision in mesh.face_decisions.values():
        outcomes[decision] += 1
    audit = {
        "grid": [n, n, n],
        "isovalue": 0.0,
        "face_decisions_total": len(mesh.face_decisions),
        "decisions_saddle_inside": outcomes[True],
        "decisions_saddle_outside": outcomes[False],
        "probe_ambiguous_faces": len(ambiguous),
        "crack_free": ext["report"].crack_free,
        "nonmanifold_edges": len(ext["report"].nonmanifold_edges),
        "components": len(ext["report"].components),
        "component_cells": ext["report"].component_cells,
    }
    return [ext], audit


def scenario_fixtures(outdir: str) -> Dict:
    """Run every hand-built defect fixture through the real kernel.

    Each fixture encodes a known naive-extractor failure (duplicate facet,
    on-surface plane, z-normal ambiguous face).  The kernel output must satisfy
    the fixture's stated expectations; a mismatch is raised as a failure so the
    fixtures can never silently pass.
    """
    from .fixtures import all_fixtures

    audit = {}
    for fixture in all_fixtures():
        base = os.path.join(outdir, f"fixture_{fixture.name}")
        ext = run_extraction(fixture.grid, fixture.isovalue, base,
                             field=None, do_render=True)
        report = ext["report"]
        got = {
            "components": len(report.components),
            "cracks": len(report.cracks),
            "duplicate_triangles": len(report.duplicate_triangles),
            "nonmanifold_edges": len(report.nonmanifold_edges),
            "membrane_edges": len(report.membrane_edges),
            "dropped_duplicate_facets": len(ext["mesh"].duplicate_facets),
            "triangles": report.triangle_count,
            "description": fixture.description,
        }
        expected = {
            "components": fixture.expected_components,
            "cracks": fixture.expected_cracks,
            "duplicate_triangles": fixture.expected_duplicate_triangles,
            "nonmanifold_edges": fixture.expected_nonmanifold,
        }
        mismatches = {key: [expected[key], got[key]]
                      for key in expected if expected[key] != got[key]}
        audit[fixture.name] = {"got": got, "expected": expected,
                               "mismatches": mismatches,
                               "ok": not mismatches}
        if mismatches:
            print(f"FIXTURE FAILED: {fixture.name} {mismatches}")
    return audit


def build_html(outdir: str, scenario_outputs) -> None:
    layers = []
    for out in scenario_outputs:
        layers.append((out["mesh"].isovalue, out["mesh"]))
    write_html_viewer(layers, os.path.join(outdir, "threshold_view.html"))


def run_server(scenario: str, host: str, port: int) -> int:
    """Launch the kernel-driven interactive viewport for a scenario."""
    from .server import _scenario_grid, serve
    grid, field = _scenario_grid(scenario)
    serve(grid, field=field, host=host, port=port)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Ambiguity-aware scalar-grid isosurface extractor")
    parser.add_argument("--outdir", default="outputs")
    parser.add_argument("--scenario",
                        choices=["all", "sphere", "saddle", "neck",
                                 "exact", "ambiguity", "fixtures"],
                        default="all")
    parser.add_argument("--serve", action="store_true",
                        help="launch the kernel-driven interactive viewport "
                             "for --scenario (sphere/saddle/neck) and exit")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.serve:
        scenario = args.scenario if args.scenario != "all" else "sphere"
        if scenario not in ("sphere", "saddle", "neck"):
            parser.error("--serve supports scenario sphere, saddle or neck")
        return run_server(scenario, args.host, args.port)

    os.makedirs(args.outdir, exist_ok=True)

    summary: Dict[str, object] = {}
    all_layers = []
    if args.scenario in ("all", "sphere"):
        outs = scenario_sphere(args.outdir)
        summary["sphere"] = [o["result"] for o in outs]
        all_layers.extend(outs)
    if args.scenario in ("all", "saddle"):
        outs = scenario_saddle(args.outdir)
        summary["saddle"] = [o["result"] for o in outs]
        all_layers.extend(outs)
    if args.scenario in ("all", "neck"):
        outs, probe = scenario_neck(args.outdir)
        summary["neck"] = {"extractions": [o["result"] for o in outs],
                           "probe": probe}
        all_layers.extend(outs)
    if args.scenario in ("all", "exact"):
        summary["exact_threshold"] = scenario_exact_threshold(args.outdir)
    if args.scenario in ("all", "ambiguity"):
        outs, audit = scenario_ambiguity(args.outdir)
        summary["ambiguity"] = {"extractions": [o["result"] for o in outs],
                                "decider_audit": audit}
        all_layers.extend(outs)
    if args.scenario in ("all", "fixtures"):
        fixtures = scenario_fixtures(args.outdir)
        summary["fixtures"] = fixtures
        if any(not f["ok"] for f in fixtures.values()):
            print("isosurface fixtures: FAIL", json.dumps(fixtures, indent=2))
            return 1

    if all_layers:
        build_html(args.outdir, all_layers)
    with open(os.path.join(args.outdir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
