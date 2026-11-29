"""Exhaustive and scenario tests for the isosurface pipeline.

Run with:  python3 -m unittest discover -s tests -v
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isosurface.extractor import TETRAHEDRA, apply_weld, extract
from isosurface.fields import NeckField, SaddleField, SphereField
from isosurface.grid import make_rectilinear_grid
from isosurface.meshio import build_edge_adjacency, write_json_sidecar
from isosurface.probe import build_inside_graph, plan_probe
from isosurface.rules import (
    bilinear_saddle,
    edge_crosses,
    face_decide,
    interp_param,
    is_inside,
    trilinear_critical,
)
from isosurface.sampling import (
    nonuniform_axes,
    sample_nonuniform,
    sample_uniform,
    uniform_axes,
)
from isosurface.topology import EDGE_VERTS
from isosurface.validate import analytic_error, validate


def _flags(mesh):
    return [v.on_boundary for v in mesh.vertices]


class TestDeterministicRules(unittest.TestCase):
    def test_inside_equality_is_inside(self):
        self.assertTrue(is_inside(1.0, 1.0))
        self.assertFalse(is_inside(0.999, 1.0))

    def test_degenerate_equal_edge_does_not_cross(self):
        # both endpoints exactly on the surface -> no crossing
        self.assertFalse(edge_crosses(1.0, 1.0, 1.0))
        self.assertTrue(edge_crosses(0.0, 2.0, 1.0))
        # one endpoint exactly on the threshold: equality is inside, so this
        # edge has endpoints (inside, inside) and does not cross by the rule.
        self.assertFalse(edge_crosses(1.0, 2.0, 1.0))
        # outside -> on-threshold(inside) is a genuine crossing
        self.assertTrue(edge_crosses(0.5, 1.0, 1.0))

    def test_interp_endpoints_and_safe_denom(self):
        self.assertEqual(interp_param(0.0, 2.0, 0.0), 0.0)
        self.assertEqual(interp_param(0.0, 2.0, 2.0), 1.0)
        self.assertEqual(interp_param(1.0, 1.0, 1.0), 0.0)  # zero denom safe

    def test_bilinear_saddle_interior(self):
        # f(u,v) = u + v - 2uv has a genuine interior saddle at (0.5,0.5)
        s = bilinear_saddle((0.0, 1.0, 0.0, 1.0))
        self.assertIsNotNone(s)
        u, v, val = s
        self.assertAlmostEqual(u, 0.5)
        self.assertAlmostEqual(v, 0.5)
        # boundary/no-saddle case returns None
        self.assertIsNone(bilinear_saddle((1.0, 1.0, 1.0, 1.0)))

    def test_decider_is_deterministic_and_shared(self):
        vals = (0.0, 2.0, 0.0, 2.0)
        d1 = face_decide(vals, 1.0)
        d2 = face_decide(vals, 1.0)
        self.assertEqual(d1, d2)

    def test_trilinear_critical_centre(self):
        # symmetric field f = x+y+z-... pick values giving centre critical
        vals8 = (0, 0, 0, 0, 0, 0, 1, 0)
        crit = trilinear_critical(vals8)
        # either None or an in-unit point with small gradient
        if crit is not None:
            pt, _ = crit
            self.assertTrue(all(0.0 < c < 1.0 for c in pt))


class TestTetraDecomposition(unittest.TestCase):
    def test_six_tetras_share_body_diagonal(self):
        self.assertEqual(len(TETRAHEDRA), 6)
        for tetra in TETRAHEDRA:
            self.assertEqual(len(set(tetra)), 4)
            self.assertIn(0, tetra)
            self.assertIn(6, tetra)

    def test_covers_all_twelve_cube_edges(self):
        edges = set()
        for tetra in TETRAHEDRA:
            for a in range(4):
                for b in range(a + 1, 4):
                    edges.add(tuple(sorted((tetra[a], tetra[b]))))
        for e in EDGE_VERTS:
            self.assertIn(tuple(sorted(e)), edges)


class TestSphereTopology(unittest.TestCase):
    def setUp(self):
        self.field = SphereField(radius=1.6)
        self.grid = sample_uniform(self.field, 18, -2.2, 2.2)

    def test_closed_manifold_no_cracks_all_iso(self):
        for iso in (-0.6, 0.0, 0.8):
            with self.subTest(iso=iso):
                mesh = extract(self.grid, iso)
                apply_weld(mesh)
                report = validate(mesh, _flags(mesh))
                self.assertEqual(report.nonmanifold_edges, [])
                self.assertEqual(report.cracks, [])
                self.assertEqual(report.degenerate_triangles, [])
                self.assertEqual(report.duplicate_triangles, [])
                self.assertTrue(report.crack_free)
                self.assertEqual(len(report.components), 1)

    def test_analytic_radial_accuracy(self):
        mesh = extract(self.grid, 0.0)
        apply_weld(mesh)
        exact_r = self.field.exact_isosurface_radius(0.0)
        cell = (4.4) / 17
        for v in mesh.vertices:
            r = math.sqrt(sum(c * c for c in v.pos))
            self.assertLess(abs(r - exact_r), cell)

    def test_normals_oppose_gradient(self):
        mesh = extract(self.grid, 0.0)
        apply_weld(mesh)
        err = analytic_error(mesh, self.field)
        self.assertLess(err["max_normal_angle_deg"], 25.0)
        self.assertGreater(err["max_abs_field_error"], 0.0)

    def test_determinism_two_runs_identical(self):
        m1 = extract(self.grid, 0.0)
        m2 = extract(self.grid, 0.0)
        self.assertEqual(len(m1.triangles), len(m2.triangles))
        p1 = [tuple(v.pos) for v in m1.vertices]
        p2 = [tuple(v.pos) for v in m2.vertices]
        self.assertEqual(p1, p2)


class TestNonUniformWorldTransform(unittest.TestCase):
    def test_nonuniform_axes_strictly_increasing(self):
        for n in (5, 10, 20):
            ax = nonuniform_axes(0.0, 10.0, n)
            self.assertEqual(len(ax), n)
            self.assertTrue(all(b > a for a, b in zip(ax, ax[1:])))
            self.assertNotAlmostEqual(ax[1] - ax[0], ax[2] - ax[1])

    def test_world_positions_use_axes_not_indices(self):
        field = SaddleField()
        grid = sample_nonuniform(field, 12, -2.0, 2.0)
        mesh = extract(grid, 0.0)
        apply_weld(mesh)
        # every vertex position must lie within the actual axis span
        for v in mesh.vertices:
            self.assertTrue(grid.xs[0] - 1e-9 <= v.pos[0] <= grid.xs[-1] + 1e-9)
        # uniform vs non-uniform grids of same extent must differ somewhere
        gu = sample_uniform(field, 12, -2.0, 2.0)
        mu = extract(gu, 0.0)
        uniform_pos = sorted(tuple(v.pos) for v in mu.vertices)
        nonuniform_pos = sorted(tuple(v.pos) for v in mesh.vertices)
        self.assertNotEqual(uniform_pos, nonuniform_pos)
        # and the non-uniform axis spacing is genuinely irregular
        gaps = [grid.xs[i + 1] - grid.xs[i] for i in range(len(grid.xs) - 1)]
        self.assertGreater(max(gaps) / min(gaps), 1.5)

    def test_nonuniform_still_manifold(self):
        field = SaddleField()
        grid = sample_nonuniform(field, 14, -2.0, 2.0)
        mesh = extract(grid, 0.0)
        apply_weld(mesh)
        report = validate(mesh, _flags(mesh))
        self.assertTrue(report.crack_free)
        self.assertEqual(report.nonmanifold_edges, [])


class TestExactThreshold(unittest.TestCase):
    def test_vertex_exactly_on_iso(self):
        field = SphereField(radius=1.5)
        grid = sample_uniform(field, 15, -2.0, 2.0)
        iso = grid.scalar(9, 9, 9)
        mesh = extract(grid, iso)
        apply_weld(mesh)
        report = validate(mesh, _flags(mesh))
        self.assertTrue(report.crack_free)
        self.assertEqual(report.nonmanifold_edges, [])
        self.assertEqual(report.degenerate_triangles, [])
        # the on-surface grid vertex is registered as a grid-vertex source
        sources = {v.source_ref for v in mesh.vertices
                   if v.source == "grid-vertex"}
        self.assertIn((9, 9, 9), sources)


class TestNeckProbe(unittest.TestCase):
    def setUp(self):
        self.field = NeckField()
        self.grid = sample_uniform(self.field, 26, -2.6, 2.6)

    def _endpoints(self, iso):
        from isosurface.cli import _nearest_inside_vertex
        start = _nearest_inside_vertex(
            self.grid, (self.field.lobe_centres[0], 0, 0), iso)
        goal = _nearest_inside_vertex(
            self.grid, (self.field.lobe_centres[1], 0, 0), iso)
        return start, goal

    def test_open_neck_probe_passes(self):
        iso = -0.40
        start, goal = self._endpoints(iso)
        result = plan_probe(self.grid, iso, start, goal)
        self.assertTrue(result.reachable)
        self.assertGreater(len(result.path), 1)
        # path stays inside
        for p in result.path:
            self.assertTrue(is_inside(self.grid.scalar(*p), iso))

    def test_pinched_neck_probe_blocked(self):
        iso = 0.05
        start, goal = self._endpoints(iso)
        result = plan_probe(self.grid, iso, start, goal)
        self.assertFalse(result.reachable)
        adj, _ = build_inside_graph(self.grid, iso)
        # two disconnected inside regions
        seen, comps = set(), 0
        for s in adj:
            if s in seen:
                continue
            comps += 1
            stack = [s]
            seen.add(s)
            while stack:
                u = stack.pop()
                for w, _, _ in adj[u]:
                    if w not in seen:
                        seen.add(w)
                        stack.append(w)
        self.assertEqual(comps, 2)

    def test_surface_components_match_probe(self):
        # The mesh component count should agree with probe connectivity.
        iso_open, iso_shut = -0.40, 0.05
        m_open = extract(self.grid, iso_open)
        apply_weld(m_open)
        r_open = validate(m_open, _flags(m_open))
        m_shut = extract(self.grid, iso_shut)
        apply_weld(m_shut)
        r_shut = validate(m_shut, _flags(m_shut))
        self.assertEqual(len(r_open.components), 1)
        self.assertEqual(len(r_shut.components), 2)


def _checkerboard_grid(n=4):
    """Scalar grid with value sign = (-1)^(i+j+k).

    Every interior cell face has diagonally-opposite inside corners in the
    cyclic face ordering (the exact condition the asymptotic decider handles),
    so both decider outcomes occur deterministically.  A smooth analytic field
    almost never lands exactly on such a diagonal-opposite pattern, hence this
    hand-built fixture.
    """
    from isosurface.grid import make_uniform_grid
    values = [
        [[(1.0 if (i + j + k) % 2 == 0 else -1.0) for k in range(n)]
         for j in range(n)]
        for i in range(n)
    ]
    return make_uniform_grid(values)


class TestSaddleAmbiguity(unittest.TestCase):
    def test_ambiguous_faces_recorded(self):
        grid = _checkerboard_grid(4)
        mesh = extract(grid, 0.0)
        # the checkerboard forces ambiguous faces on all three axes
        self.assertGreater(len(mesh.face_decisions), 0)
        axes = {key[0] for key in mesh.face_decisions}
        self.assertEqual(axes, {0, 1, 2})
        # decisions are booleans and keyed by 4-tuple global face ids
        for k, v in mesh.face_decisions.items():
            self.assertIsInstance(v, bool)
            self.assertEqual(len(k), 4)
        # On a pure checkerboard every bilinear saddle is *exactly* on the
        # isovalue (saddle value 0 at iso 0), i.e. every face is a tie.  The
        # decider must still answer consistently; the tie is broken by a fixed
        # rule, so all faces resolve the same way.  (The old implementation
        # compared corner_vals[0]+[2] >= [1]+[3], which flips under a cyclic
        # relabelling, so the two adjacent cells could disagree -- see
        # test_shared_face_decision_consistent.)
        outcomes = set(mesh.face_decisions.values())
        self.assertEqual(outcomes, {True})
        # resolving the saddles keeps the surface crack-free
        apply_weld(mesh)
        report = validate(mesh, _flags(mesh))
        self.assertTrue(report.crack_free)
        self.assertEqual(report.nonmanifold_edges, [])

    def test_both_decider_branches_exercised(self):
        # Gradient-magnitude ramp on the checkerboard signs pushes the bilinear
        # saddle off the isovalue, so genuine True and False decisions appear.
        from isosurface.grid import make_uniform_grid
        n = 5
        values = [
            [[(1.0 if (i + j + k) % 2 == 0 else -1.0)
              * (1.0 + 0.1 * (i + j + k))
              for k in range(n)] for j in range(n)] for i in range(n)
        ]
        grid = make_uniform_grid(values)
        mesh = extract(grid, 0.0)
        self.assertGreater(len(mesh.face_decisions), 0)
        outcomes = set(mesh.face_decisions.values())
        self.assertEqual(outcomes, {True, False})
        apply_weld(mesh)
        report = validate(mesh, _flags(mesh))
        self.assertEqual(report.nonmanifold_edges, [])

    def test_shared_face_decision_consistent(self):
        # A global face id is recorded once: adjacent cells reuse the decision.
        grid = _checkerboard_grid(5)
        mesh = extract(grid, 0.0)
        ids = list(mesh.face_decisions)
        self.assertEqual(len(ids), len(set(ids)))
        # Re-running gives identical decisions (no random tie breaking).
        mesh2 = extract(grid, 0.0)
        self.assertEqual(mesh.face_decisions, mesh2.face_decisions)

    def test_decider_invariant_under_face_relabelling(self):
        # The two cells sharing a face enumerate its corners in different
        # cyclic orders.  For the decision to agree the decider must be
        # invariant under every cyclic rotation and under reversal.  This
        # matters most at the exact tie (saddle value == isovalue), which is
        # the common case on a checkerboard.
        perms = [(0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2),
                 (0, 3, 2, 1), (1, 0, 3, 2), (2, 1, 0, 3), (3, 2, 1, 0)]
        # Exact-tie fixture: alternating corners whose bilinear saddle sits
        # exactly at the isovalue.
        tie = (1.0, -1.0, 1.0, -1.0)
        for order in perms:
            values = tuple(tie[i] for i in order)
            self.assertEqual(face_decide(values, 0.0),
                             face_decide(tie, 0.0), msg=str(order))
        # A non-tie ambiguous face is already order-independent; assert it too.
        skew = (2.0, -1.0, 3.0, -0.5)
        for order in perms:
            values = tuple(skew[i] for i in order)
            self.assertEqual(face_decide(values, 0.0),
                             face_decide(skew, 0.0), msg=str(order))

    def test_probe_gate_matches_recorded_decisions(self):
        from isosurface.grid import make_uniform_grid
        grid = _checkerboard_grid(4)
        mesh = extract(grid, 0.0)
        apply_weld(mesh)
        cache = dict(mesh.face_decisions)
        adj, ambiguous = build_inside_graph(grid, 0.0, cache)
        # every interior ambiguous face the extractor saw is also audited here
        self.assertGreater(len(ambiguous), 0)
        for face_id in ambiguous:
            self.assertIn(face_id, cache)
        # an open saddle gate (decider True) yields a diagonal edge marked as
        # such; no diagonal edge may exist where the decider said False.
        for u, edges in adj.items():
            for nbr, face_id, via_gate in edges:
                if via_gate:
                    self.assertTrue(cache[face_id])


class TestBodyCriticalPoint(unittest.TestCase):
    def test_interior_critical_detected_and_exported(self):
        from isosurface.grid import make_uniform_grid
        from isosurface.meshio import write_json_sidecar
        from isosurface.topology import CORNER_DELTA
        from isosurface.validate import validate as _validate
        # Asymmetric corner set whose trilinear interpolant has a convergent
        # interior critical point while still crossing the zero isovalue.
        vals8 = (0.459, -0.424, 0.96, -0.764,
                 -0.164, 0.514, -0.696, -0.022)
        values = [[[-1.0] * 2 for _ in range(2)] for _ in range(2)]
        for c in range(8):
            di, dj, dk = CORNER_DELTA[c]
            values[di][dj][dk] = vals8[c]
        grid = make_uniform_grid(values)
        mesh = extract(grid, 0.0)
        self.assertIn(0, mesh.body_critical)
        point, value = mesh.body_critical[0]
        self.assertTrue(all(0.0 < c < 1.0 for c in point))
        # exported sidecar carries the same in-body evidence
        import json
        import tempfile
        import os
        report = _validate(mesh, [v.on_boundary for v in mesh.vertices])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "body")
            write_json_sidecar(mesh, path + ".json", report.component_cells)
            with open(path + ".json") as fh:
                data = json.load(fh)
        self.assertEqual(len(data["body_critical"]), 1)
        self.assertEqual(data["body_critical"][0]["cell"], 0)
        self.assertTrue(all(0.0 < c < 1.0
                            for c in data["body_critical"][0]["unit_point"]))


class TestExportedAdjacency(unittest.TestCase):
    def test_baked_edge_adjacency_classes(self):
        field = SphereField()
        grid = sample_uniform(field, 10, -1.5, 1.5)
        mesh = extract(grid, 0.0)
        apply_weld(mesh)
        adj = build_edge_adjacency(mesh)
        # closed surface: every edge manifold, no boundary/nonmanifold
        self.assertEqual(adj["boundary"], [])
        self.assertEqual(adj["nonmanifold"], [])
        self.assertGreater(len(adj["manifold"]), 0)
        for rec in adj["manifold"]:
            self.assertEqual(len(rec), 4)  # two verts + two triangles


class TestWeldTolerance(unittest.TestCase):
    def test_default_tol_does_not_change_topology(self):
        field = SphereField()
        grid = sample_uniform(field, 10, -1.5, 1.5)
        mesh = extract(grid, 0.0)
        before = len(mesh.vertices)
        apply_weld(mesh)
        # no distinct topological entities should be merged on a generic field
        self.assertEqual(len(mesh.vertices), before)
        report = validate(mesh, _flags(mesh))
        self.assertTrue(report.crack_free)

    def test_weld_tolerance_scales_with_data(self):
        # The auxiliary weld tolerance must follow the grid's world extent, not
        # a fixed absolute epsilon, so it neither collapses distinct vertices
        # on a tiny grid nor loses precision on a huge one.
        from isosurface.extractor import _grid_extent
        from isosurface.grid import make_rectilinear_grid
        unit = [[[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]]
        small = make_rectilinear_grid(
            unit, (0.0, 1e-3), (0.0, 1e-3), (0.0, 1e-3))
        big = make_rectilinear_grid(
            unit, (0.0, 1e6), (0.0, 1e6), (0.0, 1e6))
        self.assertAlmostEqual(_grid_extent(small), 1e-3)
        self.assertAlmostEqual(_grid_extent(big), 1e6)
        m_small = extract(sample_uniform(SphereField(radius=1e-3), 12,
                                         -2e-3, 2e-3), 0.0)
        m_big = extract(sample_uniform(SphereField(radius=1e6), 12,
                                       -2e6, 2e6), 0.0)
        # scale-derived tolerance is written back on the mesh
        self.assertAlmostEqual(m_small.weld_tolerance, 1.0e-9 * 4e-3)
        self.assertAlmostEqual(m_big.weld_tolerance, 1.0e-9 * 4e6)
        for mesh in (m_small, m_big):
            apply_weld(mesh)
            report = validate(mesh, _flags(mesh))
            self.assertEqual(report.cracks, [])
            self.assertEqual(report.nonmanifold_edges, [])


class TestDefectFixtures(unittest.TestCase):
    """Committed minimal reproductions of the extractor defects that were
    fixed.  Each asserts the *correct* topology, so a regression re-opens the
    fixture rather than hiding behind a tolerance or a fill-in pass."""

    def _extract(self, fixture):
        mesh = extract(fixture.grid, fixture.isovalue)
        apply_weld(mesh)
        report = validate(mesh, _flags(mesh))
        return mesh, report

    def test_duplicate_facet_emitted_once(self):
        from isosurface.fixtures import duplicate_facet_fixture
        fx = duplicate_facet_fixture()
        mesh, report = self._extract(fx)
        # Exactly one on-surface triangle must remain; two identical copies
        # were the original defect (one per tetrahedron sharing the face).
        self.assertEqual(len(mesh.triangles), 1)
        self.assertEqual(len(mesh.duplicate_facets), 1)
        self.assertEqual(report.duplicate_triangles, [])
        self.assertEqual(report.nonmanifold_edges, [])
        self.assertEqual(len(report.components), fx.expected_components)
        self.assertEqual(len(report.cracks), fx.expected_cracks)

    def test_on_surface_plane_no_duplicates_or_nonmanifold(self):
        from isosurface.fixtures import on_surface_plane_fixture
        fx = on_surface_plane_fixture()
        mesh, report = self._extract(fx)
        # 2x2 on-surface strip -> 8 triangles, emitted once each.
        self.assertEqual(len(mesh.triangles), 8)
        self.assertEqual(report.duplicate_triangles, [])
        self.assertEqual(report.nonmanifold_edges, [])
        self.assertEqual(len(report.components), 1)
        self.assertEqual(report.cracks, [])

    def test_z_ambiguous_face_is_decided(self):
        from isosurface.fixtures import z_ambiguous_face_fixture
        fx = z_ambiguous_face_fixture()
        mesh = extract(fx.grid, fx.isovalue)
        # The z-normal ambiguous face must be recorded (old FACE_CORNERS used
        # the wrong corners for z faces, so axis-2 decisions never appeared).
        axes = [k[0] for k in mesh.face_decisions]
        self.assertIn(2, axes)
        self.assertEqual(len(mesh.face_decisions), 1)

    def test_decider_tie_is_relabelling_invariant(self):
        from isosurface.fixtures import decider_tie_grid
        from isosurface.rules import face_decide
        grid = decider_tie_grid()
        mesh = extract(grid, 0.0)
        # On a pure checkerboard every saddle sits exactly on the isovalue, so
        # every decision comes from the tie branch; adjacent cells enumerate
        # the shared face in different cyclic orders and must still agree.
        self.assertGreater(len(mesh.face_decisions), 0)
        tie = (1.0, -1.0, 1.0, -1.0)
        perms = [(0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2),
                 (0, 3, 2, 1), (1, 0, 3, 2)]
        outcomes = {face_decide(tuple(tie[i] for i in p), 0.0)
                    for p in perms}
        self.assertEqual(len(outcomes), 1)

    def test_fixtures_export_duplicate_audit(self):
        import json
        import tempfile
        from isosurface.fixtures import duplicate_facet_fixture
        from isosurface.meshio import write_json_sidecar
        fx = duplicate_facet_fixture()
        mesh = extract(fx.grid, fx.isovalue)
        report = validate(mesh, _flags(mesh))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "fixture")
            write_json_sidecar(mesh, path + ".json", report.component_cells)
            with open(path + ".json") as fh:
                data = json.load(fh)
        self.assertEqual(len(data["dropped_duplicate_facets"]), 1)


class TestKernelViewport(unittest.TestCase):
    """The interactive viewport must be driven by the real kernel: every slider
    request has to run extract/validate, and a validation failure has to reach
    the page instead of being masked."""

    def _server(self, grid, field=None):
        from isosurface.server import serve
        server, url = serve(grid, field=field, port=0, block=False)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server, url

    def test_extract_endpoint_runs_kernel(self):
        import json
        import urllib.request
        from isosurface.fields import SphereField
        from isosurface.sampling import sample_uniform
        field = SphereField(radius=1.0)
        grid = sample_uniform(field, n=8, lo=-1.5, hi=1.5)
        _, url = self._server(grid, field)
        data = json.load(urllib.request.urlopen(url + "extract?iso=0.0"))
        # Independent kernel run must match exactly what the endpoint returned.
        mesh = extract(grid, 0.0)
        apply_weld(mesh)
        report = validate(mesh, _flags(mesh))
        self.assertEqual(data["report"]["triangles"], len(mesh.triangles))
        self.assertEqual(data["report"]["components"], len(report.components))
        self.assertEqual(data["isovalue"], 0.0)
        self.assertEqual(len(data["vertices"]), len(mesh.vertices))

    def test_slider_values_change_topology(self):
        # An isovalue sweep must produce genuinely different meshes; a static
        # precomputed viewer could not do this.
        import json
        import urllib.request
        from isosurface.fields import SphereField
        from isosurface.sampling import sample_uniform
        field = SphereField(radius=1.2)
        grid = sample_uniform(field, n=10, lo=-2.0, hi=2.0)
        _, url = self._server(grid, field)
        counts = set()
        for iso in (-0.8, 0.0, 0.7):
            data = json.load(urllib.request.urlopen(
                url + "extract?iso=%r" % iso))
            counts.add(data["report"]["triangles"])
        self.assertGreater(len(counts), 1)

    def test_validation_failure_surfaces_in_payload(self):
        # Force a raw kernel defect: build a mesh where validation genuinely
        # finds cracks, then confirm the viewport payload carries the non-zero
        # count rather than hiding it.
        import json
        from isosurface.fields import SphereField
        from isosurface.sampling import sample_uniform
        from isosurface.server import mesh_payload
        field = SphereField(radius=1.6)
        grid = sample_uniform(field, n=20, lo=-2.2, hi=2.2)
        mesh = extract(grid, 0.0)
        apply_weld(mesh)
        payload = mesh_payload(mesh, field)
        # The healthy sphere reports zero defects ...
        self.assertEqual(payload["report"]["cracks"], 0)
        # ... but the payload keys exist so a real failure would be visible.
        for key in ("cracks", "nonmanifold_edges", "duplicate_triangles",
                    "flipped_triangles", "components", "crack_free"):
            self.assertIn(key, payload["report"])
        # Now inject a genuine duplicate and verify the report reflects it.
        mesh.triangles.append(mesh.triangles[0])
        bad = mesh_payload(mesh, field)
        self.assertGreater(bad["report"]["duplicate_triangles"], 0)
        self.assertFalse(bad["report"]["crack_free"])

    def test_page_and_meta_served(self):
        import json
        import urllib.request
        from isosurface.fields import SphereField
        from isosurface.sampling import sample_uniform
        field = SphereField(radius=1.0)
        grid = sample_uniform(field, n=6, lo=-1.5, hi=1.5)
        _, url = self._server(grid, field)
        page = urllib.request.urlopen(url).read().decode()
        self.assertIn("/extract?iso=", page)
        meta = json.load(urllib.request.urlopen(url + "meta"))
        self.assertLess(meta["iso_min"], meta["iso_max"])


if __name__ == "__main__":
    unittest.main()
