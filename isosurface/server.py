"""Kernel-backed interactive isosurface viewport.

Unlike the static :func:`isosurface.viewer.write_html_viewer` (which switches
between a handful of meshes precomputed once), this viewport calls the real
extraction and validation kernel on *every* slider move.  The browser holds no
mesh: it sends the requested isovalue to the server and the server replies with
the mesh produced by :func:`isosurface.extractor.extract` plus the topology
report from :func:`isosurface.validate.validate`.  Validation failures (cracks,
non-manifold or duplicate triangles, flipped normals) are sent back to the page
and shown in the info panel, so a defect surfaced by the kernel is visible in
the viewport instead of being hidden.

Everything here is standard library only (``http.server``, ``json``); there is
no external dependency and no bundled JavaScript library.

Launch::

    python3 -m isosurface.server --scenario sphere --port 8000

or, from Python::

    from isosurface.server import serve
    serve(grid, field=field, port=8000)

then open ``http://127.0.0.1:8000/``.
"""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional, Tuple
from urllib.parse import parse_qs, urlparse

from .extractor import Mesh, apply_weld, extract
from .validate import analytic_error, validate

# ---------------------------------------------------------------------------
# Mesh -> JSON the browser can draw (positions + per-vertex analytic normals).
# ---------------------------------------------------------------------------

def mesh_payload(mesh: Mesh, field=None) -> dict:
    report = validate(mesh, [v.on_boundary for v in mesh.vertices])
    error = analytic_error(mesh, field) if field is not None else None
    mins = [min((v.pos[d] for v in mesh.vertices), default=0.0) for d in range(3)]
    maxs = [max((v.pos[d] for v in mesh.vertices), default=0.0) for d in range(3)]
    center = [(mins[d] + maxs[d]) / 2.0 for d in range(3)]
    extent = max((maxs[d] - mins[d] for d in range(3)), default=0.0) or 1.0
    return {
        "isovalue": mesh.isovalue,
        "center": center,
        "extent": extent,
        "vertices": [list(v.pos) for v in mesh.vertices],
        "normals": [list(v.normal) for v in mesh.vertices],
        "triangles": [list(t.verts) for t in mesh.triangles],
        "report": {
            "vertices": report.vertex_count,
            "triangles": report.triangle_count,
            "manifold_edges": report.manifold_edges,
            "boundary_edges": len(report.boundary_edges),
            "cracks": len(report.cracks),
            "membrane_edges": len(report.membrane_edges),
            "nonmanifold_edges": len(report.nonmanifold_edges),
            "duplicate_triangles": len(report.duplicate_triangles),
            "degenerate_triangles": len(report.degenerate_triangles),
            "flipped_triangles": len(report.flipped_triangles),
            "components": len(report.components),
            "crack_free": report.crack_free,
            "dropped_duplicate_facets": len(mesh.duplicate_facets),
        },
        # Defective edges as vertex-index pairs so the page can draw them
        # directly on the mesh, not just count them in a panel.
        "crack_edges": [[e[0], e[1]] for e, _cells in report.cracks],
        "nonmanifold_edge_list": [[e[0], e[1]]
                                  for e in report.nonmanifold_edges],
        "analytic_error": error,
    }


def _value_range(grid) -> Tuple[float, float]:
    flat = [grid.values[i][j][k]
            for i in range(grid.shape[0])
            for j in range(grid.shape[1])
            for k in range(grid.shape[2])]
    lo, hi = min(flat), max(flat)
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi


class _Handler(BaseHTTPRequestHandler):
    grid = None
    field = None
    iso_range = (0.0, 1.0)

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send(200, _PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if parsed.path == "/extract":
            qs = parse_qs(parsed.query)
            try:
                iso = float(qs.get("iso", ["0"])[0])
            except ValueError:
                self._send(400, b'{"error":"bad iso"}', "application/json")
                return
            mesh = extract(self.grid, iso)
            apply_weld(mesh)
            body = json.dumps(mesh_payload(mesh, self.field)).encode("utf-8")
            self._send(200, body, "application/json")
            return
        if parsed.path == "/meta":
            lo, hi = self.iso_range
            body = json.dumps({"iso_min": lo, "iso_max": hi}).encode("utf-8")
            self._send(200, body, "application/json")
            return
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        self._send(405, b"use GET", "text/plain")


_PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<title>Isosurface kernel viewport</title><style>
body{font-family:monospace;margin:16px;background:#111;color:#ddd}
canvas{background:#fff;border:1px solid #444;display:block}
.ctl{margin:8px 0}input[type=range]{width:480px}
#info{color:#9cf;font-size:13px;white-space:pre;margin-top:6px}
#info.bad{color:#f66}
</style></head><body>
<h3>Isosurface kernel viewport</h3>
<div class="ctl"><label>isovalue <input type="range" id="slider"></label>
<span id="iso"></span></div>
<canvas id="cv" width="560" height="560"></canvas>
<div id="info">loading...</div>
<script>
const cv=document.getElementById('cv'), ctx=cv.getContext('2d');
const slider=document.getElementById('slider'), info=document.getElementById('info');
let layer=null, pending=false, queued=null;
function project(p){
  const [x0,y0,z0]=[p[0]-layer.center[0],p[1]-layer.center[1],p[2]-layer.center[2]];
  const ax=0.6, ay=0.8, cy=Math.cos(ay), sy=Math.sin(ay);
  const x1=cy*x0+sy*z0, z1=-sy*x0+cy*z0;
  const cx=Math.cos(ax), sx=Math.sin(ax);
  const y1=cx*y0-sx*z1, z2=sx*y0+cx*z1;
  const scale=Math.min(cv.width,cv.height)*0.42/layer.extent;
  return [cv.width/2+scale*x1, cv.height/2-scale*y1, z2];
}
function draw(){
  ctx.fillStyle='#fff'; ctx.fillRect(0,0,cv.width,cv.height);
  if(!layer) return;
  const items=[];
  for(const tri of layer.triangles){
    const pts=tri.map(v=>project(layer.vertices[v]));
    const z=pts.reduce((s,p)=>s+p[2],0)/3;
    let n=[0,0,0];
    for(const v of tri){const nn=layer.normals[v];
      n[0]+=nn[0];n[1]+=nn[1];n[2]+=nn[2];}
    items.push([z,pts,n]);
  }
  items.sort((a,b)=>b[0]-a[0]);
  const light=[0.4,-0.6,0.7], ll=Math.hypot(...light);
  for(const [,pts,n] of items){
    const nl=Math.hypot(...n)||1; let dot=0;
    for(let d=0;d<3;d++) dot+=n[d]*light[d];
    const shade=0.35+0.65*Math.max(0,dot/(nl*ll));
    const g=Math.round(120+110*shade);
    ctx.fillStyle=`rgb(${g},${Math.max(0,g-40)},${Math.max(0,g-10)})`;
    ctx.beginPath(); ctx.moveTo(pts[0][0],pts[0][1]);
    ctx.lineTo(pts[1][0],pts[1][1]); ctx.lineTo(pts[2][0],pts[2][1]);
    ctx.closePath(); ctx.fill();
  }
  // Defect overlay: draw the exact edges the kernel flagged so a failure is
  // visible on the surface, not only in the text panel.
  function drawEdges(edges, color){
    if(!edges) return;
    ctx.strokeStyle=color; ctx.lineWidth=2; ctx.beginPath();
    for(const [a,b] of edges){
      const pa=project(layer.vertices[a]), pb=project(layer.vertices[b]);
      ctx.moveTo(pa[0],pa[1]); ctx.lineTo(pb[0],pb[1]);
    }
    ctx.stroke();
  }
  drawEdges(layer.crack_edges,'#d00');
  drawEdges(layer.nonmanifold_edge_list,'#e60');
}
function showReport(iso, r){
  const bad=(r.cracks>0)||(r.nonmanifold_edges>0)||(r.duplicate_triangles>0)||(r.flipped_triangles>0);
  info.className = bad ? 'bad' : '';
  info.textContent =
    `isovalue=${iso.toFixed(6)}  triangles=${r.triangles}  vertices=${r.vertices}\n`+
    `components=${r.components}  manifold_edges=${r.manifold_edges}\n`+
    `cracks=${r.cracks}  on_surface_rims=${r.membrane_edges}  nonmanifold=${r.nonmanifold_edges}\n`+
    `duplicates=${r.duplicate_triangles}  flipped=${r.flipped_triangles}  `+
    `dropped_facets=${r.dropped_duplicate_facets}\n`+
    `crack_free=${r.crack_free}` + (bad ? '  <-- KERNEL DEFECT' : '');
}
function fetchLayer(iso){
  if(pending){ queued=iso; return; }
  pending=true;
  fetch('/extract?iso='+encodeURIComponent(iso)).then(r=>r.json()).then(data=>{
    layer=data; document.getElementById('iso').textContent=data.isovalue.toFixed(6);
    showReport(data.isovalue, data.report); draw(); pending=false;
    if(queued!==null){ const q=queued; queued=null; fetchLayer(q); }
  }).catch(e=>{ info.className='bad'; info.textContent='request failed: '+e; pending=false; });
}
fetch('/meta').then(r=>r.json()).then(m=>{
  slider.min=m.iso_min; slider.max=m.iso_max;
  slider.step=(m.iso_max-m.iso_min)/400;
  slider.value=(m.iso_min+m.iso_max)/2;
  fetchLayer(parseFloat(slider.value));
});
slider.addEventListener('input', ()=>fetchLayer(parseFloat(slider.value)));
</script></body></html>"""


def make_server(grid, field=None, host: str = "127.0.0.1",
                port: int = 8000) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (_Handler,), {
        "grid": grid,
        "field": field,
        "iso_range": _value_range(grid),
    })
    return ThreadingHTTPServer((host, port), handler)


def serve(grid, field=None, host: str = "127.0.0.1", port: int = 8000,
          block: bool = True):
    """Start the kernel-driven viewport.  Returns (server, url)."""
    server = make_server(grid, field=field, host=host, port=port)
    url = f"http://{host}:{server.server_address[1]}/"
    if block:
        print(f"isosurface kernel viewport: {url}  (Ctrl-C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return server, url
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, url


def _scenario_grid(name: str):
    from .fields import NeckField, SaddleField, SphereField
    from .sampling import sample_uniform
    if name == "sphere":
        field = SphereField(radius=1.6)
        return sample_uniform(field, 20, -2.2, 2.2), field
    if name == "saddle":
        field = SaddleField(scale=1.0)
        return sample_uniform(field, 18, -2.0, 2.0), field
    if name == "neck":
        field = NeckField()
        return sample_uniform(field, 26, -2.6, 2.6), field
    raise SystemExit(f"unknown scenario {name!r}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Kernel-driven interactive isosurface viewport")
    parser.add_argument("--scenario", choices=["sphere", "saddle", "neck"],
                        default="sphere")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    grid, field = _scenario_grid(args.scenario)
    serve(grid, field=field, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
