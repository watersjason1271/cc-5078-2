"""Self-contained adjustable-threshold viewer and offline software rasterizer.

The HTML viewer embeds precomputed mesh layers (one per isovalue) and lets the
user switch thresholds with a slider.  It is plain HTML + a tiny Canvas2D
painter's-algorithm renderer written here: no external libraries, no external
viewer.  The same projection/painter logic exists in Python (``render_png``)
for headless evidence images, written with the stdlib zlib only.
"""

import json
import math
import struct
import zlib
from typing import List, Sequence, Tuple

from .extractor import Mesh


def _project(pos, rot, scale, center, width, height):
    x, y, z = (pos[d] - center[d] for d in range(3))
    ax, ay = rot
    # rotate around y then x
    cy, sy = math.cos(ay), math.sin(ay)
    x1 = cy * x + sy * z
    z1 = -sy * x + cy * z
    cx, sx = math.cos(ax), math.sin(ax)
    y1 = cx * y - sx * z1
    z2 = sx * y + cx * z1
    return (width / 2 + scale * x1, height / 2 - scale * y1, z2)


def _mesh_bounds(mesh: Mesh):
    if not mesh.vertices:
        return (0.0, 0.0, 0.0), 1.0
    mins = [min(v.pos[d] for v in mesh.vertices) for d in range(3)]
    maxs = [max(v.pos[d] for v in mesh.vertices) for d in range(3)]
    center = tuple((mins[d] + maxs[d]) / 2 for d in range(3))
    extent = max(maxs[d] - mins[d] for d in range(3)) or 1.0
    return center, extent


def render_png(mesh: Mesh, path: str, width: int = 480,
               height: int = 480, rot=(0.6, 0.8)) -> None:
    center, extent = _mesh_bounds(mesh)
    scale = min(width, height) * 0.42 / extent
    depth = [math.inf] * (width * height)
    img = bytearray(b"\xff" * (width * height * 3))  # white background
    if not mesh.triangles:
        _write_png(path, width, height, bytes(img))
        return

    items = []
    for tri in mesh.triangles:
        pts = [_project(mesh.vertices[v].pos, rot, scale, center,
                        width, height) for v in tri.verts]
        zavg = sum(p[2] for p in pts) / 3
        # shade by stored analytic normal under a fixed light
        n = tuple(sum(mesh.vertices[v].normal[d] for v in tri.verts)
                  for d in range(3))
        nl = math.sqrt(sum(c * c for c in n)) or 1.0
        light = (0.4, -0.6, 0.7)
        ll = math.sqrt(sum(c * c for c in light))
        shade = 0.35 + 0.65 * max(
            0.0, sum(n[d] * light[d] for d in range(3)) / (nl * ll))
        items.append((zavg, pts, shade))
    items.sort(key=lambda t: -t[0])  # far first

    for _, pts, shade in items:
        _fill_triangle(img, depth, width, height, pts, shade)
    _write_png(path, width, height, bytes(img))


def _fill_triangle(img, depth, width, height, pts, shade):
    # Bounding-box rasterization with per-pixel depth (painter + z-buffer).
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, x1 = max(0, int(min(xs))), min(width - 1, int(max(xs)) + 1)
    y0, y1 = max(0, int(min(ys))), min(height - 1, int(max(ys)) + 1)
    if x0 > x1 or y0 > y1:
        return
    (ax, ay, az), (bx, by, bz), (cx, cy, cz) = pts
    denom = ((by - cy) * (ax - cx) + (cx - bx) * (ay - cy))
    if abs(denom) < 1e-12:
        return
    base = 120 + int(110 * shade)
    color = (min(255, base), min(255, base - 40), min(255, base - 10))
    for py in range(y0, y1 + 1):
        for px in range(x0, x1 + 1):
            w0 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / denom
            w1 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / denom
            w2 = 1.0 - w0 - w1
            if w0 < -1e-6 or w1 < -1e-6 or w2 < -1e-6:
                continue
            z = w0 * az + w1 * bz + w2 * cz
            idx = py * width + px
            if z < depth[idx]:
                depth[idx] = z
                off = idx * 3
                img[off] = color[0]
                img[off + 1] = color[1]
                img[off + 2] = color[2]


def _write_png(path: str, width: int, height: int, rgb: bytes) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff))

    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type none
        raw.extend(rgb[y * width * 3:(y + 1) * width * 3])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n")
        fh.write(chunk(b"IHDR", ihdr))
        fh.write(chunk(b"IDAT", zlib.compress(bytes(raw), 6)))
        fh.write(chunk(b"IEND", b""))


# ---------------------------------------------------------------------------
# Adjustable-threshold HTML view
# ---------------------------------------------------------------------------

def _mesh_layer(mesh: Mesh) -> dict:
    center, extent = _mesh_bounds(mesh)
    return {
        "isovalue": mesh.isovalue,
        "center": list(center),
        "extent": extent,
        "vertices": [list(v.pos) for v in mesh.vertices],
        "normals": [list(v.normal) for v in mesh.vertices],
        "triangles": [list(t.verts) for t in mesh.triangles],
        "components": len({t.cell for t in mesh.triangles}),
    }


def write_html_viewer(layers: Sequence[Tuple[float, Mesh]], path: str,
                      title: str = "Isosurface threshold view") -> None:
    payload = [{"isovalue": iso, **_mesh_layer(mesh)}
               for iso, mesh in layers]
    data_json = json.dumps(payload)
    html = """<!doctype html><html><head><meta charset="utf-8">
<title>%s</title><style>
body{font-family:monospace;margin:16px;background:#111;color:#ddd}
canvas{background:#fff;border:1px solid #444}
.ctl{margin:8px 0}input[type=range]{width:420px}
#info{color:#9cf;font-size:13px}
</style></head><body>
<h3>%s</h3>
<div class="ctl"><label>isovalue <input type="range" id="slider"></label>
<span id="iso"></span></div>
<canvas id="cv" width="520" height="520"></canvas>
<div id="info"></div>
<script>
const LAYERS = %s;
const slider = document.getElementById('slider');
slider.min = 0; slider.max = LAYERS.length - 1; slider.step = 1; slider.value =
  Math.floor(LAYERS.length/2);
document.getElementById('iso').textContent = '';
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
function project(p, layer){
  const [x0,y0,z0]=[p[0]-layer.center[0],p[1]-layer.center[1],
    p[2]-layer.center[2]];
  const ax=0.6, ay=0.8, cy=Math.cos(ay), sy=Math.sin(ay);
  const x1=cy*x0+sy*z0, z1=-sy*x0+cy*z0;
  const cx=Math.cos(ax), sx=Math.sin(ax);
  const y1=cx*y0-sx*z1, z2=sx*y0+cx*z1;
  const scale=Math.min(cv.width,cv.height)*0.42/layer.extent;
  return [cv.width/2+scale*x1, cv.height/2-scale*y1, z2];
}
function draw(){
  const layer = LAYERS[slider.value];
  document.getElementById('iso').textContent =
    layer.isovalue.toFixed(4);
  ctx.fillStyle='#fff'; ctx.fillRect(0,0,cv.width,cv.height);
  const items=[];
  for(const tri of layer.triangles){
    const pts=tri.map(v=>project(layer.vertices[v],layer));
    const z=pts.reduce((s,p)=>s+p[2],0)/3;
    let n=[0,0,0];
    for(const v of tri){const nn=layer.normals[v];
      n[0]+=nn[0];n[1]+=nn[1];n[2]+=nn[2];}
    items.push([z,pts,n]);
  }
  items.sort((a,b)=>b[0]-a[0]);
  const light=[0.4,-0.6,0.7];
  for(const [,pts,n] of items){
    const nl=Math.hypot(...n)||1, ll=Math.hypot(...light);
    let dot=0; for(let d=0;d<3;d++) dot+=n[d]*light[d];
    const shade=0.35+0.65*Math.max(0,dot/(nl*ll));
    const g=Math.round(120+110*shade);
    ctx.fillStyle=`rgb(${g},${Math.max(0,g-40)},${Math.max(0,g-10)})`;
    ctx.strokeStyle=ctx.fillStyle;
    ctx.beginPath(); ctx.moveTo(pts[0][0],pts[0][1]);
    ctx.lineTo(pts[1][0],pts[1][1]); ctx.lineTo(pts[2][0],pts[2][1]);
    ctx.closePath(); ctx.fill();
  }
  document.getElementById('info').textContent =
    `triangles=${layer.triangles.length} vertices=`+
    `${layer.vertices.length} isovalue=${layer.isovalue}`;
}
slider.addEventListener('input', draw); draw();
</script></body></html>""" % (title, title, data_json)
    with open(path, "w") as fh:
        fh.write(html)
