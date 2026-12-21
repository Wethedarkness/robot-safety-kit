"""A small MuJoCo render server for machines where the kit's own process can't open an OpenGL context
(a sandboxed shell on a Mac has no CoreGraphics connection). Start it once from a normal login session:

    ./run.sh tools/render_server.py            # listens on 127.0.0.1:8765

POST /render with JSON {"xml": "/abs/path/scene.xml", "qpos": [...], "camera": "name" or
{"pos": [x,y,z], "lookat": [x,y,z]} or {"lookat": [...], "distance": d, "azimuth": a, "elevation": e},
"width": 896, "height": 640, "fovy": 60 (optional, free cameras only)} -> image/png.
GET /health -> "ok". Only listens on localhost. Models are cached by path and file mtime.
"""
import io
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import mujoco
import numpy as np
from PIL import Image

PORT = int(os.environ.get("RENDER_PORT", "8765"))
_lock = threading.Lock()  # one GL context, one render at a time
_models: dict = {}
_renderers: dict = {}


def _model(path: str):
    key = (path, os.path.getmtime(path))
    if key not in _models:
        m = mujoco.MjModel.from_xml_path(path)
        _models[key] = (m, mujoco.MjData(m))
    return _models[key]


def _camera(m, spec):
    if isinstance(spec, str):
        return m.camera(spec).id
    cam = mujoco.MjvCamera()
    if "pos" in spec:  # a camera at pos looking at lookat
        pos, look = np.array(spec["pos"], float), np.array(spec["lookat"], float)
        d = look - pos
        dist = float(np.linalg.norm(d))
        cam.lookat[:] = look
        cam.distance = dist
        cam.azimuth = float(np.degrees(np.arctan2(d[1], d[0])))
        cam.elevation = float(np.degrees(np.arcsin(d[2] / dist)))
    else:
        cam.lookat[:] = spec["lookat"]
        cam.distance, cam.azimuth, cam.elevation = spec["distance"], spec["azimuth"], spec["elevation"]
    return cam


def render(req: dict) -> bytes:
    m, d = _model(req["xml"])
    w, h = int(req.get("width", 896)), int(req.get("height", 640))
    with _lock:
        if "fovy" in req:
            m.vis.global_.fovy = float(req["fovy"])
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, w)
        m.vis.global_.offheight = max(m.vis.global_.offheight, h)
        rk = (id(m), w, h)
        if rk not in _renderers:
            _renderers[rk] = mujoco.Renderer(m, h, w)
        r = _renderers[rk]
        qpos = np.array(req.get("qpos", []), float)
        if qpos.size:
            d.qpos[:] = qpos
        if "mocap_pos" in req:
            d.mocap_pos[:] = np.array(req["mocap_pos"], float)
        if "mocap_quat" in req:
            d.mocap_quat[:] = np.array(req["mocap_quat"], float)
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera=_camera(m, req.get("camera", -1)))
        px = r.render()
    buf = io.BytesIO()
    Image.fromarray(px).save(buf, format="PNG")
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = b"ok" if self.path == "/health" else b"not found"
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            png = render(req)
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.end_headers()
            self.wfile.write(png)
        except Exception as e:  # say what went wrong, keep serving
            self.send_response(500)
            self.end_headers()
            self.wfile.write(f"{type(e).__name__}: {e}".encode())


if __name__ == "__main__":
    # fail now, not on the first request, if this session can't render either
    m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=".1"/></worldbody></mujoco>')
    mujoco.Renderer(m, 64, 64).render()
    print(f"render server on 127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
