"""A small MuJoCo render server for machines where the kit's own process can't open an OpenGL context
(a sandboxed shell on a Mac has no CoreGraphics connection). Start it once from a normal login session:

    ./run.sh tools/render_server.py            # listens on 127.0.0.1:8765

POST /render with JSON {"xml": "/abs/path/scene.xml", "qpos": [...], "camera": "name" or
{"pos": [x,y,z], "lookat": [x,y,z]} or {"lookat": [...], "distance": d, "azimuth": a, "elevation": e},
"width": 896, "height": 640, "fovy": 60 (optional, free cameras only)} -> image/png.
GET /health -> "ok". GET /version -> the number below. Only listens on localhost. Models are cached by path and
file mtime (the last MAX_MODELS of them: an older one is closed and loaded again if it is asked for).

One thread does everything, on purpose. On a Mac, mujoco.Renderer locks its OpenGL context to the thread that
first renders with it (CGLLockContext, never unlocked), so a second request for the same scene from another
thread would wait for ever, and with it every request after. Version 1 of this server handled each request in a
thread of its own and stopped answering /render at the second frame of a scene. Requests are short (a frame is
a few hundredths of a second), so they are simply taken one after another, /health included.
"""
import io
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

import mujoco
import numpy as np
from PIL import Image

PORT = int(os.environ.get("RENDER_PORT", "8765"))
VERSION = "2"      # 2: one thread (see above), a socket timeout, and no more than MAX_MODELS scenes kept
MAX_MODELS = 6     # scenes kept loaded, each with its renderers (a renderer holds an OpenGL context and a shadow map)
SOCKET_TIMEOUT_S = 30  # a client that connects and then says nothing does not hold up the next one for longer
_models: dict = {}     # (path, mtime) -> (model, data), in the order they were last asked for
_renderers: dict = {}  # (id(model), width, height) -> renderer


def _model(path: str):
    key = (path, os.path.getmtime(path))
    if key in _models:
        _models[key] = _models.pop(key)  # asked for last: goes to the end
    else:
        m = mujoco.MjModel.from_xml_path(path)
        _models[key] = (m, mujoco.MjData(m))
        while len(_models) > MAX_MODELS:  # the one asked for longest ago goes, with its renderers
            old, _ = _models.pop(next(iter(_models)))
            for rk in [rk for rk in _renderers if rk[0] == id(old)]:
                _renderers.pop(rk).close()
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
        if qpos.shape != d.qpos.shape:
            raise ValueError(f"qpos has {qpos.size} numbers and the scene has {d.qpos.size}")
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
    timeout = SOCKET_TIMEOUT_S

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = {"/health": b"ok", "/version": VERSION.encode()}.get(self.path)
        self.send_response(404 if body is None else 200)
        self.end_headers()
        self.wfile.write(b"not found" if body is None else body)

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
    print(f"render server (version {VERSION}) on 127.0.0.1:{PORT}", flush=True)
    HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()  # one thread: see the top of this file
