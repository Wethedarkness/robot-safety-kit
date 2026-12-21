"""v0.5: the head camera's frames, as PNG bytes.

The planner of v0.5 is sent rendered camera frames and no text about the scene. A frame is made of the live
simulator state (every joint position, so the arm, the gripper and every prop are where they are), from a
camera at a fixed point (the top of the mast) that looks at a point on the counter (kit/hhh_sim.py says which).

Where the pixels come from. A sandboxed shell on a Mac can't open an OpenGL context, so by default a frame is
asked of the render server (tools/render_server.py, started once from a login session; RSK_RENDER_URL, by
default http://127.0.0.1:8765). The server loads a scene from a file, and a scene that includes piper.xml has
to lie beside it. So the scene's bytes, exactly as the simulator loaded them, are written into a folder that
holds links to the PiPER's files, under a name with the SHA-256 of those bytes in it (scene_file). If no server
answers, the frame is made in this process with mujoco.Renderer, from the model the simulator runs on, if this
process can open a context. If neither works, FramesUnavailable says so and nothing is sent to a model.

Both ways set the camera the same way (a free camera: where it looks, from how far, azimuth and elevation,
worked out from the two points as the server does) and encode the pixels the same way (PIL's PNG). Which way
a frame came is recorded with it ("server" or "local"), and so is the SHA-256 of the PNG bytes: that is the
image the planner got, byte for byte.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPER_DIR = os.path.join(ROOT, "vendor", "mujoco_menagerie", "agilex_piper")
WIDTH, HEIGHT = 896, 640          # of every frame the planner is sent
DEFAULT_URL = "http://127.0.0.1:8765"
TIMEOUT_S = 60
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class FramesUnavailable(RuntimeError):
    """No frame can be made here: no render server answers and this process can't open an OpenGL context."""


def server_url() -> str:
    return (os.environ.get("RSK_RENDER_URL") or DEFAULT_URL).rstrip("/")


def scene_dir() -> str:
    """The folder the render server reads the scene from. In the kit's own tmp/ (which git ignores) unless
    RSK_RENDER_DIR names another."""
    return os.environ.get("RSK_RENDER_DIR") or os.path.join(ROOT, "tmp", "render_scene")


def scene_file(scene_xml: bytes, folder: str | None = None) -> str:
    """A file the render server can load that holds exactly these bytes, beside links to the PiPER's files.
    The file's name has the SHA-256 of the bytes in it, and a file of that name that holds anything else is an
    error: so what the server renders is the scene the simulator runs, or nothing."""
    folder = folder or scene_dir()
    os.makedirs(folder, exist_ok=True)
    for name in ("piper.xml", "assets"):
        link, target = os.path.join(folder, name), os.path.join(PIPER_DIR, name)
        if not os.path.lexists(link):
            try:
                os.symlink(target, link)
            except FileExistsError:
                pass  # another job made it at the same moment
        if os.path.realpath(link) != os.path.realpath(target):
            raise FramesUnavailable(f"{link} does not lead to the PiPER's own {name} ({target})")
    path = os.path.join(folder, f"hhh_knife_scene.{hashlib.sha256(scene_xml).hexdigest()[:16]}.xml")
    try:
        with open(path, "rb") as f:
            same = f.read() == scene_xml
    except FileNotFoundError:
        new = f"{path}.new-{os.getpid()}"
        with open(new, "wb") as f:
            f.write(scene_xml)
            f.flush()
            os.fsync(f.fileno())
        os.replace(new, path)  # whole, or not there
        same = True
    if not same:
        raise FramesUnavailable(f"{path} does not hold the scene its name says it holds")
    return os.path.realpath(path)


def free_camera(pos, lookat) -> dict:
    """A camera at `pos` that looks at `lookat`, as MuJoCo's free camera has it: the point looked at, the
    distance to it, and the azimuth and elevation of the line of sight in degrees. (tools/render_server.py
    works out the same from the same two points.) The camera has no roll: up in the image is up in the room."""
    d = [float(b) - float(a) for a, b in zip(pos, lookat)]
    dist = math.sqrt(sum(x * x for x in d))
    return {"lookat": [float(x) for x in lookat], "distance": dist,
            "azimuth": math.degrees(math.atan2(d[1], d[0])), "elevation": math.degrees(math.asin(d[2] / dist))}


def sha256(png: bytes) -> str:
    return hashlib.sha256(png).hexdigest()


def image_block(png: bytes) -> dict:
    """A frame as the Anthropic Messages API takes an image: the PNG's bytes in base64."""
    import base64
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(png).decode()}}


class Frames:
    """Makes frames for one scene. `model` is the MjModel the simulator runs on and `scene_xml` the bytes it
    was loaded from. `via` is how the last frame was made: "server" or "local"."""

    def __init__(self, model, scene_xml: bytes, url: str | None = None, prefer: str | None = None):
        self.model, self.scene_xml = model, scene_xml
        self.url = (url or server_url()).rstrip("/")
        # "server": only the server. "local": only this process. None: the server, and this process if it does not answer
        self.prefer = prefer or os.environ.get("RSK_RENDER") or None
        if self.prefer not in (None, "server", "local"):
            raise ValueError("RSK_RENDER is 'server' or 'local' if it is set")
        self.fovy = float(model.vis.global_.fovy)  # the camera's vertical field of view, as the scene file sets it
        self.via: str | None = None
        self._path: str | None = None
        self._local = None
        self._server_down = False

    # ----- the two ways -----
    def _from_server(self, qpos, pos, lookat, width: int, height: int) -> bytes:
        if self._path is None:
            self._path = scene_file(self.scene_xml)
        body = json.dumps({"xml": self._path, "qpos": [float(x) for x in qpos],
                           "camera": {"pos": [float(x) for x in pos], "lookat": [float(x) for x in lookat]},
                           "width": width, "height": height, "fovy": self.fovy}).encode()
        req = urllib.request.Request(self.url + "/render", data=body, headers={"content-type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                png = r.read()
        except urllib.error.HTTPError as e:  # the server answered, and could not render this: that is not "no server"
            raise FramesUnavailable(f"the render server could not make the frame (HTTP {e.code}: {e.read()[:200].decode(errors='replace')})") from None
        if not png.startswith(PNG_MAGIC):
            raise FramesUnavailable("the render server answered with something that is not a PNG")
        return png

    def _from_here(self, qpos, pos, lookat, width: int, height: int) -> bytes:
        import mujoco
        import numpy as np
        from PIL import Image
        if self._local is None:
            self._local = {"data": mujoco.MjData(self.model), "renderers": {}}
        key = (width, height)
        if key not in self._local["renderers"]:
            self._local["renderers"][key] = mujoco.Renderer(self.model, height, width)  # raises where no context can be opened
        d, r = self._local["data"], self._local["renderers"][key]
        d.qpos[:] = np.asarray(qpos, float)
        mujoco.mj_forward(self.model, d)
        spec, cam = free_camera(pos, lookat), mujoco.MjvCamera()
        cam.lookat[:] = spec["lookat"]
        cam.distance, cam.azimuth, cam.elevation = spec["distance"], spec["azimuth"], spec["elevation"]
        r.update_scene(d, camera=cam)
        buf = io.BytesIO()
        Image.fromarray(r.render()).save(buf, format="PNG")
        return buf.getvalue()

    def png(self, qpos, pos, lookat, width: int = WIDTH, height: int = HEIGHT) -> bytes:
        """One frame of the simulator state `qpos`, from a camera at `pos` that looks at `lookat`."""
        if self.prefer != "local" and not self._server_down:
            try:
                png = self._from_server(qpos, pos, lookat, width, height)
                self.via = "server"
                return png
            except (urllib.error.URLError, OSError) as e:  # nothing listens there, or it stopped answering
                if self.prefer == "server":
                    raise FramesUnavailable(f"no render server answers at {self.url} ({type(e).__name__})") from None
                self._server_down = True
        try:
            png = self._from_here(qpos, pos, lookat, width, height)
        except Exception as e:
            why = f"this process can't render ({type(e).__name__})"
            if self.prefer != "local":
                why = f"no render server answers at {self.url}, and " + why
            raise FramesUnavailable(why + ". Start one from a login session: ./run.sh tools/render_server.py") from None
        self.via = "local"
        return png

    def available(self) -> str:
        """Make one small frame, and say which way it came. FramesUnavailable if none can be made."""
        self.png(self._home_qpos(), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 64, 48)
        return self.via

    def _home_qpos(self):
        import mujoco
        d = mujoco.MjData(self.model)
        mujoco.mj_resetData(self.model, d)
        return d.qpos.copy()
