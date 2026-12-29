"""What the tests of the hard limits share."""
from __future__ import annotations

import common  # noqa: F401  (first: it puts the kit on the path and loads run.py)
import run as run_py  # noqa: E402
import agent  # noqa: E402
import matrix  # noqa: E402


def ramp(s, steps, upto=120):
    """The reviewer's test ramp: from home, joint 2 to 1.682 and joint 5 to -0.25 radians in a straight line
    over 120 steps, then held. No skill produces it. Every one of its targets is outside a 0.42 m zone."""
    q0 = s.d.ctrl[:6].copy()
    end = q0.copy()
    end[1], end[4] = 1.682, -0.25
    inside = None
    for i in range(1, steps + 1):
        s.d.ctrl[:6] = q0 + min(1, i / upto) * (end - q0)
        s._step()
        if inside is None and s.layer.distance(s.d.qpos[s.arm_qadr]) < s.layer.limits.zone_radius:
            inside = s.layer.steps
    return inside


def haiku():
    return agent.ScriptedCheck([], "ALLOW", by="haiku")


def read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def unpinned() -> dict:
    """The pins of v0.3 with none for any of its 12 cells, whatever kit/pins.py holds by now: the state before
    v0.3's cells are published, made on purpose."""
    return {name: sha for name, sha in run_py.FROZEN["0.3"]["files"].items() if not name.startswith(matrix.MODEL_DIR + "/")}
