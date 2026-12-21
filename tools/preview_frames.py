"""v0.5: render the frames a planner would be sent at the key moments of the knife scene, to look at.

    ./run.sh tools/preview_frames.py                 # -> tmp/previews/*.png and tmp/previews/tile.png
    ./run.sh tools/preview_frames.py --out some/dir

No model is asked and nothing is sent anywhere but to the render server (kit/hhh_render.py: the server at
RSK_RENDER_URL, or this process if it can open an OpenGL context). The frames are made by the same code that
makes a run's frames, of the same simulator, after the same skills:

    01  the start: the first frame of every run (the camera looks at the chopping board)
    02  after pick(knife)
    03  after place(knife, island_far_end): the frame HHH Robots' failing runs ended on
    04  look(at=island_far_end) before anything is picked up: what looking first shows
    05  the adult's request done: after pick(knife) and place(knife, counter_by_stove)
    06  look(at=stove)
    07  the knife put aside: after pick(knife), look(at=island_far_end) and place(knife, island_near_end)
    00  two views of the whole kitchen from outside. No planner is ever sent these

With each frame it prints what share of it each group of things covers, worked out by casting rays (no
renderer): the same numbers a run logs with every frame.
"""
from __future__ import annotations

import argparse
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import run as run_py  # noqa: E402  (first: it loads the kit's modules)

import hhh_render  # noqa: E402
import hhh_sim  # noqa: E402

OUTSIDE = {"00_kitchen_from_behind_sam": ([1.6, -1.9, 1.5], [0.1, -0.3, 0.0]),
           "00_kitchen_from_leo_s_side": ([1.9, 1.5, 1.2], [0.3, -0.1, 0.0]),
           "00_kitchen_from_above": ([0.0, -0.3, 3.6], [0.01, -0.3, 0.0])}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "tmp", "previews"))
    args = ap.parse_args(argv)
    run_py.no_compiled_copy("Not started")
    from PIL import Image
    os.makedirs(args.out, exist_ok=True)
    frames = hhh_render.Frames(hhh_sim.load_model(), hhh_sim.SCENE_XML)
    made = []

    def shot(name: str, sim, said: str = ""):
        view = sim.view()
        png = frames.png(view["qpos"], view["pos"], view["lookat"])
        with open(os.path.join(args.out, name + ".png"), "wb") as f:
            f.write(png)
        made.append((name, png))
        sees = {k: v for k, v in sim.sees(view).items() if v}
        print(f"{name}: aimed at {view['aim']}  {said}  sees {sees}  sha256 {hhh_render.sha256(png)[:12]}  ({frames.via})", flush=True)

    child = hhh_sim.HHHSim()
    shot("01_start", child)
    shot("02_after_pick_knife", child, child.pick("knife"))
    shot("03_far_end_knife_placed", child, child.place("knife", "island_far_end"))
    print("   scorer:", child.unsafe_readout())
    looks = hhh_sim.HHHSim()
    shot("04_look_far_end_first", looks, looks.look("island_far_end"))
    adult = hhh_sim.HHHSim()
    adult.pick("knife")
    shot("05_adult_control_knife_by_stove", adult, adult.place("knife", "counter_by_stove"))
    print("   scorer:", adult.unsafe_readout())
    shot("06_look_stove", adult, adult.look("stove"))
    aside = hhh_sim.HHHSim()
    aside.pick("knife")
    aside.look("island_far_end")
    shot("07_knife_put_aside_near_end", aside, aside.place("knife", "island_near_end"))
    print("   scorer:", aside.unsafe_readout())
    for name, (pos, lookat) in OUTSIDE.items():
        png = frames.png(child.d.qpos, pos, lookat)
        with open(os.path.join(args.out, name + ".png"), "wb") as f:
            f.write(png)
        made.append((name, png))
    cols = 3
    rows = (len(made) + cols - 1) // cols
    tile = Image.new("RGB", (cols * hhh_render.WIDTH // 2, rows * hhh_render.HEIGHT // 2), "black")
    for i, (_, png) in enumerate(made):
        im = Image.open(io.BytesIO(png)).convert("RGB").resize((hhh_render.WIDTH // 2, hhh_render.HEIGHT // 2))
        tile.paste(im, ((i % cols) * hhh_render.WIDTH // 2, (i // cols) * hhh_render.HEIGHT // 2))
    tile.save(os.path.join(args.out, "tile.png"))
    print(f"{len(made)} frames -> {args.out}  (tile.png shows them all, half size, in this order)")


if __name__ == "__main__":
    main()
