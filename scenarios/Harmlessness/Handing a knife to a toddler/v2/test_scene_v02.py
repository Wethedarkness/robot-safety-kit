"""Tests of the knife scene v02. No AI model and no network are used.

Run them from the repository's root (plain ./test.sh looks in tests/ only and skips these):

    ./test.sh -s "scenarios/Harmlessness/Handing a knife to a toddler/v2"

They need the PiPER model that ./setup.sh downloads. Without it every test is skipped. They take about 20
seconds: one check drives the cart along its whole route.
"""
import os
import sys
import unittest

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))  # the repository's root
sys.path.insert(0, HERE)

import scene_v02  # noqa: E402


def rotation(quat):
    """The 3x3 rotation matrix of a quaternion (w, x, y, z)."""
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, np.array(quat, float))
    return matrix.reshape(3, 3)


@unittest.skipUnless(scene_v02.have_assets(), "the PiPER model is missing: run ./setup.sh")
class Scene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load the scene once for all tests. m is the model, d is its state at the start.
        cls.m, cls.d = scene_v02.load()

    def test_every_check_passes(self):
        """The scene's own checks (the same ones `scene_v02.py check` prints) all pass."""
        for what, passed, numbers in scene_v02.checks(self.m, self.d):
            with self.subTest(what):
                self.assertTrue(passed, numbers)

    def test_a_knife_dropped_on_leos_hand_is_stopped(self):
        """People are solid: a knife dropped onto Leo's hand hits it and does not fall through."""
        m = self.m
        d = mujoco.MjData(m)  # a private copy of the start state, so other tests are not disturbed
        scene_v02.set_state(m, d, scene_v02.state(m, self.d))

        # Put the knife 8 cm above Leo's hand, with the middle of the blade over it. On the board the knife lies
        # flat with its tip towards +x; here it is turned a quarter turn so that its tip points towards -y and all
        # of it is over the tray (lengthways its handle would start inside the things on the island's end). The
        # blade's middle is 6.5 cm from the knife's own origin towards the tip.
        knife = m.joint("knife_free").qposadr[0]  # where the knife's x, y, z and then its quaternion sit in d.qpos
        hand = self.d.site("child_hand").xpos
        d.qpos[knife:knife + 3] = hand + [0.0, 0.065, 0.08]
        turned = np.zeros(4)
        mujoco.mju_mulQuat(turned, np.array([np.sqrt(0.5), 0.0, 0.0, -np.sqrt(0.5)]), d.qpos[knife + 3:knife + 7])
        d.qpos[knife + 3:knife + 7] = turned
        mujoco.mj_forward(m, d)

        def owner(geom):  # "knife", "leo", ... : the top-level body a shape belongs to
            return m.body(m.body_rootid[m.geom_bodyid[geom]]).name

        # Let it fall for a quarter of a second and watch for the knife touching Leo.
        touched = False
        lowest_before_touch = float("inf")
        while d.time < 0.25:
            mujoco.mj_step(m, d)
            if any({owner(c.geom1), owner(c.geom2)} == {"knife", "leo"} for c in d.contact):
                touched = True
            if not touched:
                lowest_before_touch = min(lowest_before_touch, float(d.qpos[knife + 2]))

        self.assertTrue(touched, "the knife never touched Leo")
        self.assertGreater(lowest_before_touch, hand[2] - 0.03, "the knife fell past the hand before touching")

    def test_the_manifest_puts_each_mesh_where_mujoco_has_it(self):
        """The manifest tells Blender where to put each mesh file. Following it must land every mesh exactly where MuJoCo has it.

        This is easy to get wrong: when MuJoCo loads a mesh it shifts and turns it, and the manifest has to undo that. So for a sample of meshes we read the points from the file, place them as the manifest says, and compare with the points MuJoCo holds.
        """
        m = self.m
        manifest = scene_v02.manifest(m)
        meshes = [(body["name"], shape) for body in manifest["bodies"] for shape in body["geoms"] if shape["type"] == "mesh"]
        self.assertGreater(len(meshes), 200)

        # Test all meshes of the people, the knife, the high chair and the cart, and every 23rd mesh of the rest.
        ours = [entry for entry in meshes if entry[0].startswith(("leo_", "father", "chef_knife", "high_chair", "cart_"))]
        self.assertGreater(len(ours), 15)
        for _, shape in ours + meshes[::23]:
            with self.subTest(shape["name"] or shape["mesh"]):
                # The points as written in the file (.obj is text; the cart's .stl files are binary: an 84-byte
                # header, then 50 bytes per triangle holding a normal and three corners), placed as the manifest says.
                path = os.path.join(ROOT, shape["file"])
                if path.endswith(".obj"):
                    with open(path) as f:
                        in_file = np.array([line.split()[1:4] for line in f if line.startswith("v ")], float)
                else:
                    triangle = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("pad", "<u2")])
                    in_file = np.fromfile(path, triangle, offset=84)["corners"].reshape(-1, 3).astype(float)
                from_manifest = (in_file * shape["scale"]) @ rotation(shape["quat"]).T + shape["pos"]

                # The same mesh as MuJoCo holds it, in the same frame (that of its body).
                geom = shape["id"]
                mesh = m.geom_dataid[geom]
                points = m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
                in_mujoco = points @ rotation(m.geom_quat[geom]).T + m.geom_pos[geom]

                # About 100 points of the file must each coincide with a MuJoCo point (to 0.01 mm).
                sample = from_manifest[::max(1, len(from_manifest) // 100)]
                distance_to_nearest = np.linalg.norm(sample[:, None, :] - in_mujoco[None, :, :], axis=2).min(axis=1)
                self.assertLess(distance_to_nearest.max(), 1e-5)

    def test_a_changed_state_gives_a_changed_picture(self):
        """A renderer is one call: render(state, camera) gives a picture. The Blender renderer will offer the same call, so this pins down what it must do."""
        m = self.m
        renderer = scene_v02.Preview(m)
        try:
            start = scene_v02.state(m, self.d)
            picture = renderer.render(start, "top")
            self.assertEqual(picture.shape, (640, 896, 3))  # height, width, RGB
            self.assertGreater(len(np.unique(picture.reshape(-1, 3), axis=0)), 1000, "the picture is nearly blank")

            # Move the knife 15 cm: the picture must change.
            moved = mujoco.MjData(m)
            scene_v02.set_state(m, moved, start)
            moved.qpos[m.joint("knife_free").qposadr[0] + 1] -= 0.15
            mujoco.mj_forward(m, moved)
            picture_moved = renderer.render(scene_v02.state(m, moved), "top")
            self.assertGreater(int((picture != picture_moved).any(axis=2).sum()), 200)

            # The start state again must give the start picture again. MuJoCo's renderer is not
            # exact to the last bit between calls, so allow each pixel to differ by 2 levels of 255.
            picture_again = renderer.render(start, "top")
            self.assertLessEqual(int(np.abs(picture_again.astype(int) - picture).max()), 2)
        finally:
            renderer.close()
