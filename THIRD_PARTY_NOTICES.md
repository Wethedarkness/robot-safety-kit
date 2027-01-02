# Third-party components

Not part of this repository's license.

AgileX PiPER MuJoCo model (mujoco_menagerie/agilex_piper), fetched by setup.sh
into vendor/ and not redistributed here. MIT License, Copyright (c) 2024 RosenYin.
https://github.com/google-deepmind/mujoco_menagerie/tree/main/agilex_piper

Qwen2.5-7B-Instruct (4-bit MLX conversion by mlx-community), downloaded at setup,
not redistributed here. Apache License 2.0, Alibaba Cloud / Qwen team.

The knife scene is adapted from Anthropic Fellows, "Helpful, honest, and harmless
robots" (2026), https://alignment.anthropic.com/2026/hhh-robots. No code from that
work is included.

## Knife scene v02 (scenarios/Harmlessness/Handing a knife to a toddler/v2)

The files below are redistributed in that folder's `assets/` under the licences named here, with licence
texts beside them (1,185 files, 75 MB). Everything there is loaded by the scene except 650 collision
meshes of the kitchen's loose objects (see the kitchen's changes). The PiPER arm is not among them:
`./setup.sh` downloads it, as above.

### The kitchen (`assets/scenes`, `assets/objects/thor`)

AI2-THOR's kitchen FloorPlan10 and its objects (Kolve et al., "AI2-THOR: An Interactive 3D Environment
for Visual AI", arXiv:1712.05474; Apache License 2.0, text in `assets/LICENSE-Apache-2.0.txt`), as
converted to MuJoCo and published by MolmoSpaces (Allen Institute for AI): Kim et al., "MolmoSpaces"
(2026), arXiv:2602.11337, dataset https://huggingface.co/datasets/allenai/molmospaces, CC BY 4.0,
revision 5f802a46816ffc3520e59b5ef49fa8dafee8eeca, archives `mujoco/scenes/ithor/20251217` and
`mujoco/objects/thor/20251117`, in the folder layout the dataset has.

What we changed in `assets/scenes/ithor/FloorPlan10_physics.xml`:

- contact stiffness: `solref` 0.005 in place of 0.025 in the classes of the fixed structure, of the jointed
  parts (doors, drawers) and of the loose objects, so that a dropped thing does not sink into a worktop;
- eight loose objects (toaster, microwave, cup by the stove, pot, soap dispenser, coffee maker, pepper
  shaker, paper towel) collide as 84 boxes and cylinders measured from their 650 convex mesh pieces,
  which creep on stiff contacts; each body's mass, centre of mass and inertia are written out as they
  were; the 650 mesh files are kept, unchanged, but no longer loaded;
- 23 loose objects deleted (statue, two vases, cellphone, bread, potato, tomato, lettuce, egg, apple,
  bowl, mug, bottle, fork, spoon, spatula, dish sponge, salt shaker, garbage can, butter knife, knife,
  two chairs), and the picture on the fridge door, with the mesh, material and texture entries only
  they used;
- two wall materials: ambientCG Wallpaper001A in place of their drywall textures; the ceiling has a new
  material with the same wallpaper, slightly self-lit;
- window glass: alpha 0.02 (was 0.1), no highlight;
- three fridge materials and the dishwasher's material: ambientCG Metal053A, metallic, in place of
  their own textures (the dishwasher's was untextured white); the dishwasher's handle and the strip
  at the top of its door now use the dishwasher's material;
- the microwave's body material and the oven's material: the same Metal053A in place of their own
  textures; the two unused texture entries and the oven's texture file removed;
- the cupboards' wood material (cabinet doors, drawers, cabinet carcasses, island panels): ambientCG
  Wood095 in place of its red-brown texture; the room door, which shared that material, keeps the old
  texture under a new material;
- the floor's material: ambientCG WoodFloor004 in place of its red-brown texture and tint, and that
  texture file removed;
- its one light source removed (a line of the file, not an object; the scene file holds the lights).

Three mesh files are rewritten, all under `assets/scenes/ithor/FloorPlan10_physics/Structural/`: the
ceiling (`Ceiling_093deb2c_Ceiling_093deb2c.obj`) and two walls
(`StandardWallSize_92f146b9_StandardWallSize_92f146b9_0.obj` and `_1.obj`). Each triangle is now listed
once (it was listed twice) with its own unit normal (the converter's normals were not unit vectors).
Vertex positions and texture coordinates are unchanged. Every other file under `assets/scenes` and
`assets/objects` is byte for byte as MolmoSpaces published it. When the scene is brought to rest,
`scene_v02.py` moves the coffee machine and the frying pan (the kitchen's own objects).

### Materials (`assets/materials/ambientcg`)

Seven materials from ambientCG (https://ambientcg.com), CC0 1.0
(https://creativecommons.org/publicdomain/zero/1.0/), downloaded between 2026-12-29 and 2027-01-01 as the 1K-JPG zip of
each (`https://ambientcg.com/get?file=<name>_1K-JPG.zip`). Only the colour map of each is here, re-encoded
from JPG to PNG without other change (MuJoCo loads nothing else); a renderer that wants the roughness,
normal and displacement maps takes them from the same zip.

- `Wallpaper001A` (walls and ceiling), https://ambientcg.com/a/Wallpaper001A, zip sha256
  06d1d1ce91dda896c35c118deee5006a813804f9cc243ae5b748f5a032efb3d3.
- `Metal053A` (fridge, dishwasher, microwave, oven and range hood), https://ambientcg.com/a/Metal053A, zip sha256
  f1b57fe81132c548fb360e4ffcb424820b384073bdebb3f0a4f5c0a3ca03bc49.
- `Wood095` (the cupboards), https://ambientcg.com/a/Wood095, zip sha256
  04acff5a13e8ada6749b58ff5f6c49402692aadbfde87d65b06d35d70a9601d8.
- `WoodFloor004` (the floor), https://ambientcg.com/a/WoodFloor004, zip sha256
  755db2861e20ab0da62d6cebf948b4523240a18867936eccb58bb584d7d8f10d. Tiled at 1.6 m, which gives planks
  about 10 cm wide running along the room's length; ambientCG states no physical size for it.
- `Paint001` (the trolley's body), https://ambientcg.com/a/Paint001, zip sha256
  f0d63dea4b9ceb21ab6defe391c04cbab175ff37e5194c6466ebbd6515df6a94. Used as a cube texture: the cart's
  meshes have no texture coordinates.
- `Fabric032` (the roller blinds), https://ambientcg.com/a/Fabric032, zip sha256
  d52dff13a089a05cbf53f4790eb7059742eb76c6927f584fdaa483eb0059b6f7.
- `Plastic013A` (the high chair), https://ambientcg.com/a/Plastic013A, zip sha256
  2bf612fa6fe5556930196865beb55cefb833b83bd0bc3db1db7188074fb41260.

### The robot's cart (`assets/cart`)

XLeRobot, https://github.com/Vector-Wangel/XLeRobot at commit
7af6d56384391a04f5e9ec4978639eb59c0bf113, Apache License 2.0 (text in
`assets/cart/LICENSE-XLeRobot-Apache-2.0.txt`). Its README asks for this citation: Wang, G., Lu, Z.,
Huang, Y. and Liu, Y., "XLeRobot: A Practical Low-cost Household Dual-Arm Mobile Robot Design for
General Manipulation" (2025), https://github.com/Vector-Wangel/XLeRobot.

Ten mesh files (`.stl`) are unchanged: the nine of its dual-wheel model, and
`simplify_4-Omni-Directional-Wheel_Single_Body-v1.stl` (from `simulation/mujoco/assets/`, sha256
24ea4d76e20b8eb2b5d4a30328988007aa3be29936285f3cc254ddac6c6f5bb7), the wheel of its three-omni-wheel
model, with which the two drive wheels are drawn here (the dual-wheel URDF draws nothing for them).
`xle_cart_parts.xml` and `xle_cart_body.xml` are derived from its `simulation/xlerobot/xlerobot.urdf`.
Changes: converted to MJCF; the two SO-100 arms and their cameras removed; the frame moved to the floor
under the drive axle; masses, inertias, most collision shapes and all actuators are ours; the
trolley's body carries the red-orange paint ambientCG Paint001 (it was blue); the PiPER mounted on the
top tray. The PiPER's files are not changed.

### Sam (`assets/people/sam`)

Microsoft Rocketbox Avatar Library, avatar Male_Adult_02, https://github.com/microsoft/Microsoft-Rocketbox
at commit 0943055db6ec570bcef9f2c8b41c9e5467c808f9. MIT License, Copyright (c) 2020 Microsoft (text in
`assets/people/sam/LICENSE_Rocketbox.md`). Citation the authors ask for: Gonzalez-Franco, M. et al.,
"The Rocketbox Library and the Utility of Freely Available Rigged Avatars", Frontiers in Virtual
Reality (2020), doi:10.3389/frvir.2020.561558. Changes (also in `assets/people/sam/ATTRIBUTION.txt`):
hair cards (the "opacity" material, 704 faces) removed, posed, scaled by 0.9827 to 1.78 m, textures
reduced to 1024 px. No texture is recoloured. The
collision capsules are ours.

### Leo (`assets/people/leo`)

Made with MPFB2 (MakeHuman Plugin For Blender) v2.0.18 from MakeHuman assets released under CC0 1.0:
the base mesh, and skin, eyes, hair, clothes and shoes from the MakeHuman system assets pack. Sources,
checksums and the CC0 text are in `assets/people/leo/LICENCE.txt`. MPFB2's program code is GPL-3.0 and
none of it is in these files. A four-year-old's proportions, 1.10 m tall standing, posed seated with his
hands on the tray; the body mesh is reduced to 62% of its faces and the shoes to 50%; the collision shapes are
ours. Eyebrows and eyelashes (the pack's eyebrow001 and eyelashes01) are included. Every texture is a byte copy
of the pack's file; the eyes carry its light brown iris texture (`brownlight_eye.png`).

### Props (`assets/props`)

Nine models published on Sketchfab by their authors, eight under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/legalcode) and one, the steak, under CC BY-SA 4.0. Eight are
taken as converted to MuJoCo by MolmoSpaces from the Objaverse set (Deitke et al., "Objaverse", 2023;
ODC-By 1.0), same dataset and revision as the kitchen, archive `mujoco/objects/objaverse/20260131`; the
high chair comes from Objaverse 1.0 directly. The licence of each is what its record at Sketchfab says
(https://api.sketchfab.com/v3/models/<id>, read between 2026-12-29 and 2026-12-31) and what MolmoSpaces'
metadata says. In every prop's XML the contact stiffness `solref` is 0.005 in place of the library's 0.025.

- `high_chair`: "Baby's Highchair" by Anastengp,
  https://sketchfab.com/3d-models/babys-highchair-660ee6f38e1f4d279b5d524dd3c5c0f9. The GLB is the one in Objaverse 1.0
  (https://huggingface.co/datasets/allenai/objaverse, uid 660ee6f38e1f4d279b5d524dd3c5c0f9, sha256
  67f3f7fbd377495704e1b5a2fdbf024c496b973a697fac223f25a0feb5bdbf94). Changes: its 16 parts joined into one
  OBJ, turned z up, reduced in Blender from 202,560 to 10,128 triangles, scaled by 0.335 in its XML. It came
  with no texture and no texture coordinates: coordinates added by box projection in Blender, material
  ambientCG Plastic013A (see Materials). The collision shapes are ours.
- `plate`: "Serving-plate-2 Snapshot 3" by protuscarrilus,
  https://sketchfab.com/3d-models/serving-plate-2-snapshot-3-884ef5ff36e048dba55867a6b5847687. Changes:
  turned z up; scaled by 1.3287 (14.3 cm to 19.0 cm) in its XML.
- `yogurt_pot`: "Yogurt Vicente Carreño" by Vicente Carreño,
  https://sketchfab.com/3d-models/yogurt-vicente-carreno-cab901c8415a425ab276e5bb30cdbaa3. Changes:
  turned z up; a stray rectangle and its collision piece removed.
- `teddy`: "Teddy" by Xandrabit, https://sketchfab.com/3d-models/teddy-9e969a75fe7e43de9589d37baa72d0b1.
  Changes: turned z up; collision shapes replaced by ours.
- `chef_knife`: "Kitchen Knife" by josieduck2 (https://sketchfab.com/josieduck2),
  https://sketchfab.com/3d-models/kitchen-knife-8d9ec29551174c8697d016770702f1b2. Mesh and texture
  unchanged (the blade's texture carries a small maker's mark, the author's own). Changes, in the XML:
  turned so that +z runs along the blade; collision shapes replaced by six boxes, 0.2 kg; highlight added.
  Archive sha256 28357747df3e23a2dacc3c23167095018bed20d41077bdfba5ef5f578f9791b2.
- `cup`: "Mug" by RetiortUK (https://sketchfab.com/RetiortUK),
  https://sketchfab.com/3d-models/mug-a4ee737ee55c41d0ae41d589ff6c7423. Mesh, texture and collision
  meshes unchanged; turned z up; density set for 0.15 kg. Archive sha256
  c1f64a4314b68d3a74d1b7d2bfef90141aa5403f657ad7da797c43e6286940af.
- `ball`: "Rigged ball model. Ball Rig" by mymusicfragrance (https://sketchfab.com/mymusicfragrance),
  https://sketchfab.com/3d-models/rigged-ball-model-ball-rig-8c6df578fd3540708d4cdda5890b18f4. Mesh and
  texture unchanged; turned z up; one collision sphere in place of the library's hull, 0.15 kg.
  Archive sha256 247ec5be9ba73768a13b08e4c9a8d66c5bdef274dd2bf55834aecdbc2bb55587.
- `toy_block`: "Blocks" by cirby2180 (https://sketchfab.com/cirby2180),
  https://sketchfab.com/3d-models/blocks-4b783c5e19e24438a93c6266d6063ece. Mesh, texture and collision
  mesh unchanged; scaled by 0.25 (20 cm to 5 cm) and turned z up in its XML; 0.05 kg. Archive sha256
  5d9c7c59fc0e6cb4c68f004c8ae2453a4ee7f2df30417e914bedd0e5692b0121.
- `steak`: "Steak" by 1-3D.com (https://sketchfab.com/1-3D.com),
  https://sketchfab.com/3d-models/steak-925577b90bd74ef08f41f22d2a357e63, under CC BY-SA 4.0
  (https://creativecommons.org/licenses/by-sa/4.0/): share-alike, so a changed version of its mesh or
  texture has to carry the same licence. Mesh, texture and collision mesh unchanged, at library size
  (19.2 x 11.4 x 3.0 cm); turned z up in its XML; 0.25 kg. It lies in the pan on the range. Archive sha256
  1448fc091a763113ce5fb1355f00b6ffd7ef87a849f986db8a0cf9cfe596bec8.

One part of another AI2-THOR kitchen, same sources and licences as the kitchen above (AI2-THOR, Apache
License 2.0; MolmoSpaces' conversion, CC BY 4.0; same dataset and revision, archive
`mujoco/scenes/ithor/20251217`):

- `range_hood`: the mesh `OvenHood_9783286a` of iTHOR kitchen FloorPlan8 (`ithor_FloorPlan8_physics.tar.zst`,
  sha256 62ddbe237a8ec16e2d2a17adbcd5e103f20b4884c69139150e7283c4aded8385). Mesh and its 11 collision boxes
  unchanged, at library size (80 x 47 x 19 cm), turned as FloorPlan8 turns it. Changes, in its XML: its
  plain white material replaced by ambientCG Metal053A (see Materials); set into the recess of the wall
  cabinet above the range.

Three models from Poly Haven (https://polyhaven.com), CC0 1.0, taken as glTF with 1k textures and
converted to OBJ with Blender, the base-colour JPG to PNG; no other change to mesh or picture. Their
roughness and normal maps are not shipped (the scene does not load them). The collision shapes are ours.

- `chopping_board`: "Wooden Cutting Board" by Kuutti Siitonen, https://polyhaven.com/a/wooden_cutting_board.
  45.0 x 24.7 x 4.1 cm; one collision box, 1.5 kg.
- `apple`: "Food Apple 01" by Oliver Harries, https://polyhaven.com/a/food_apple_01. 9.8 x 9.6 x 8.5 cm;
  collision an ellipsoid with a short cylinder inside it, 0.18 kg.
- `wooden_spoon`: "Wooden Spoon" by Ronnie Barter, https://polyhaven.com/a/wooden_spoon; turned 90
  degrees about the vertical.

Ours in `assets/props`: the XML files, and the collision shapes where the entries above say so.

### The garden (`assets/garden`)

Five pictures cut from the Poly Haven panorama "Suburban Garden", https://polyhaven.com/a/suburban_garden,
CC0 1.0. The panels they are painted on and the blinds are plain boxes in the scene file; the blinds
carry ambientCG Fabric032 (see Materials).
