# 3D figures of traditional dress in Nepal

The scripts in this folder make the site's three museum figures, `haku-patasi`, `gunyu-cholo` and `bakkhu`. They draw the cloth textures, cut the garments on the figure and simulate how the fabric falls. They also build each ornament as a 3D shape.

The mannequin has closed eyes and simple features by design. It does not depict a real person.

## Files

| File | What it does |
|---|---|
| `common.py` | Provides mesh helpers, sets up the studio lighting and camera, and makes contact sheets. |
| `body.py` | Sets the pose and skin weights and shapes the face and hands. |
| `drape.py` | Cuts the cloth, caches the cloth simulation, lets necklace strings settle on the clothes and bakes ambient occlusion. |
| `garments.py` | Builds the sashes, wraps, collars, piping, ties, hair and shoes. |
| `dress_haku.py`, `dress_gunyu.py`, `dress_bakkhu.py` | Each script builds one dress. |
| `ornaments.py`, `ornaments2.py` | Build the beads, pendants, earrings, bangles and anklets. |
| `textures_*.py` | Draw the cloth and stone textures with `numpy`. |
| `materials.py` | Defines the material table shared by the renders and the GLB files. |
| `part_text.json` | Holds the name and description of each part. The site uses the same text. |
| `catalog.py` | Reads the names and descriptions from `part_text.json` and sets the direction each part moves in the exploded view and the camera view for each close-up. |
| `export.py` | Exports raw GLB files, part data and point clouds from the Blender file. |
| `pack.mjs` | Sizes textures, applies PBR extensions, compresses the models, validates the glTF files and writes `models.json`. |
| `check.mjs` | Loads each GLB with three.js in headless Chromium and takes pictures. |
| `check_light.mjs` | Lights each figure as it appears on the site and measures the skin colour. |
| `posters.py` | Renders the posters, wide pictures and close-ups with Cycles. |
| `build.sh` | Runs `export.py`, `pack.mjs` and `check.mjs` for one model. |

## Tools

- Blender 5.2 runs without a display.
- Use Node 22 or later with `@gltf-transform/core`, `@gltf-transform/extensions`, `@gltf-transform/functions`, `meshoptimizer`, `sharp`, `gltf-validator`, `three` and `playwright`.
- The texture scripts use Python with `numpy`, `pillow`, `scipy` and `opencv-python-headless`. Install these packages with `uv`.

## Folders

The scripts read the root folder from the `NDL_ROOT` environment variable. It defaults to `~/work/nepali-dress`.

```
$NDL_ROOT/tools/blender       Blender
$NDL_ROOT/tools/hbm           the unpacked Human Base Meshes bundle, version 1.4.1
$NDL_ROOT/tools/js            node_modules
$NDL_ROOT/3d/gen              these scripts
$NDL_ROOT/3d/tex              textures (a, a2, a3, b, b2, c)
$NDL_ROOT/3d/build            Blender files, raw GLB files, contact sheets
$NDL_ROOT/3d/out              final files
```

## Build

1. Make the textures, using a separate output folder for each script. Run `python textures_a.py ../tex/a` and `python textures_a2.py ../tex/a2`, then follow the same pattern for `a3`, `b`, `b2` and `c`.
2. Build the dress with `PYTHONPATH=. blender -b --python-use-system-env -P dress_haku.py`. For a quick test, set `QUICK=1` to shorten the cloth simulation.
3. Run `bash build.sh haku-patasi` to export, compress and check the model.
4. Run `PYTHONPATH=. blender -b --python-use-system-env -P posters.py -- haku-patasi poster wide details` to render a 2:3 poster, a 16:9 picture and one square close-up for each part. To render only selected close-ups, pass `only=part,part` to `posters.py`, replacing `part,part` with the part names you want.

A build takes 3 to 8 minutes on 8 CPU cores. A second build is faster because it reuses the cached cloth simulations.

Blender writes file paths into each picture's metadata. Before you publish the pictures, save them again without metadata.

## Output for each model

- `<id>.glb` is the desktop model.
- `<id>-lite.glb` is the phone model, with fewer triangles and smaller textures.
- `<id>-points.bin` holds 60,000 points for the particle effect, with 12 bytes per point.
- `models.json` lists the parts, their descriptions, the close-up views and the file sizes. Each time `pack.mjs` runs, it also lists the pictures it finds in the output folder in `models.json`.

The GLB files use glTF 2.0. Measurements are in metres, with Y up. Each figure stands with its feet at the origin and faces +Z. Each garment part and each ornament has its own named node.

The models use `EXT_meshopt_compression`, `KHR_mesh_quantization`, `KHR_texture_transform`, `KHR_materials_sheen`, `KHR_materials_clearcoat` and `EXT_texture_webp`. The loader needs the meshopt decoder.

## Licences

- The mannequin uses `GEO-body_female_realistic` from Blender Studio's Human Base Meshes 1.4.1. The base mesh has a CC0 licence. The scripts change its pose, face and hands.
- For Gunyu Cholo and Bakkhu, I measured the median cheek colour and the median hand colour in each dress’s reference photos, leaving out shadows and highlights. I averaged the two colours for each figure. The warm light in the Haku Patasi photos gave the skin a pink cast, so I used the hue from the other two figures and set the luminance to 0.44, between the hand measurement of 0.40 and the cheek measurement of 0.53. The model files contain no reference photos or faces copied from them.
- The garments, ornaments, textures, texts and pictures are original work of this repository. No photo was copied into a texture.
