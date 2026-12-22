# 3D figures of traditional dress in Nepal

The scripts in this folder make the site's three museum figures, `haku-patasi`, `gunyu-cholo` and `bakkhu`. They draw the cloth textures, cut the garments on the figure and simulate how the fabric falls. They also build each ornament as a 3D shape.

The mannequin has closed eyes and simple features by design. It does not depict a real person.

## Folders and tools

Use Linux with Bash, Node 22 or later, npm, uv and Blender 5.2. Blender runs without a display.

Start in the folder that contains this README (`site/tools/models` in the clone). Run the commands below in order in the same Bash shell. `NDL_ROOT` sets the work folder. Its default is `~/work/nepali-dress`.

```bash
export NDL_ROOT="$HOME/work/nepali-dress"
mkdir -p "$NDL_ROOT/3d"/{gen,tex,build,out,web} "$NDL_ROOT/tools"/{hbm,pw}
cp -a ./. "$NDL_ROOT/3d/gen/"
cd "$NDL_ROOT/3d/gen"
```

Install the pinned Node packages beside the scripts. `npm ci` reads `package.json` and `package-lock.json`. Keep `PLAYWRIGHT_BROWSERS_PATH` set so the browser checks find the same Chromium that Playwright installs here.

```bash
npm ci
export PLAYWRIGHT_BROWSERS_PATH="$NDL_ROOT/tools/pw"
npx playwright install-deps chromium
npx playwright install chromium
```

Install the Python packages for the texture scripts in a virtual environment.

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

The build uses `blender` on `PATH` by default. If Blender 5.2 is elsewhere, set `BLENDER` to the full path of its executable. Check the version before continuing.

```bash
export BLENDER="${BLENDER:-blender}"
"$BLENDER" --version
```

Download Human Base Meshes 1.4.1 from Blender Studio. Unpack the bundle into `$NDL_ROOT/tools/hbm`. Check the SHA-256 of the unpacked `.blend` file. The command should print `OK`. `body.py` checks the same file before loading the figure.

```bash
mesh="$NDL_ROOT/tools/hbm/human-base-meshes-bundle-v1.4.1/human_base_meshes_bundle.blend"
printf '%s  %s\n' '3c121505651140ceb4d69fd1d8923f7788ffadd81672f5be14845a5f2c75c137' "$mesh" | sha256sum --check
```

## Build one model

From `$NDL_ROOT/3d/gen`, make the six sets of textures. Each script takes its own output folder.

```bash
for set_name in a a2 a3 b b2 c; do
    mkdir -p "../tex/$set_name"
    .venv/bin/python "textures_$set_name.py" "../tex/$set_name" || break
done
```

Once all six sets are ready, build Haku Patasi. This writes `../build/haku-patasi.blend`. A Python error makes Blender exit with status 3. For a quick test, put `QUICK=1` before the Blender command to shorten the cloth simulation.

```bash
export PYTHONPATH=.
"$BLENDER" -b --python-use-system-env --python-exit-code 3 -P dress_haku.py
```

Render the pictures before packing so `pack.mjs` can list them in `models.json`. `posters.py` writes a 2:3 poster, a 16:9 picture and square close-ups to `../out`. The close-ups skip `mannequin` and `tika`. To select particular close-ups, add `only=part,part` with the part names you want.

```bash
"$BLENDER" -b --python-use-system-env --python-exit-code 3 \
    -P posters.py -- haku-patasi poster wide details
```

Export, pack and check the model.

```bash
bash build.sh haku-patasi
```

`build.sh` stops if the Blender export fails. The packer checks that every part has geometry and validates both GLBs before writing them to `../out`. The browser check loads both files in headless Chromium and saves pictures to `../web`. A clean check prints `console problems: []`.

For a separate check under the site's lighting, run the command below. It saves `../web/light_haku-patasi.jpg` and prints the rendered colours at both cheeks, the brow and the chin. All four points must hit the mannequin.

```bash
node check_light.mjs ../out ../web haku-patasi
```

For another dress, use the matching script and model ID in the same steps.

| Dress | Blender script | Model ID |
|---|---|---|
| Haku Patasi | `dress_haku.py` | `haku-patasi` |
| Gunyu Cholo | `dress_gunyu.py` | `gunyu-cholo` |
| Bakkhu | `dress_bakkhu.py` | `bakkhu` |

## Files

| File | What it does |
|---|---|
| `common.py` | Provides mesh helpers, sets up the studio lighting and camera, and makes contact sheets. |
| `body.py` | Loads the base mesh, sets the pose and skin weights, and shapes the face and hands. |
| `drape.py` | Cuts the cloth, caches the cloth simulation, lets necklace strings settle on the clothes and bakes ambient occlusion. |
| `garments.py` | Builds the sashes, wraps, collars, piping, ties, hair and shoes. |
| `ornaments.py`, `ornaments2.py` | Build the beads, pendants, earrings, bangles and anklets. |
| `textures_*.py` | Draw the cloth and stone textures. |
| `materials.py` | Defines the materials shared by the renders and the GLBs. It also records the skin colour measurements. |
| `part_text.json` | Holds the name and description of each part. The site uses the same text. |
| `catalog.py` | Reads the part text and sets the direction each part moves in the exploded view. It also sets the camera view for each close-up. |
| `export.py` | Writes raw GLBs, a point cloud, `<id>.parts.json` and `<id>.materials.json` to `../build`. |
| `pack.mjs` | Sizes textures, applies material extensions, compresses and validates both GLBs, and writes `models.json`. |
| `check.mjs`, `check_light.mjs` | Take browser pictures of the packed models and check the skin colour under the site's lighting, respectively. |
| `serve.mjs` | Serves local files to the browser checks. |
| `posters.py` | Renders the posters, wide pictures and close-ups with Cycles. |
| `build.sh` | Runs `export.py`, `pack.mjs` and `check.mjs` for one model. |

## Output for each model

The final files are in `$NDL_ROOT/3d/out`.

- `<id>.glb` is the desktop model.
- `<id>-lite.glb` is the phone model, with fewer triangles and smaller textures.
- `<id>-points.bin` holds 60,000 points for the particle effect, with 12 bytes per point.
- `models.json` lists the parts, descriptions, close-up views and file sizes. Each time `pack.mjs` runs, it also lists the pictures it finds for the model in the output folder.

The GLBs use glTF 2.0. Measurements are in metres, with Y up. Each figure stands with its feet at the origin and faces +Z. Each garment part and each ornament has its own named node.

The models use `EXT_meshopt_compression`, `KHR_mesh_quantization`, `KHR_texture_transform`, `KHR_materials_sheen`, `KHR_materials_clearcoat` and `EXT_texture_webp`. The loader needs the meshopt decoder.

## Licences

The three 3D dress models are free to use under Creative Commons Attribution 4.0 (CC BY 4.0). Credit Prashansa Tuladhar when you use them. I used a CC0 mesh from Blender Studio Human Base Meshes 1.4.1 as the base for the figure.

The scripts change the pose, face and hands of `GEO-body_female_realistic`. The fitted garment parts, the Bakkhu upper robe, the hair cap and the shafts of the Bakkhu boots also use surfaces adapted from the CC0 base mesh. All other garments, ornaments and textures are original work. The texts and pictures are original work too.

The comments above `SKIN` in `materials.py` record the median cheek and hand colours from the reference photos, with the number of photos for each measurement. The measurements leave out shadows and highlights. Gunyu Cholo and Bakkhu each use the average of their two colours. The warm light in the Haku Patasi photos gave the skin a pink cast. Haku Patasi uses the hue from the other two figures and a luminance of 0.44, between the hand measurement of 0.40 and the cheek measurement of 0.53. The reference photos are outside this repository. No photo was copied into a texture.

The scripts are under the MIT licence of the repository.
