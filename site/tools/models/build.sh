#!/bin/bash
# build.sh <id>: export, pack, validate and check one model. NDL_ROOT: the work folder. BLENDER: the program, if it is not on the PATH.
set -euo pipefail
id=${1:?usage: build.sh <id>}
cd "$(dirname "${BASH_SOURCE[0]}")"
root=${NDL_ROOT:-$HOME/work/nepali-dress}
export PYTHONPATH=.
# pipefail keeps the exit status of Blender, so an old export cannot pass as a new one
"${BLENDER:-blender}" -b --python-use-system-env --python-exit-code 3 -P export.py -- "$id" 2>&1 | { grep -vE 'CUEW|^\s*$|^[0-9:]+\.[0-9]+ .*(INFO|io_scene)|Info' || true; } | tail -12
node pack.mjs "$id" "$root/3d/build" "$root/3d/tex" "$root/3d/out"
node check.mjs "$root/3d/out" "$root/3d/web" "$id.glb" "$id-lite.glb"
