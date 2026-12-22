#!/bin/bash
# build.sh <id>: export, pack, validate and check one model
set -e
id=$1
R=${NDL_ROOT:-~/work/nepali-dress}; cd $R/3d/gen
export PATH=$R/tools/node/bin:$PATH PLAYWRIGHT_BROWSERS_PATH=$R/tools/pw NODE_MODULES=$R/tools/js/node_modules
[ -e node_modules ] || ln -sfn $R/tools/js/node_modules node_modules
PYTHONPATH=. ../../tools/blender/blender -b --python-use-system-env --python-exit-code 3 -P export.py -- $id 2>&1 | grep -vE 'CUEW|^\s*$|^[0-9:]+\.[0-9]+ .*(INFO|io_scene)|Info' | tail -12
node pack.mjs $id ../build ../tex ../out
node check.mjs ../out ../web $id.glb $id-lite.glb
