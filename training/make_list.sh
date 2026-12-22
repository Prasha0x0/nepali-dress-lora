#!/bin/bash
# Build the clean training list v6 from the data set on the storage host: checks, face boxes, weights. No GPU.
cd ~/work/nepali-dress/train || exit 1
PY=.venv/bin/python; D=../data/v6; set -e
ssh h0 'head -1 ~/work/nepali-dress/data/v3/STATUS.md' | grep -qi "^ready: set 6"
rsync -a --delete h0:work/nepali-dress/data/v3/ $D/
$PY v3_manifest.py $D/metadata.jsonl $D v6_set.jsonl --steps 2000 --min-side 350
grep -v -F -f <(tr -d ' \r' < $D/faint_logo_ids.txt | sed '/^$/d') v6_set.jsonl > v6_nologo.jsonl
$PY merge_sets.py $D v6_nologo.jsonl v0_keep.jsonl ../data/v0 ../data/v6m v6_all.jsonl
$PY check_clean.py v6_all.jsonl $D/metadata.jsonl
$PY faces.py v6_all.jsonl ../data/v6m v6_faces.jsonl /tmp/faces6.jpg 2>/dev/null
# Left out: photos of one shop with a plain modern robe (no blouse, no apron), a child-size mannequin, a far view.
DROP=$($PY -c "import json;print(\",\".join(r[\"id\"] for r in map(json.loads,open(\"$D/metadata.jsonl\",encoding=\"utf-8\")) if \"mapcha\" in r[\"source\"]))")
$PY weight_rows.py v6_faces.jsonl ../data/v6m v6.jsonl "4f25846,65b429,c6db362,$DROP"
$PY shares.py v6.jsonl
echo LIST_DONE
