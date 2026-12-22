#!/bin/bash
# Waits for "ready: set 4" on h0, builds the clean list, and trains the final klein LoRA. gpu3 only.
export HF_HOME=$HOME/work/nepali-dress/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/work/nepali-dress/train; PY=.venv/bin/python; L=../logs/klein_v4.log; D=../data/v4
until ssh -o ConnectTimeout=10 h0 'head -1 ~/work/nepali-dress/data/v3/STATUS.md' 2>/dev/null | grep -qi "set [4-9]"; do sleep 20; done
sleep 5
rsync -a --delete h0:work/nepali-dress/data/v3/ $D/ >> $L 2>&1 || exit 1
rsync -a h0:work/nepali-dress/data/removal_round2.csv . >> $L 2>&1 || exit 1
$PY v3_manifest.py $D/metadata.jsonl $D v4_set.jsonl --steps 2000 >> $L 2>&1 || exit 1
$PY merge_sets.py $D v4_set.jsonl v0_keep.jsonl ../data/v0 ../data/v4m v4_all.jsonl >> $L 2>&1 || exit 1
# Safety: no photo of the removal list, and no id of the test split, may be in the training list.
$PY check_clean.py v4_all.jsonl removal_round2.csv $D/metadata.jsonl >> $L 2>&1 || { echo "Error: the list is not clean" >> $L; exit 1; }
$PY weight_rows.py v4_all.jsonl ../data/v4m v4.jsonl 4f25846,65b429 >> $L 2>&1 || exit 1
echo LIST_DONE >> $L
while tmux has-session -t =seq1 2>/dev/null; do sleep 3; done
while [ -f HOLD ]; do sleep 3; done
$PY klein_prep.py --manifest v4.jsonl --images ../data/v4m --cache ../cache/v4 --levels lo,hi >> $L 2>&1 || exit 1
SH=$($PY shares.py v4.jsonl)
for try in 1 2 3; do
  $PY klein_train.py --manifest v4.jsonl --cache ../cache/v4 --out ../runs/klein_v4 --steps 2000 --save-every 125 --keep-every 250 \
    --levels lo:0.5,hi:0.5 --no-ckpt-blocks 8 --shares "$SH" >> $L 2>&1 && break
  sleep 10
done
