#!/bin/bash
# Final klein LoRA on the clean list v6. Restarts after a crash and resumes from the last checkpoint.
export HF_HOME=$HOME/work/nepali-dress/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/work/nepali-dress/train; PY=.venv/bin/python; L=../logs/klein_v6.log
bash make_list.sh >> $L 2>&1; grep -q LIST_DONE $L || { echo "Error: no list" >> $L; exit 1; }
$PY klein_prep.py --manifest v6.jsonl --images ../data/v6m --cache ../cache/v6 --levels lo,hi >> $L 2>&1 || exit 1
for try in 1 2 3; do
  $PY klein_train.py --manifest v6.jsonl --cache ../cache/v6 --out ../runs/klein_v6 --steps 2000 --save-every 125 --keep-every 250 \
    --levels lo:0.5,hi:0.5 --no-ckpt-blocks 8 --shares "$($PY shares.py v6.jsonl)" >> $L 2>&1 && break
  sleep 10
done
