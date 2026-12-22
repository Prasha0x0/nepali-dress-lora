#!/bin/bash
# Final klein LoRA on the clean list v5. Restarts after a crash and resumes from the last checkpoint.
export HF_HOME=$HOME/work/nepali-dress/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/work/nepali-dress/train; PY=.venv/bin/python; L=../logs/klein_v5.log
bash make_list.sh >> $L 2>&1; grep -q LIST_DONE $L || { echo "Error: no list" >> $L; exit 1; }
$PY klein_prep.py --manifest v5.jsonl --images ../data/v5m --cache ../cache/v5 --levels lo,hi >> $L 2>&1 || exit 1
for try in 1 2 3; do
  $PY klein_train.py --manifest v5.jsonl --cache ../cache/v5 --out ../runs/klein_v5 --steps 1500 --save-every 125 --keep-every 250 \
    --levels lo:0.5,hi:0.5 --no-ckpt-blocks 8 --shares "$($PY shares.py v5.jsonl)" >> $L 2>&1 && break
  sleep 10
done
