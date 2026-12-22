#!/bin/bash
# Start or continue a training run on an empty GPU machine. Everything comes from the storage host (h0).
#   bash run_anywhere.sh klein|sd15 [prep]      "prep": only install, download and build the cache
# h0 pulls each new checkpoint with bin/pull.sh (backup/<run>). Only one machine may train a run at a time.
KIND=$1; ONLY=$2; W=$HOME/work/nepali-dress; H=work/nepali-dress
export HF_HOME=$W/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $W/train $W/logs $W/runs $W/cache $W/data $W/gen $W/blind; cd $W/train || exit 1
if [ "$KIND" = klein ]; then RUN=klein_v7; else RUN=sd15_v7; fi
L=$W/logs/$RUN.log; say() { echo "$(date -u +%H:%M:%S) $*" | tee -a $L; }
rsync -a h0:$H/bundle/train/ $W/train/ && rsync -a h0:$H/bundle/data/ $W/data/ || { say "Error: no bundle"; exit 1; }
[ "$KIND" = klein ] && { mkdir -p ../cache/v7; rsync -a h0:$H/bundle/cache/v7/ ../cache/v7/ & }     # text embeddings and latents (1.9 GB)
if [ ! -f .ready ]; then
  command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=$HOME/.local/bin:$PATH; }
  [ -d .venv ] || uv venv -q --python 3.12 .venv
  uv pip install -q -p .venv torch torchvision "transformers>=4.57" accelerate peft bitsandbytes sentencepiece protobuf pillow numpy safetensors \
    "huggingface_hub[hf_xet]" pandas scipy opencv-python-headless git+https://github.com/huggingface/diffusers && touch .ready || { say "Error: install"; exit 1; }
fi
PY=.venv/bin/python
wait                                       # the cache copy
PARTS=$KIND; [ "$KIND" = klein ] && $PY klein_prep.py --manifest v7.jsonl --images ../data/v6m --cache ../cache/v7 --levels lo,hi --check >> $L 2>&1 && PARTS=klein-light
$PY fetch.py $PARTS >> $L 2>&1 || { say "Error: download"; exit 1; }
$PY check_clean.py v7_all.jsonl ../data/v6/metadata.jsonl >> $L 2>&1 || { say "Error: the list is not clean"; exit 1; }
[ "$KIND" = klein ] && { $PY klein_prep.py --manifest v7.jsonl --images ../data/v6m --cache ../cache/v7 --levels lo,hi >> $L 2>&1 || { say "Error: prep"; exit 1; }; }
say "PREP_OK $KIND"
[ "$ONLY" = prep ] && exit 0
mkdir -p ../runs/$RUN
# The newest complete checkpoint on h0, from any machine. An interrupted copy leaves a short state.pt, so check the size too.
MIN=149000000; [ "$KIND" = sd15 ] && MIN=17000000
BEST=$(ssh h0 "cd $H/backup && for d in */runs/$RUN/step_* $RUN/step_*; do s=\$(stat -c %s \$d/state.pt 2>/dev/null || echo 0); [ \$s -ge $MIN ] && [ -f \$d/pytorch_lora_weights.safetensors ] && echo \$(basename \$d) \$d; done | sort | tail -1 | cut -d' ' -f2")
[ -n "$BEST" ] && rsync -a h0:$H/backup/$BEST ../runs/$RUN/ && say "start from $BEST"
echo "On h0 run now: bash ~/work/nepali-dress/bin/pull.sh <this host> $RUN   (h0 pulls the newest checkpoint; a push from here is slow)"
SH=$($PY shares.py v7.jsonl)
for try in 1 2 3; do
  if [ "$KIND" = klein ]; then
    $PY klein_train.py --manifest v7.jsonl --cache ../cache/v7 --out ../runs/$RUN --steps ${KLEIN_STEPS:-1000} --save-every 75 --keep-every 250 --levels lo:0.5,hi:0.5 \
      --no-ckpt-blocks 8 --shares "$SH" >> $L 2>&1 && break
  else
    $PY sd15_train.py --manifest v7.jsonl --images ../data/v6m --cache ../cache/v7 --out ../runs/$RUN --init lora_v2 --steps 1250 --save-every 125 --shares "$SH" >> $L 2>&1 && break
  fi
  sleep 10
done
rsync -a --exclude tmp_ckpt ../runs/$RUN/ h0:$H/backup/$RUN/; rsync -a $L h0:$H/backup/$RUN/; say "RUN_END $RUN"
