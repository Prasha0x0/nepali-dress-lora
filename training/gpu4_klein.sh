#!/bin/bash
# klein v7 from step 0 on a machine without access to h0. Input: colab_klein.zip (scripts, list, photos).
W=$HOME/work/nepali-dress; mkdir -p $W/train $W/logs $W/runs/klein_v7 $W/cache; cd $W/train; L=$W/logs/klein_v7.log
export HF_HOME=$W/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1; say() { echo "$(date -u +%T) $*" >> $L; }
python3 -c "import zipfile;zipfile.ZipFile('$W/colab_klein.zip').extractall('.')" || exit 1
[ -d .venv ] || uv venv -q --python 3.12 .venv
uv pip install -q -p .venv torch==2.16.0 torchvision numpy pillow bitsandbytes scipy "diffusers @ git+https://github.com/huggingface/diffusers@6edb1d812d10133d8f76ffe8c7cd2a823ca63798" transformers==5.27.1 peft==0.22.0 accelerate==1.16.0 safetensors==0.8.0 huggingface_hub==2.8.0 hf_xet >> $L 2>&1 || { say "Error: install"; exit 1; }
say "installed"; P=.venv/bin/python
$P fetch.py klein >> $L 2>&1 || { say "Error: download"; exit 1; }; say "models ready"
$P klein_prep.py --manifest v7.jsonl --images photos --cache ../cache/v7 --levels lo,hi >> $L 2>&1 || { say "Error: prep"; exit 1; }; say "PREP_OK klein"
for try in 1 2 3; do
  $P klein_train.py --manifest v7.jsonl --cache ../cache/v7 --out ../runs/klein_v7 --steps 2000 --save-every 75 --keep-every 250 --levels lo:0.5,hi:0.5 --no-ckpt-blocks 8 --seed 42 --shares "$($P shares.py v7.jsonl)" >> $L 2>&1 && break; sleep 10
done; say "RUN_END klein_v7"
