#!/bin/bash
# New gpu1, beside and after klein v7: get the distilled model during the training, then make the development images of
# steps 500, 750 and 1000 with strength 1.0 and 0.6.
export HF_HOME=$HOME/work/nepali-dress/hf
cd ~/work/nepali-dress/train || exit 1; PY=.venv/bin/python; L=../logs/devloop.log; H=work/nepali-dress
until grep -q "^step 10 " ../logs/klein_v7.log 2>/dev/null; do sleep 5; done
nice $PY -c "from huggingface_hub import snapshot_download as s; s('black-forest-labs/FLUX.2-klein-4B', revision='e7b7dc27f91deacad38e78976d1f2b499d76a294', allow_patterns=['*.json','*/*'], max_workers=2)" >> ../logs/fetch4.log 2>&1 && echo "MODEL4_READY" >> $L
until grep -qE "RUN_END|TRAIN_DONE" ../logs/klein_v7.log; do sleep 3; done; sleep 5
for x in "1.0 " "0.6 _s06"; do set -- $x; for s in 1000 750 500; do
  c=../runs/klein_v7/step_$(printf %06d $s); [ -f $c/pytorch_lora_weights.safetensors ] || { echo "Error: no step $s" >> $L; continue; }
  $PY make_jobs.py --prompts eval_prompts_app.json --field prompt_app --split dev --system v7_$s$2 --enrich final >> $L
  $PY klein_gen.py --jobs jobs_dev_v7_$s$2.jsonl --lora $c --scale $1 >> $L 2>&1
  echo "DEV_READY v7_$s$2" >> $L
done; echo "SCALE_DONE $1" >> $L; done
