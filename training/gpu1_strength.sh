#!/bin/bash
# gpu1 after the development images with strength 1.0: the same images with strength 0.6. The site sequences wait for the frozen test.
export HF_HOME=$HOME/work/nepali-dress/hf
cd ~/work/nepali-dress/train || exit 1; PY=.venv/bin/python; L=../logs/devloop.log; H=work/nepali-dress
until grep -q KLEIN_DEV_DONE $L; do sleep 3; done
for s in 1000 750 500; do
  c=../runs/klein_v7/step_$(printf %06d $s); [ -f $c/pytorch_lora_weights.safetensors ] || continue
  $PY make_jobs.py --prompts eval_prompts_app.json --field prompt_app --split dev --system v7_${s}_s06 --enrich final >> $L
  $PY klein_gen.py --jobs jobs_dev_v7_${s}_s06.jsonl --lora $c --scale 0.6 >> $L 2>&1
  echo "DEV_READY v7_${s}_s06" >> $L
done
echo STRENGTH_DONE >> $L; rsync -a --bwlimit=700 ../gen/dev/v7_*_s06 h0:$H/backup/gen_dev/
until grep -q TESTLORA_DONE $L; do sleep 5; done
bash seq3.sh
