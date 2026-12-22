#!/bin/bash
# gpu1 after SD 1.5: 48 development images (does the old v6 LoRA help?), then klein v7 at once.
export HF_HOME=$HOME/work/nepali-dress/hf
cd ~/work/nepali-dress/train; PY=.venv/bin/python; L=../logs/devloop.log; H=work/nepali-dress
rsync -a h0:$H/backup/gpu3/runs/klein_v6/step_001000/pytorch_lora_weights.safetensors ../lora_dev/v6_1000/ --mkpath
while tmux has-session -t =run7 2>/dev/null; do sleep 2; done
grep -q TRAIN_DONE ../logs/sd15_v7.log || { echo "Error: SD 1.5 did not finish" >> $L; }
for x in "klein_ref " "v6_1000 --lora ../lora_dev/v6_1000"; do set -- $x; n=$1; shift
  $PY make_jobs.py --prompts eval_prompts_app.json --field prompt_app --split dev --system $n --enrich final >> $L; $PY klein_gen.py --jobs jobs_dev_$n.jsonl "$@" >> $L 2>&1; done
rsync -a ../gen/dev/klein_ref ../gen/dev/v6_1000 h0:$H/backup/gen_dev/ --mkpath & 
echo V6_DEV_DONE >> $L
scp -q h0:$H/bundle/train/run_anywhere.sh .; cd ~/work/nepali-dress; tmux new -d -s run7 "bash train/run_anywhere.sh klein"; wait
