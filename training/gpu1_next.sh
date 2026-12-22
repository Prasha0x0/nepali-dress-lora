#!/bin/bash
# gpu1 after SD 1.5: 48 development images (does the old v6 LoRA help?), then the test images that need no choice, then the checkpoints of klein v7.
export HF_HOME=$HOME/work/nepali-dress/hf
cd ~/work/nepali-dress/train; PY=.venv/bin/python; L=../logs/devloop.log; H=work/nepali-dress
rsync -a h0:$H/backup/gpu3/runs/klein_v6/step_001000/pytorch_lora_weights.safetensors ../lora_dev/v6_1000/ --mkpath
while tmux has-session -t =run7 2>/dev/null; do sleep 2; done
grep -q TRAIN_DONE ../logs/sd15_v7.log || { echo "Error: SD 1.5 did not finish" >> $L; }
for x in "klein_ref " "v6_1000 --lora ../lora_dev/v6_1000"; do set -- $x; n=$1; shift
  $PY make_jobs.py --prompts eval_prompts_app.json --field prompt_app --split dev --system $n --enrich final >> $L; $PY klein_gen.py --jobs jobs_dev_$n.jsonl "$@" >> $L 2>&1; done
rsync -a ../gen/dev/klein_ref ../gen/dev/v6_1000 h0:$H/backup/gen_dev/ --mkpath & 
echo V6_DEV_DONE >> $L
# The frozen test images that need no choice: the rest of klein_detail, and SD 1.5 v7 in the app path.
rsync -a h0:$H/backup/gpu1/gen/test ../gen/
sha256sum nepali_dress_lora.py | grep -q ^24bc0468d90c01b2 && sha256sum details.json | grep -q ^ac544ca1daee0450 && sha256sum eval_prompts_app.json | grep -q ^03245f939531f45b || echo "Error: a frozen file changed" >> $L
$PY make_jobs.py --prompts eval_prompts_app.json --field prompt_app --split test --system klein_detail --enrich final >> $L; $PY klein_gen.py --jobs jobs_test_klein_detail.jsonl >> $L 2>&1
$PY make_jobs.py --split test --system sd15_v3 >> $L; $PY app_gen.py --jobs jobs_test_sd15_v3.jsonl --app nepali_dress_lora.py --lora ../runs/sd15_v7/step_001250 >> $L 2>&1
for d in app_fast klein_detail sd15_v3; do echo "$d $(ls ../gen/test/$d/*.png | wc -l)" >> $L; done; echo TEST3_DONE >> $L
rsync -a ../gen/test h0:$H/backup/gen_test/ --mkpath &
# klein v7 trains on gpu4. Make the development images of each milestone as it arrives on h0.
for s in 500 750 1000 1250 1500 1750 2000; do
  until ssh -o ConnectTimeout=15 h0 "[ -f $H/backup/lora_dev/v7_$s/OK ]" 2>/dev/null; do sleep 15; done
  rsync -a h0:$H/backup/lora_dev/v7_$s ../lora_dev/
  $PY make_jobs.py --prompts eval_prompts_app.json --field prompt_app --split dev --system v7_$s --enrich final >> $L; $PY klein_gen.py --jobs jobs_dev_v7_$s.jsonl --lora ../lora_dev/v7_$s >> $L 2>&1
  echo "DEV_READY v7_$s" >> $L; rsync -a ../gen/dev/v7_$s h0:$H/backup/gen_dev/ &
done
