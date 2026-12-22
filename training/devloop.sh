#!/bin/bash
# gpu1, after SD 1.5: development images of klein v6 (does a LoRA help? which step and strength?), then of each klein v7 checkpoint as it
# arrives. Between them: the rest of the test images of klein_detail.
export HF_HOME=$HOME/work/nepali-dress/hf
cd ~/work/nepali-dress/train; PY=.venv/bin/python; L=../logs/devloop.log; H=work/nepali-dress
while tmux has-session -t =run7 2>/dev/null; do sleep 3; done
grep -q TRAIN_DONE ../logs/sd15_v7.log || echo "Error: SD 1.5 did not finish" >> $L
dev() { # name lora_folder scale
  $PY make_jobs.py --prompts eval_prompts_app.json --field prompt_app --split dev --system $1 --enrich final >> $L
  if [ -n "$2" ]; then $PY klein_gen.py --jobs jobs_dev_$1.jsonl --lora ../lora_dev/$2 --scale $3 >> $L 2>&1; else $PY klein_gen.py --jobs jobs_dev_$1.jsonl >> $L 2>&1; fi
  rsync -a ../gen/dev/$1 h0:$H/backup/gen_dev/ --mkpath; echo "DEV_READY $1" >> $L; }
rsync -a h0:$H/backup/lora_dev/v6_500 h0:$H/backup/lora_dev/v6_1000 ../lora_dev/ --mkpath
dev klein_ref; dev v6_1000 v6_1000 1.0; dev v6_500 v6_500 1.0; dev v6_1000_s07 v6_1000 0.7
echo V6_DEV_DONE >> $L
rsync -a h0:$H/backup/gpu1/gen/test ../gen/
$PY make_jobs.py --prompts eval_prompts_app.json --field prompt_app --split test --system klein_detail --enrich final >> $L
$PY klein_gen.py --jobs jobs_test_klein_detail.jsonl >> $L 2>&1; rsync -a ../gen/test h0:$H/backup/gen_test/ --mkpath; echo KLEIN_DETAIL_TEST_DONE >> $L
for s in 500 750 1000 1250 1500 1750 2000; do
  until ssh h0 "[ -f $H/backup/lora_dev/v7_$s/OK ]"; do sleep 15; done
  rsync -a h0:$H/backup/lora_dev/v7_$s ../lora_dev/; dev v7_$s v7_$s 1.0
done
echo V7_DEV_DONE >> $L
