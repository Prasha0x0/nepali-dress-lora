#!/bin/bash
# gpu1 after the frozen test images: train klein v7 (1000 steps), then make the development images of steps 500, 750 and 1000.
export HF_HOME=$HOME/work/nepali-dress/hf
cd ~/work/nepali-dress/train || exit 1; PY=.venv/bin/python; L=../logs/devloop.log; H=work/nepali-dress
until grep -q TEST3_DONE $L; do sleep 3; done
tmux new -d -s testcopy "until grep -q PREP_OK $PWD/../logs/klein_v7.log 2>/dev/null; do sleep 5; done; rsync -a --bwlimit=700 $PWD/../gen/test h0:$H/backup/gen_test/ --mkpath && echo TEST_COPIED >> $PWD/$L"      # after the downloads: a full upload blocks them
tmux kill-session -t =next 2>/dev/null; sleep 2
rsync -a h0:$H/bundle/train/run_anywhere.sh ./ || { echo "Error: h0 does not answer" >> $L; exit 1; }
ssh h0 "bash /tmp/h0_gpu1.sh" >> $L 2>&1
echo "klein v7 starts on gpu1" >> $L
KLEIN_STEPS=1000 bash run_anywhere.sh klein
for s in 500 750 1000; do
  c=../runs/klein_v7/step_$(printf %06d $s); [ -f $c/pytorch_lora_weights.safetensors ] || { echo "Error: no step $s" >> $L; continue; }
  $PY make_jobs.py --prompts eval_prompts_app.json --field prompt_app --split dev --system v7_$s --enrich final >> $L
  $PY klein_gen.py --jobs jobs_dev_v7_$s.jsonl --lora $c >> $L 2>&1
  echo "DEV_READY v7_$s" >> $L; rsync -a ../gen/dev/v7_$s h0:$H/backup/gen_dev/ --mkpath
done
echo KLEIN_DEV_DONE >> $L
