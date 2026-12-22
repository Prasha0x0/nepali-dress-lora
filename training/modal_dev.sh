#!/bin/bash
# modal1 (L40S), beside the training: the development images of klein_v7m and klein_v7b4 with strength 1.0, then 0.6, and the blind set.
W=$HOME/work/nepali-dress; export HF_HOME=$W/hf OMP_NUM_THREADS=2
cd $W/train || exit 1; PY=.venv/bin/python; L=../logs/dev.log; H=work/nepali-dress; O=../gen_l40
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
make() {  # system name, further options of klein_gen.py
  n=$1; shift; $PY make_jobs.py --prompts eval_prompts_app.json --field prompt_app --split dev --system $n --enrich final --out $O >> $L
  for t in 1 2 3; do $PY klein_gen.py --jobs jobs_dev_$n.jsonl "$@" >> $L 2>&1 && break; sleep 5; done
  say "DEV_READY $n $(ls $O/dev/$n/*.png | wc -l)"; rsync -a $O/dev/$n h0:$H/backup/gen_dev_l40/ --mkpath &
}
until grep -q "^step 10 " ../logs/klein_v7m.log 2>/dev/null; do sleep 2; done
make klein_ref
left="klein_v7m:500 klein_v7m:750 klein_v7m:1000 klein_v7b4:500 klein_v7b4:750 klein_v7b4:1000"; done_=""
while [ -n "$left" ]; do
  rest=""
  for x in $left; do r=${x%%:*}; s=${x##*:}; c=../runs/$r/step_$(printf %06d $s)
    if [ -f $c/DONE ]; then make ${r#klein_}_$s --lora $c --scale 1.0; done_="$done_ $x"; else rest="$rest $x"; fi; done
  left=$(echo $rest); sleep 3
done
$PY blind.py pack --gen $O/dev --split dev --systems klein_ref,v7m_500,v7m_750,v7m_1000,v7b4_500,v7b4_750,v7b4_1000 --out ../blind/dev6 --seed 6 >> $L 2>&1 && $PY montage.py ../blind/dev6 >> $L 2>&1 \
  && tar -C ../blind -czf ../blind/dev6.tgz --exclude KEY.csv --exclude img dev6 && rsync -a ../blind/dev6 ../blind/dev6.tgz h0:$H/blind/ --mkpath && say PACK6_READY || say "Error: pack 6"
for x in $done_; do r=${x%%:*}; s=${x##*:}; make ${r#klein_}_${s}_s06 --lora ../runs/$r/step_$(printf %06d $s) --scale 0.6; done
wait; rsync -a $O/dev/ h0:$H/backup/gen_dev_l40/dev/ && say "MODAL_DEV_DONE"
