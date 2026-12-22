#!/bin/bash
# modal1, after the choice: the 72 test images of klein_lora, then the blind set of round 2. Start: bash modal_round2b.sh <choice.env>
# choice.env: RUN=klein_v7m STEP=001000 SHA=<sha256> S_haku_patasi=0 S_gunyu_cholo=0.6 S_bakkhu=1.0   (0 = the image of klein_detail)
W=$HOME/work/nepali-dress; export HF_HOME=$W/hf; cd $W/train || exit 1; PY=.venv/bin/python; L=../logs/dev.log; H=work/nepali-dress; O=../gen_l40
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
. $1; c=../runs/$RUN/step_$STEP
[ "$(sha256sum < $c/pytorch_lora_weights.safetensors | cut -d' ' -f1)" = "$SHA" ] || { say "Error: wrong LoRA file"; exit 1; }
until grep -q "TEST_DETAIL_DONE 72" $L; do sleep 2; done
mkdir -p $O/test/klein_lora
for d in haku_patasi gunyu_cholo bakkhu; do
  v=S_$d; s=${!v}; [ -n "$s" ] || { say "Error: no strength for $d"; exit 1; }
  $PY make_jobs.py --prompts eval_prompts_app.json --field prompt_app --split test --system klein_lora --enrich final --dress $d --out $O >> $L
  if [ "$s" = 0 ]; then for p in $(grep -o '"out": "[^"]*"' jobs_test_klein_lora.jsonl | cut -d'"' -f4); do cp $O/test/klein_detail/$(basename $p) $p; done
  else $PY klein_gen.py --jobs jobs_test_klein_lora.jsonl --lora $c --scale $s >> $L 2>&1; fi
done
say "TEST_LORA_DONE $(ls $O/test/klein_lora/*.png | wc -l)"; rsync -a $O/test h0:$H/backup/gen_r2/ --mkpath
$PY blind.py pack --gen $O/test --split test --systems klein_detail,klein_lora --out ../blind/test2 --seed 20261223 >> $L 2>&1 && $PY montage.py ../blind/test2 >> $L 2>&1 \
  && tar -C ../blind -czf ../blind/test2.tgz --exclude KEY.csv --exclude img test2 && rsync -a ../blind/test2 ../blind/test2.tgz h0:$H/blind/ --mkpath && say "PACKR2_READY" || say "Error: pack round 2"
