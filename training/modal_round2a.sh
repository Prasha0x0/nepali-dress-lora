#!/bin/bash
# modal1, after the development images: the 72 test images of klein_detail for round 2 (they need no choice), then the site sequences.
W=$HOME/work/nepali-dress; export HF_HOME=$W/hf; cd $W/train || exit 1; PY=.venv/bin/python; L=../logs/dev.log; H=work/nepali-dress; O=../gen_l40
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
until grep -q "PACK6_READY" $L; do sleep 3; done
sha256sum details.json | grep -q ^ac544ca1daee0450 && sha256sum eval_prompts_app.json | grep -q ^03245f939531f45b || { say "Error: a frozen file changed"; exit 1; }
$PY make_jobs.py --prompts eval_prompts_app.json --field prompt_app --split test --system klein_detail --enrich final --out $O >> $L; $PY klein_gen.py --jobs jobs_test_klein_detail.jsonl >> $L 2>&1
rsync -a $O/test h0:$H/backup/gen_r2/ --mkpath; say "TEST_DETAIL_DONE $(ls $O/test/klein_detail/*.png | wc -l)"
until grep -q "MODAL_DEV_DONE" $L; do sleep 3; done
bash seq3.sh; rsync -a ../seq /tmp/sq3_r.jpg /tmp/sq3_b.jpg h0:$H/backup/seq_l40/ --mkpath && say "SEQ_SAVED $(ls -d ../seq/retry4/*/ ../seq/base28/*/ | wc -l)"
