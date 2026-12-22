#!/bin/bash
# T4: the 72 test images of klein_lora for round 2. Runs only when h0 has queue/choice.env, for example:
#   LORA=backup/klein_v7m/step_001000  SHA=<sha256 of the LoRA file>  S_haku_patasi=0  S_gunyu_cholo=0.6  S_bakkhu=1.0
# Strength 0 means no LoRA, so the image is the one of klein_detail from round 1.
export HF_HOME=$HOME/work/nepali-dress/hf
cd ~/work/nepali-dress/train || exit 1; PY=.venv/bin/python; H=work/nepali-dress
rsync -a h0:$H/queue/choice.env ./ && . ./choice.env || { echo "Error: no choice.env"; exit 1; }
[ -n "$LORA" ] && [ -n "$SHA" ] || { echo "Error: choice.env is not complete"; exit 1; }
rsync -a h0:$H/$LORA/pytorch_lora_weights.safetensors ../lora_r2/ --mkpath
[ "$(sha256sum < ../lora_r2/pytorch_lora_weights.safetensors | cut -d' ' -f1)" = "$SHA" ] || { echo "Error: wrong LoRA file"; exit 1; }
sha256sum details.json | grep -q ^ac544ca1daee0450 && sha256sum eval_prompts_app.json | grep -q ^03245f939531f45b || { echo "Error: a frozen file changed"; exit 1; }
rsync -a h0:$H/backup/gen_test/test/klein_detail ../gen/test/ --mkpath; mkdir -p ../gen/test/klein_lora
for d in haku_patasi gunyu_cholo bakkhu; do
  v=S_$d; s=${!v}; [ -n "$s" ] || { echo "Error: no strength for $d"; exit 1; }
  $PY make_jobs.py --prompts eval_prompts_app.json --field prompt_app --split test --system klein_lora --enrich final --dress $d
  if [ "$s" = 0 ]; then for p in $(grep -o '"out": "[^"]*"' jobs_test_klein_lora.jsonl | cut -d'"' -f4); do cp ../gen/test/klein_detail/$(basename $p) $p; done
  else $PY klein_gen.py --jobs jobs_test_klein_lora.jsonl --lora ../lora_r2 --scale $s; fi
done
n=$(ls ../gen/test/klein_lora/*.png | wc -l); rsync -a ../gen/test/klein_lora h0:$H/backup/gen_test/test/ && echo "TESTLORA_DONE $n"
