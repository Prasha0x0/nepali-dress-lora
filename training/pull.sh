#!/bin/bash
# Runs on h0. Pull only the newest complete checkpoint and the log of a run from a GPU machine. bash pull.sh gpu2 klein_v6
H=$1; R=$2; D=$HOME/work/nepali-dress/backup/$R; mkdir -p $D; L=$HOME/work/nepali-dress/logs/pull_$R.log
while true; do
  N=$(ssh -o BatchMode=yes -o ConnectTimeout=15 $H "cd ~/work/nepali-dress/runs/$R && for d in step_*; do [ -f \$d/state.pt ] && echo \$d; done | tail -1")
  if [ -n "$N" ] && [ ! -f $D/$N/.verified ]; then
    S=$(date +%s)
    # The trainer deletes old checkpoints. Hard links keep this one until the copy is complete.
    ssh -o ConnectTimeout=15 $H "cd ~/work/nepali-dress/runs && mkdir -p hold_$R && ls -d hold_$R/* 2>/dev/null | grep -v $N | xargs -r rm -rf; [ -d hold_$R/$N ] || cp -al $R/$N hold_$R/$N"
    if timeout 1500 rsync -a --partial-dir=.part $H:work/nepali-dress/runs/hold_$R/$N $D/; then
      A=$(ssh -o ConnectTimeout=15 $H "cd ~/work/nepali-dress/runs/hold_$R/$N && sha256sum state.pt pytorch_lora_weights.safetensors"); B=$(cd $D/$N && sha256sum state.pt pytorch_lora_weights.safetensors)
      [ -n "$A" ] && [ "$A" = "$B" ] && touch $D/$N/.verified && echo "$(date -u +%T) $N ok in $(( $(date +%s) - S )) s" >> $L
    else echo "$(date -u +%T) $N FAILED" >> $L; fi
  fi
  timeout 60 rsync -a $H:work/nepali-dress/runs/$R/loss.csv $H:work/nepali-dress/logs/$R.log $D/ 2>/dev/null
  sleep 15
done
