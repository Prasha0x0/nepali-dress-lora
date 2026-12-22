#!/bin/bash
# h0: fetch only the LoRA file of the milestone checkpoints of klein_v7 (75 MB each), and of klein_v6 step 1000 (development only)
cd ~/work/nepali-dress/backup; L=../logs/milestones.log
mkdir -p lora_dev/v6_1000 && rsync -a gpu2:work/nepali-dress/runs/dev_only/klein_v6/step_001000/pytorch_lora_weights.safetensors lora_dev/v6_1000/ && echo "v6_1000 ok" >> $L
mkdir -p lora_dev/v6_500 && cp gpu3/runs/klein_v6/step_000500/pytorch_lora_weights.safetensors lora_dev/v6_500/ && echo "v6_500 ok" >> $L
for s in 500 750 1000 1250 1500 1750 2000; do
  f=work/nepali-dress/runs/klein_v7/step_$(printf %06d $s)
  until ssh -o ConnectTimeout=15 gpu2 "[ -f $f/DONE ]" 2>/dev/null; do sleep 20; done
  mkdir -p lora_dev/v7_$s
  until timeout 900 rsync -a --partial-dir=.part gpu2:$f/pytorch_lora_weights.safetensors lora_dev/v7_$s/; do sleep 10; done
  [ "$(ssh gpu2 "sha256sum < $f/pytorch_lora_weights.safetensors")" = "$(sha256sum < lora_dev/v7_$s/pytorch_lora_weights.safetensors)" ] && touch lora_dev/v7_$s/OK && echo "$(date -u +%T) v7_$s ok" >> $L
done
