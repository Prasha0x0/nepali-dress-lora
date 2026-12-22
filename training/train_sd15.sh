export HF_HOME=$HOME/work/nepali-dress/hf
cd ~/work/nepali-dress/train; PY=.venv/bin/python; L=../logs/sd15_v6.log
until grep -q "SETUP_DONE" /tmp/setup2.log; do sleep 5; done
$PY check_clean.py v6_all.jsonl ../data/v6/metadata.jsonl >> $L 2>&1 || { echo "Error: the list is not clean" >> $L; exit 1; }
for try in 1 2 3; do
  $PY sd15_train.py --manifest v6.jsonl --images ../data/v6m --cache ../cache/v6 --out ../runs/sd15_v6 --init lora_v2 --steps 1250 --save-every 125 \
    --shares "$($PY shares.py v6.jsonl)" >> $L 2>&1 && break
  sleep 10
done
