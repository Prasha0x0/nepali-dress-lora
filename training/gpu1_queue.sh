#!/bin/bash
# gpu1 (T4) after the reserve run stops: the site sequences. Then the test images of round 2, when queue/round2.sh exists.
export HF_HOME=$HOME/work/nepali-dress/hf
cd ~/work/nepali-dress/train || exit 1; L=../logs/devloop.log; H=work/nepali-dress
while pgrep -f "[k]lein_train.py --manifest" > /dev/null; do sleep 3; done; sleep 12
while pgrep -f "[k]lein_train.py --manifest" > /dev/null; do sleep 3; done      # run_anywhere.sh can start it again
while tmux has-session -t =appcheck 2>/dev/null; do sleep 5; done      # the T4 check of the app goes first
echo "SEQ_START" >> $L
bash seq3.sh; rsync -a ../seq h0:$H/backup/ ; rsync -a /tmp/sq3_r.jpg /tmp/sq3_b.jpg h0:$H/backup/seq/ && echo "SEQ_SAVED" >> $L
until [ -f round2.sh ]; do rsync -a h0:$H/queue/round2.sh ./ 2>/dev/null; sleep 10; done
bash round2.sh >> $L 2>&1; echo "ROUND2_END" >> $L
