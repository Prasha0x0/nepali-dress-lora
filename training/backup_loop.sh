#!/bin/bash
# Copy runs, logs and images to the storage host again and again (2 minutes between copies). Usage: backup_loop.sh <job> <host>
shopt -s nullglob
cd ~/work/nepali-dress || exit 1
mkdir -p runs logs gen seq/site blind
ssh -o BatchMode=yes "$2" "mkdir -p ~/work/nepali-dress/backup/$1"
while true; do
  timeout 1200 rsync -a --partial --exclude tmp_ckpt runs logs gen seq/site blind train/*.py train/*.jsonl "$2:work/nepali-dress/backup/$1/" \
    && date -u +"%FT%TZ ok" >> logs/backup.log || date -u +"%FT%TZ FAILED" >> logs/backup.log
  sleep 120
done
