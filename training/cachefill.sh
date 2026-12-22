cd ~/work/nepali-dress
while true; do
  rsync -a --exclude "*.tmp" cpu2:work/nepali-dress/kcache/out/ bundle/cache/v7/text/; rsync -a bundle/cache/v7/ gpu1:work/nepali-dress/cache/v7/
  n=$(ls bundle/cache/v7/text | wc -l); g=$(ssh gpu1 "ls work/nepali-dress/cache/v7/text | wc -l"); echo "$(date -u +%T) h0 $n gpu1 $g of 244" >> logs/cachefill.log
  [ "$n" -ge 244 ] && [ "${g:-0}" -ge 244 ] && break; sleep 20
done; echo CACHE_COMPLETE >> logs/cachefill.log
