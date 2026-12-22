"""Stop if a training list has a photo of the removal list or of the test split. python check_clean.py list.jsonl removal.csv metadata.jsonl"""
import csv
import json
import sys

rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
bad = {r["id"] for r in csv.DictReader(open(sys.argv[2], encoding="utf-8"))}
test = {m["id"] for m in map(json.loads, open(sys.argv[3], encoding="utf-8")) if m["split"] != "train"}
hit = [r["id"] for r in rows if r["id"] in bad or r["id"] in test]
print("training photos:", len(rows), "removal list:", len(bad), "test photos:", len(test), "conflicts:", hit)
sys.exit(bool(hit) or not bad or not test)
