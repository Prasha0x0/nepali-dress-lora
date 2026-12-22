"""Stop if a training list has a photo of the test split, or no test split exists. python check_clean.py list.jsonl metadata.jsonl"""
import json
import sys

rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
test = {m["id"] for m in map(json.loads, open(sys.argv[2], encoding="utf-8")) if m["split"] != "train"}
hit = [r["id"] for r in rows if r["id"] in test]
print("training photos:", len(rows), "test photos:", len(test), "conflicts:", hit)
sys.exit(bool(hit) or not test)
