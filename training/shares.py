"""Shares of the dresses for a weighted list: equal, but a dress with few photos gets at most 1.5 times its natural share."""
import collections
import json
import sys

n = collections.Counter(json.loads(l)["dress"] for l in open(sys.argv[1], encoding="utf-8"))
s = {d: min(1 / len(n), 1.5 * c / sum(n.values())) for d, c in n.items()}
print(json.dumps({d: round(x / sum(s.values()), 3) for d, x in s.items()}))
