"""Build the fact list from CounterFact: subject, relation, prompt, true answer.

16 relations with many distinct answers, so that a donor's answer usually
differs from the recipient's. One fact per (relation, subject).
"""
import json, sys

RELATIONS = ["P17", "P27", "P495", "P37", "P103", "P1412", "P364", "P176",
             "P178", "P449", "P413", "P106", "P136", "P937", "P36", "P131"]

src, dst = sys.argv[1], sys.argv[2]
data = json.load(open(src))
seen, facts = set(), []
for r in data:
    rr = r["requested_rewrite"]
    rel = rr["relation_id"]
    if rel not in RELATIONS:
        continue
    key = (rel, rr["subject"])
    if key in seen:
        continue
    seen.add(key)
    tmpl = rr["prompt"]
    if tmpl.count("{}") != 1:
        continue
    facts.append({
        "id": len(facts),
        "relation": rel,
        "subject": rr["subject"],
        "template": tmpl,
        "prompt": tmpl.format(rr["subject"]),
        "prefix": tmpl[: tmpl.index("{}")] + rr["subject"],  # text up to the last subject token
        "answer": rr["target_true"]["str"],
    })
json.dump(facts, open(dst, "w"))
from collections import Counter
print(len(facts), Counter(f["relation"] for f in facts))
