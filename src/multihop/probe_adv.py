"""Which advanced-task items each small model answers on its own:
person -> country -> capital, and hop 1 alone (city -> country).

usage: python probe_adv.py <out.json>
"""
import sys, json
from mh_common import items, person_items, encode_task, load, greedy_hits

out = {}
for short in ("qwen05", "smol360"):
    tok, model = load(short)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    res = {}
    for task, rel, its, key in (("person", "capital", person_items(), "capital"),
                                ("hop1", "country", items(), "bridge")):
        encs = [encode_task(tok, task, rel, it["city"], it[key]) for it in its]
        idx = [i for i, e in enumerate(encs) if e is not None]
        hits = greedy_hits(model, [encs[i] for i in idx], pad)
        res[task] = {its[i]["city"]: h for i, h in zip(idx, hits)}
        print(short, task, "correct", sum(hits), "of", len(idx), "(encodable", len(idx), "of", len(its), ")", flush=True)
    out[short] = res
    del model
json.dump(out, open(sys.argv[1], "w"), indent=1)
