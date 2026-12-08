"""Step 0: which two-hop items each model answers correctly on its own.

usage: python probe_items.py <out.json>
"""
import sys, json
from mh_common import MODELS, items, encode, load, greedy_hits, answer_of, first_token

out = {}
its = items()
for short in MODELS:
    tok, model = load(short)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    res = {}
    for rel in ("capital", "language"):
        encs = [encode(tok, rel, it["city"], answer_of(it, rel)) for it in its]
        ok_idx = [i for i, e in enumerate(encs) if e is not None]
        hits = greedy_hits(model, [encs[i] for i in ok_idx], pad)
        res[rel] = {its[i]["city"]: h for i, h in zip(ok_idx, hits)}
        print(short, rel, "correct", sum(hits), "of", len(ok_idx), flush=True)
    single = {c: first_token(tok, b)[1] == 1 for c, (b, *_r) in
              __import__("mh_common").COUNTRIES.items()}
    res["bridge_single_token"] = single
    out[short] = res
    del model
json.dump(out, open(sys.argv[1], "w"), indent=1)
