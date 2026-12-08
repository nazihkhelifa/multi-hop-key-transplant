"""Which CounterFact two-hop questions each small model answers on its own.

usage: python cf2_probe.py <items.json> <out.json>
"""
import sys, json, collections
from mh_common import load
from cf2_lib import encode, generate, hit

its = json.load(open(sys.argv[1]))
res = {}
for short in ("qwen05", "smol360"):
    tok, model = load(short)
    ok = [it for it in its if encode(tok, it) is not None]
    gens = generate(tok, model, [encode(tok, it) for it in ok])
    res[short] = {it["id"]: {"hit": hit(g, it["gold"]), "gen": g} for it, g in zip(ok, gens)}
    print(short, "correct", sum(v["hit"] for v in res[short].values()), "of", len(ok), flush=True)
    del model
json.dump(res, open(sys.argv[2], "w"), indent=1)
by = collections.defaultdict(lambda: [0, 0, 0, 0])
for it in its:
    a = res["qwen05"].get(it["id"], {}).get("hit", 0); b = res["smol360"].get(it["id"], {}).get("hit", 0)
    c = by[it["comp"]]; c[0] += 1; c[1] += a; c[2] += b; c[3] += a and b
for k, (n, a, b, both) in sorted(by.items()):
    print(f"{k:16s} n={n:4d}  qwen05 {a:4d}  smol360 {b:4d}  both {both:4d}")
print("both correct:", sum(v[3] for v in by.values()))
