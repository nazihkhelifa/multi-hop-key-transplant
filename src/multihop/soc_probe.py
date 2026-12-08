"""Probe SOCRATES (Yang et al., 2024/2025) on the two small models.

For every query: greedy-generate up to 12 tokens after
  hop1  : r1(e1).prompt        -> e2 (the hidden bridge)
  hop2  : r2(e2).prompt        -> e3
  2-hop : r2(r1(e1)).prompt    -> e3   (bridge never written)
A hit means the generated text starts with one of the gold aliases (case-insensitive,
leading space/punctuation ignored). Zero-shot, prompts exactly as in the dataset.

usage: python soc_probe.py <out.json>
"""
import sys, csv, json, ast, re, time
import torch
from mh_common import load, DEV

ROOT = "../../"
rows = list(csv.DictReader(open(ROOT + "data/multihop/socrates/SOCRATES_v1.csv", encoding="utf-8")))

def aliases(row, e):
    out = {row[f"{e}.value"]}
    for col in (f"{e}.aliases", f"{e}.minimal_aliases"):
        try:
            v = ast.literal_eval(row[col])
        except Exception:
            continue
        stack = [v]
        while stack:
            x = stack.pop()
            if isinstance(x, str): out.add(x)
            elif isinstance(x, (list, tuple)): stack.extend(x)
    return sorted({a.strip() for a in out if a.strip()}, key=len, reverse=True)

def norm(s):
    return re.sub(r"^[\s\"'“”:,.-]+", "", s).lower()

def hit(gen, als):
    g = norm(gen)
    return any(g.startswith(a.lower()) for a in als)

@torch.no_grad()
def generate(tok, model, prompts, B=32, new=12):
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    outs = []
    for b in range(0, len(prompts), B):
        enc = tok(prompts[b: b + B], return_tensors="pt", padding=True).to(DEV)
        g = model.generate(**enc, max_new_tokens=new, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs

t0 = time.time()
res = {}
for short in ("qwen05", "smol360"):
    tok, model = load(short)
    r = {}
    for key, col, e in (("hop1", "r1(e1).prompt", "e2"), ("hop2", "r2(e2).prompt", "e3"), ("twohop", "r2(r1(e1)).prompt", "e3")):
        gens = generate(tok, model, [x[col] for x in rows])
        r[key] = [int(hit(g, aliases(x, e))) for g, x in zip(gens, rows)]
        r[key + "_gen"] = gens
        print(short, key, sum(r[key]), "/", len(rows), f"{time.time()-t0:.0f}s", flush=True)
    res[short] = r
    del model
res["uid"] = [x["uid"] for x in rows]
json.dump(res, open(sys.argv[1], "w"))

# summary by bridge type
import collections
for short in ("qwen05", "smol360"):
    print("\n", short)
    by = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
    for i, x in enumerate(rows):
        b = by[x["e2.rough_category"]]
        b[0] += 1; b[1] += res[short]["hop1"][i]; b[2] += res[short]["hop2"][i]; b[3] += res[short]["twohop"][i]
        b[4] += res[short]["hop1"][i] and res[short]["hop2"][i] and res[short]["twohop"][i]
    for k, (n, h1, h2, th, allk) in by.items():
        print(f"  bridge={k:13s} n={n:5d}  hop1 {h1:5d}  hop2 {h2:5d}  two-hop {th:5d}  all three {allk:5d}")
both = sum(1 for i in range(len(rows)) if res["qwen05"]["twohop"][i] and res["smol360"]["twohop"][i])
print("\ntwo-hop correct in BOTH models:", both)
