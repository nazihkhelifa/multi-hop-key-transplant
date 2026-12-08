"""Experiment A (multi-hop): rescue the recipient's reasoning failures with the donor's
hidden step, and diagnose each failure with the J-lens.

Items: city questions the DONOR answers correctly and the RECIPIENT gets wrong.
For each failure, plant the donor's thought for the SAME city into the recipient and check
whether the recipient now gives the correct capital.

Methods (at the recipient's city token; layers fixed from mh_swap.py, never re-tuned):
  full        : whole donor state, Plato's Key fact rotation, one layer
  country     : only the 18 country coordinates of the rotated donor state (label-free),
                with the band/alpha that mh_strict.py selected for cross_space
  random      : whole donor state through a random rotation (control)
  own_peer    : no donor. The recipient's own state for a DIFFERENT city of the same
                country that it answers correctly (does a better key from itself help?)

Diagnosis per failure:
  hop1_known  : recipient answers "<city> is a city in the country of" correctly
  bridge_rank : best J-lens rank of the correct country at the city token, workspace layers
  wrong_answer: what the recipient said instead

usage: python adv_rescue.py <donor> <recipient> <out.json>
"""
import sys, json, time
import numpy as np
import torch
from adv_lib import Pair, acc, wilson, ALL_BRIDGES
from mh_common import DEV, readout

donor, recip, out_path = sys.argv[1:4]
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
P = Pair(donor, recip)
lA, lB = P.lA, P.lB
cs = P.strict["cross_space"]
cs_start, cs_band, cs_alpha = cs["start_layer"], cs["band"], cs["alpha"]
cs_lA0 = P.donor_layer(cs_start, lA, lB)

fails = [it for it in P.items["city"] if P.knows(donor, "city", it["city"]) and not P.knows(recip, "city", it["city"])]
log(f"donor right / recipient wrong: {len(fails)} city questions")

# ---- diagnosis ----
diag = []
for it in fails:
    H = P.state("B", "city", it)
    ranks = [P.bridge_rank("B", l, H[l], it["bridge"]) for l in range(max(1, int(0.3 * P.LB)), P.LB - 1)]
    e = P.enc_B("city", it["city"], it["capital"])
    with torch.no_grad():
        lg = P.mB(input_ids=torch.tensor([e["ids"][: e["ans_start"]]], device=DEV)).logits[0, -1]
    diag.append({"city": it["city"], "country": it["country"], "hop1_known": P.knows(recip, "hop1", it["city"]),
                 "bridge_best_rank": int(min(ranks)), "said": P.tokB.decode([int(lg.argmax())]).strip()})

# ---- rescue ----
def fns_for(method):
    encs, fns = [], []
    for it in fails:
        e = P.enc_B("city", it["city"], it["capital"]); encs.append(e)
        hA = P.state("A", "city", it)
        if method == "full":
            z = P.rotate(hA[lA], lA, lB, "city", "city", "fact")
            fns.append(lambda l, h, z=z: z)
        elif method == "random":
            z = P.rotate(hA[lA], lA, lB, "city", "city", "random")
            fns.append(lambda l, h, z=z: z)
        elif method == "country":
            def fn(l, h, hA=hA):
                V, Vp = P.lens_vectors("B", l, tuple(ALL_BRIDGES))
                m = P.donor_layer(l, cs_lA0, cs_start)
                z = P.rotate(hA[m], m, l, "city", "city", "fact")
                return h + V @ (cs_alpha * (Vp @ z) - Vp @ h)
            fns.append(fn)
        elif method == "own_peer":
            peers = [p for p in P.items["city"] if p["country"] == it["country"] and p["city"] != it["city"]
                     and P.knows(recip, "city", p["city"])]
            if not peers:
                fns.append(lambda l, h: None)
            else:
                z = P.state("B", "city", peers[0])[lB]
                fns.append(lambda l, h, z=z: z)
    return encs, fns

res = {"donor": donor, "recipient": recip, "n_failures": len(fails), "layers": [lA, lB],
       "country_edit": {"start": cs_start, "band": cs_band, "alpha": cs_alpha}, "methods": {}}
for method in ("full", "country", "random", "own_peer"):
    encs, fns = fns_for(method)
    layers = list(range(cs_start, min(P.LB - 1, cs_start + cs_band))) if method == "country" else [lB]
    h = P.run(encs, fns, layers)
    res["methods"][method] = {"rescued": acc(h), "ci": wilson(h), "n": len(h), "hits": int(sum(h)), "raw": h}
    for d, x in zip(diag, h):
        d[method] = x
    log(f"{method:9s}: rescued {acc(h):.1%} {wilson(h)} ({int(sum(h))}/{len(h)})")

# ---- split by diagnosis ----
for key, test in (("hop1_known", lambda d: d["hop1_known"]), ("hop1_unknown", lambda d: not d["hop1_known"]),
                  ("bridge_formed(top10)", lambda d: d["bridge_best_rank"] < 10),
                  ("bridge_not_formed", lambda d: d["bridge_best_rank"] >= 10)):
    sub = [d for d in diag if test(d)]
    res.setdefault("by_diagnosis", {})[key] = {"n": len(sub), **{m: acc([d[m] for d in sub]) for m in ("full", "country", "random", "own_peer")}}
    log(f"  {key:22s} n={len(sub):3d} | " + " ".join(f"{m} {acc([d[m] for d in sub]):.0%}" for m in ("full", "country", "random", "own_peer")))
res["diagnosis"] = diag
json.dump(res, open(out_path, "w"), indent=1)
log("saved", out_path)
