"""Strict "country-only" swap: move only the hidden step (the bridge country), not the
whole city thought.

At the recipient's city word we edit only two J-lens coordinates: those of its own
country (Italy) and of the donor's country (Japan). Everything else in the hidden state
(the city identity "Milan", grammar, ...) is left exactly as it was. This is the
"patching in lens coordinates" of Gurnee et al. (2026), made cross-model.

  V = [v_own, v_donor]   recipient J-lens vectors at layer l (d x 2)
  c = pinv(V) h          the two coordinates of the recipient's state h
  h <- h + V (c_new - c)

Methods (all at the recipient's last city token):
  self_lens   : no donor. c_new = alpha * swap(c)         -> the J-lens paper's experiment
  cross_lens  : c_new = alpha * pinv(V) z_rot, where z_rot is the donor's city state
                rotated into the recipient (Plato's Key fact rotation). Only these two
                numbers come from the donor.
  cross_lens_random : same with a random rotation (control)
  full        : the whole rotated donor state (as in mh_swap.py), one layer
  rest_only   : the whole rotated donor state EXCEPT its two country coordinates,
                which are kept at the recipient's own values (moves "Kyoto" but not "Japan")

Edits can be applied at one layer or clamped over a band of layers (the J-lens paper
clamps over a band, because later layers can recompute "Italy" from "Milan").
Start layer, band width and alpha are chosen on validation swaps; results on test swaps.

usage: python mh_strict.py <donor> <recipient> <out.json>
"""
import sys, json, time, random, math, functools
import numpy as np
import torch
from mh_common import DEV, items, encode, load, greedy_hits, answer_of, first_token, pad_batch

donor, recip, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
ROOT = "../../"
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
rng = random.Random(0)
nprng = np.random.default_rng(0)

prev = json.load(open(ROOT + f"results/multihop/{donor}_to_{recip}.json"))
probe = json.load(open(ROOT + "results/multihop/probe.json"))
tokA, mA = load(donor); tokB, mB = load(recip)
padB = tokB.pad_token_id if tokB.pad_token_id is not None else tokB.eos_token_id
LA, LB = mA.config.num_hidden_layers, mB.config.num_hidden_layers
JA = torch.load(ROOT + f"data/multihop/jlens_{donor}.pt")["J"].to(DEV)
JB = torch.load(ROOT + f"data/multihop/jlens_{recip}.pt")["J"].to(DEV)
WUB = mB.lm_head.weight.detach().float()

# ---- same items, split and swaps as mh_swap.py (same seed, same order of rng calls) ----
ok = lambda m, rel, c: probe[m][rel].get(c, 0) == 1
cap_items = [it for it in items() if ok(donor, "capital", it["city"]) and ok(recip, "capital", it["city"])]
cities = sorted({it["city"] for it in cap_items}); rng.shuffle(cities)
val_c = set(cities[: len(cities) // 2])
def make_swaps(pool, max_n):
    sw = [(f, g) for f in pool for g in pool if f["country"] != g["country"] and f["capital"] != g["capital"]]
    rng.shuffle(sw); return sw[:max_n]
val_items = [it for it in cap_items if it["city"] in val_c]
test_items = [it for it in cap_items if it["city"] not in val_c]
val_sw = make_swaps(val_items, 160); test_sw = make_swaps(test_items, 400)
log("items", len(cap_items), "swaps val", len(val_sw), "test", len(test_sw))

@torch.no_grad()
def city_states(tok, model):
    out = {}
    for it in cap_items:
        e = encode(tok, "capital", it["city"], it["capital"])
        ids = torch.tensor([e["ids"][: e["ans_start"]]], device=DEV)
        hs = model.model(input_ids=ids, output_hidden_states=True).hidden_states
        out[it["city"]] = torch.stack([h[0, e["city_last"]] for h in hs]).float()   # [L+1, d]
    return out
SA, SB = city_states(tokA, mA), city_states(tokB, mB)

# ---- rotations (Plato's Key, fit on one-hop CounterFact keys) ----
facts = {f["id"]: f for f in json.load(open(ROOT + "data/facts.json"))}
KA = np.load(ROOT + f"data/keys_{donor}.npz"); KB = np.load(ROOT + f"data/keys_{recip}.npz")
rowA = {int(i): r for r, i in enumerate(KA["fact_ids"])}; rowB = {int(i): r for r, i in enumerate(KB["fact_ids"])}
joint = [i for i in sorted(set(rowA) & set(rowB))
         if len(tokA(facts[i]["prefix"])["input_ids"]) > 1 and len(tokB(facts[i]["prefix"])["input_ids"]) > 1
         and facts[i]["answer"].lower() not in facts[i]["subject"].lower()]
KAk = KA["keys"][[rowA[i] for i in joint]]; KBk = KB["keys"][[rowB[i] for i in joint]]

@functools.lru_cache(maxsize=None)
def rotation(lA, lB, kind="fact"):
    if kind == "random":
        dA, dB = mA.config.hidden_size, mB.config.hidden_size
        if dB >= dA:
            Q, _ = np.linalg.qr(nprng.standard_normal((dB, dA)))
        else:
            Q, _ = np.linalg.qr(nprng.standard_normal((dA, dB))); Q = Q.T
        return Q
    A = KAk[:, lA - 1].astype(np.float64); B = KBk[:, lB - 1].astype(np.float64)
    A = A - A.mean(0); B = B - B.mean(0)
    U, _, Vt = np.linalg.svd(B.T @ A, full_matrices=False)
    return U @ Vt

@functools.lru_cache(maxsize=None)
def center_scale(lA, lB):
    XA = torch.stack([SA[c][lA] for c in sorted(val_c)]).cpu().numpy().astype(np.float64)
    XB = torch.stack([SB[c][lB] for c in sorted(val_c)]).cpu().numpy().astype(np.float64)
    muA, muB = XA.mean(0), XB.mean(0)
    return muA, muB, np.linalg.norm(XB - muB) / np.linalg.norm(XA - muA)

@functools.lru_cache(maxsize=None)
def rotated(f_city, lA, lB, kind="fact"):
    muA, muB, s = center_scale(lA, lB)
    z = SA[f_city][lA].cpu().numpy().astype(np.float64)
    return torch.tensor(muB + s * (z - muA) @ rotation(lA, lB, kind).T, dtype=torch.float32, device=DEV)

def donor_layer(lB_, lA0, lB0):
    """donor layer matched to recipient layer lB_ for a band starting at (lA0, lB0)."""
    return int(min(LA - 1, max(1, round(lA0 + (lB_ - lB0) * LA / LB))))

@functools.lru_cache(maxsize=None)
def lens_pair(l, own_word, donor_word):
    tw = [first_token(tokB, own_word)[0], first_token(tokB, donor_word)[0]]
    V = (WUB[torch.tensor(tw, device=DEV)] @ JB[l - 1]).T.contiguous()   # [d, 2]
    return V, torch.linalg.pinv(V)                                       # [2, d]

from mh_common import COUNTRIES
ALL_BRIDGES = [v[0] for v in COUNTRIES.values()]

@functools.lru_cache(maxsize=None)
def country_space(l):
    """recipient J-lens vectors of all 18 bridge countries at layer l. Label-free: the
    edit copies the donor's coordinates on all of them, so the donor alone decides
    which country ends up active."""
    tw = [first_token(tokB, w)[0] for w in ALL_BRIDGES]
    V = (WUB[torch.tensor(tw, device=DEV)] @ JB[l - 1]).T.contiguous()   # [d, 18]
    return V, torch.linalg.pinv(V)

class LensEdit:
    """At each layer in `layers`, at example i's city position, set the two lens
    coordinates to targets (computed live for self_lens)."""
    def __init__(self, layers, spec):
        self.spec, self.batch, self.hs = spec, (0, 0), []
        for l in layers:
            self.hs.append(mB.model.layers[l - 1].register_forward_hook(functools.partial(self.hook, l=l)))
    def hook(self, mod, inp, out, l):
        hs = out[0] if isinstance(out, tuple) else out
        if hs.shape[1] == 1: return out
        b0, b1 = self.batch
        for j, i in enumerate(range(b0, b1)):
            pos, fn = self.spec[i]
            h = hs[j, pos].float()
            new = fn(l, h)
            if new is not None:
                hs[j, pos] = new.to(hs.dtype)
        return out
    def remove(self):
        for h in self.hs: h.remove()

def run(swaps, method, lB0, nb, alpha, lA0=None):
    layers = list(range(lB0, min(LB - 1, lB0 + nb)))
    encs, spec = [], []
    for f, g in swaps:
        e = encode(tokB, "capital", g["city"], f["capital"]); encs.append(e)
        pos = e["city_last"]
        def fn(l, h, f=f, g=g):
            V, Vp = lens_pair(l, g["bridge"], f["bridge"])
            c = Vp @ h
            if method == "self_lens":
                c_new = alpha * c.flip(0)
            elif method in ("cross_lens", "cross_lens_random"):
                kind = "random" if method == "cross_lens_random" else "fact"
                z = rotated(f["city"], donor_layer(l, lA0, lB0), l, kind)
                c_new = alpha * (Vp @ z)
            elif method in ("cross_space", "cross_space_random", "self_space"):
                V, Vp = country_space(l)
                c = Vp @ h
                if method == "self_space":
                    z = SB[f["city"]][l]
                else:
                    kind = "random" if method == "cross_space_random" else "fact"
                    z = rotated(f["city"], donor_layer(l, lA0, lB0), l, kind)
                c_new = alpha * (Vp @ z)
            elif method == "rest_space":
                V, Vp = country_space(l)
                z = rotated(f["city"], lA0, l)
                return z + V @ (Vp @ h - Vp @ z)
            elif method == "full":
                return rotated(f["city"], lA0, l)
            elif method == "rest_only":
                z = rotated(f["city"], lA0, l)
                return z + V @ (c - Vp @ z)
            return h + V @ (c_new - c)
        spec.append((pos, fn))
    p = LensEdit(layers if method not in ("full", "rest_only", "rest_space") else [lB0], spec)
    try:
        hits = []
        for b in range(0, len(encs), 32):
            p.batch = (b, min(b + 32, len(encs)))
            hits += greedy_hits(mB, encs[b: b + 32], padB)
    finally:
        p.remove()
    return hits

acc = lambda h: float(np.mean(h)) if len(h) else 0.0
def wilson(h, z=1.96):
    n = len(h); p = acc(h)
    d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - w), 1), round(100 * (c + w), 1)]

def grid(L, fr): return sorted({min(max(1, round(x * L)), L - 1) for x in fr})
STARTS = grid(LB, [0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
BANDS = [1, 4, LB]          # one layer, four layers, every layer to the end
ALPHAS = [1, 2, 4]
fact_lA, fact_lB = prev["roles"]["city"]["fact"]["layers"]
results = {"donor": donor, "recipient": recip, "n_test": len(test_sw), "methods": {}}

for method in ("self_lens", "cross_lens", "cross_lens_random", "self_space", "cross_space", "cross_space_random"):
    best, bv, table = None, -1, {}
    for lB0 in STARTS:
        lA0 = donor_layer(lB0, fact_lA, fact_lB)     # same depth relation as the full swap
        for nb in BANDS:
            for a in ALPHAS:
                v = acc(run(val_sw, method, lB0, nb, a, lA0)); table[f"{lB0},{nb},{a}"] = v
                if v > bv: best, bv = (lB0, nb, a, lA0), v
    lB0, nb, a, lA0 = best
    h = run(test_sw, method, lB0, nb, a, lA0)
    results["methods"][method] = {"start_layer": lB0, "band": nb, "alpha": a, "donor_start_layer": lA0,
                                  "val": bv, "test": acc(h), "test_ci": wilson(h), "hits": int(sum(h)), "val_grid": table}
    log(f"{method:18s} start {lB0}/{LB} band {nb} alpha {a}: val {bv:.1%}  TEST {acc(h):.1%} {wilson(h)}")

for method in ("full", "rest_only", "rest_space"):
    h = run(test_sw, method, fact_lB, 1, 1, fact_lA)
    results["methods"][method] = {"layers": [fact_lA, fact_lB], "test": acc(h), "test_ci": wilson(h), "hits": int(sum(h))}
    log(f"{method:18s} layers {fact_lA}->{fact_lB}: TEST {acc(h):.1%} {wilson(h)}")

json.dump(results, open(out_path, "w"), indent=1)
log("saved", out_path)
