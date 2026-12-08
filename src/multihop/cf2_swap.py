"""Multi-hop and universal-space tests on the CounterFact two-hop questions.

Items: questions BOTH models answer correctly on their own (results/multihop/cf2_probe.json).
Subjects are split 50/50 into val / test (seed 0); every setting is chosen on val only.

A pair (donor item d, recipient item r): r's prompt is run in the RECIPIENT model while d's
hidden thought (from the DONOR model, at d's subject) is planted at r's subject token.
Success = the recipient now answers d's two-hop answer (gold aliases, greedy 8 tokens).
Pairs have different bridges, and r's own answer never already counts as d's answer.

MULTI-HOP
  full/fact     Plato's Key fact rotation of the donor state, one layer pair
  self          recipient's own state for d (same model: ceiling)
  full/random   random rotation control;  mean: recipient mean state control
  space/fact    label-free bridge-space edit: only the coordinates on the J-lens vectors of
                ALL bridge words of that type (34 countries / 32 companies / 12 cities /
                20 languages) are moved, over a band of layers
  space/random  same with a random rotation
  rest_space    full rotated state but the bridge coordinates kept as the recipient's own
  jlens         after the swap, does the donor's bridge beat the recipient's own bridge in the
                recipient's J-lens readout at later layers?
  cross         donor and recipient from DIFFERENT questions of the same bridge type
                (e.g. donor 'citizenship -> capital', recipient 'located in -> language');
                success = recipient's question answered for the donor's bridge
UNIVERSAL SPACE
  full/word     rotation fitted only on J-lens vectors of shared words (no facts)
  wordmed       NO rotation at all: donor's coordinates on its own bridge-word lens vectors,
                distribution-matched, written onto the recipient's bridge-word lens vectors
  pca_k         fact-rotated state, but only its top-k recipient-PCA part is planted
  nn            nearest-neighbour matching of the bridge words' lens vectors across models

usage: python cf2_swap.py <donor> <recipient> <out.json>
"""
import sys, json, time, random, collections, functools
import numpy as np
import torch
from adv_lib import Pair, acc, wilson
from mh_common import DEV, first_token, readout
from cf2_lib import encode, generate, hit, subject_states
from cf2_data import gold as gold_of, bridge_vocab

donor, recip, out_path = sys.argv[1:4]
ROOT = "../../"
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

P = Pair(donor, recip)
tokA, tokB, mA, mB, LA, LB = P.tokA, P.tokB, P.mA, P.mB, P.LA, P.LB
probe = json.load(open(ROOT + "results/multihop/cf2_probe.json"))
its = [it for it in json.load(open(ROOT + "data/multihop/cf2_items.json"))
       if probe["qwen05"].get(str(it["id"]), {}).get("hit") and probe["smol360"].get(str(it["id"]), {}).get("hit")]
genB = {it["id"]: probe[recip][str(it["id"])]["gen"] for it in its}
encB = {it["id"]: encode(tokB, it) for it in its}
log(len(its), "items known by both models")

# ---------- splits and pairs ----------
rng = random.Random(0)
subs = sorted({it["subject"] for it in its}); rng.shuffle(subs)
val_s = set(subs[: len(subs) // 2])
split = {"val": [it for it in its if it["subject"] in val_s], "test": [it for it in its if it["subject"] not in val_s]}

def make_pairs(pool, cross=False, seed=1):
    r_ = random.Random(seed); out = []
    for r in pool:
        cands = []
        for d in pool:
            if d["subject"] == r["subject"] or d["bridge"] == r["bridge"] or d["btype"] != r["btype"]:
                continue
            if (d["comp"] != r["comp"]) != cross:
                continue
            exp = d["gold"] if not cross else gold_of(r["rel"], r["kind"], d["bridge"])
            if exp and not hit(genB[r["id"]], exp):
                cands.append((d, r, exp))
        if cands:
            out.append(r_.choice(cands))
    return out

pairs = {k: make_pairs(v) for k, v in split.items()}
cross = make_pairs(split["test"], cross=True, seed=2)
log("pairs val", len(pairs["val"]), "test", len(pairs["test"]), "cross-question test", len(cross))

# ---------- states, centering ----------
idx = {it["id"]: i for i, it in enumerate(its)}
SA = subject_states(tokA, mA, its); SB = subject_states(tokB, mB, its)
XA = torch.stack([SA[it["id"]] for it in its]); XB = torch.stack([SB[it["id"]] for it in its])   # [N, L+1, d]
muA, muB = XA.mean(0), XB.mean(0)
nA = (XA - muA).norm(dim=-1).pow(2).sum(0).sqrt(); nB = (XB - muB).norm(dim=-1).pow(2).sum(0).sqrt()

@functools.lru_cache(maxsize=None)
def R(lA, lB, kind):
    return torch.tensor(P.rotation(lA, lB, kind), dtype=torch.float32, device=DEV)

def mapz(hA, lA, lB, kind):
    return muB[lB] + (nB[lB] / nA[lA]) * (hA - muA[lA]) @ R(lA, lB, kind).T

@functools.lru_cache(maxsize=None)
def lens(side, l, btype):
    return P.lens_vectors(side, l, tuple(bridge_vocab(btype)))

@functools.lru_cache(maxsize=None)
def coord_stats(side, l, btype):
    X = (XA if side == "A" else XB)[:, l]
    C = X @ lens(side, l, btype)[1].T
    return C.mean(0), C.std(0) + 1e-6

@functools.lru_cache(maxsize=None)
def pca(l, k):
    _, _, Vh = torch.linalg.svd(XB[:, l] - muB[l], full_matrices=False)
    return Vh[:k].T.contiguous()

# ---------- methods: fn(pair, l, h) -> new vector ----------
def m_full(kind, lA, lB):
    return (lambda p, l, h: mapz(SA[p[0]["id"]][lA], lA, lB, kind)), [lB]

def m_self(lB):
    return (lambda p, l, h: SB[p[0]["id"]][lB]), [lB]

def m_mean(lB):
    return (lambda p, l, h: muB[lB]), [lB]

def m_rest(lA, lB):
    def fn(p, l, h):
        z = mapz(SA[p[0]["id"]][lA], lA, lB, "fact"); V, Vp = lens("B", l, p[1]["btype"])
        return z + V @ (Vp @ h - Vp @ z)
    return fn, [lB]

def m_pca(lA, lB, k):
    def fn(p, l, h):
        z = mapz(SA[p[0]["id"]][lA], lA, lB, "fact"); Pk = pca(lB, k)
        return h + Pk @ (Pk.T @ (z - h))
    return fn, [lB]

def band(start, width):
    return list(range(start, min(LB, start + width)))

def m_space(kind, start, width, alpha, anchor):
    def fn(p, l, h):
        m = P.donor_layer(l, *anchor)
        z = mapz(SA[p[0]["id"]][m], m, l, kind); V, Vp = lens("B", l, p[1]["btype"])
        return h + V @ (alpha * (Vp @ z) - Vp @ h)
    return fn, band(start, width)

def m_wordmed(start, width, alpha, anchor):
    def fn(p, l, h):
        m = P.donor_layer(l, *anchor); bt = p[1]["btype"]
        _, VpA = lens("A", m, bt); V, Vp = lens("B", l, bt)
        mA_, sA_ = coord_stats("A", m, bt); mB_, sB_ = coord_stats("B", l, bt)
        c = mB_ + alpha * sB_ * ((VpA @ SA[p[0]["id"]][m]) - mA_) / sA_
        return h + V @ (c - Vp @ h)
    return fn, band(start, width)

def run(prs, method):
    fn, layers = method
    gens = generate(tokB, mB, [encB[r["id"]] for d, r, e in prs], edit=lambda i, l, h: fn(prs[i], l, h), layers=layers)
    return [hit(g, e) for g, (d, r, e) in zip(gens, prs)], [hit(g, r["gold"]) for g, (d, r, e) in zip(gens, prs)], gens

def summary(h, own=None):
    s = {"acc": acc(h), "ci": wilson(h), "n": len(h), "hits": int(sum(h))}
    if own is not None:
        s["keeps_own_answer"] = acc(own)
    return s

def frac(f, L):
    return int(min(L - 1, max(1, round(f * L))))

res = {"donor": donor, "recipient": recip, "n_items": len(its), "n_pairs": {k: len(v) for k, v in pairs.items()},
       "n_cross": len(cross), "val": {}, "test": {}}

# ---------- 1. choose layers on val (fact and word rotation separately) ----------
RF = [0.15, 0.25, 0.35, 0.5, 0.65]; DF = [0.15, 0.25, 0.35, 0.5, 0.65, 0.8]
best = {}
for kind in ("fact", "word"):
    grid = {}
    for fb in RF:
        for fa in DF:
            lA, lB = frac(fa, LA), frac(fb, LB)
            grid[f"{lA},{lB}"] = acc(run(pairs["val"], m_full(kind, lA, lB))[0])
    k = max(grid, key=grid.get); best[kind] = tuple(map(int, k.split(",")))
    res["val"][f"full/{kind}"] = grid
    log(f"val full/{kind}: best donor,recip layers {k} -> {grid[k]:.1%}")
lA, lB = best["fact"]
anchor = (lA, lB)

# space edits: choose start / width / alpha on val
SG = [(frac(fs, LB), w, a) for fs in (0.2, 0.35, 0.5) for w in (4, LB) for a in (1, 2, 4)]
for name, mk in (("space/fact", lambda s, w, a: m_space("fact", s, w, a, anchor)),
                 ("wordmed", lambda s, w, a: m_wordmed(s, w, a, anchor))):
    grid = {f"{s},{w},{a}": acc(run(pairs["val"], mk(s, w, a))[0]) for s, w, a in SG}
    k = max(grid, key=grid.get); best[name] = tuple(map(int, k.split(",")))
    res["val"][name] = grid
    log(f"val {name}: best start,width,alpha {k} -> {grid[k]:.1%}")

# ---------- 2. test ----------
prev = {"qwen05": (7, 12), "smol360": (22, 7)}[donor]      # layers chosen earlier on the city task
methods = {
    "full/fact": m_full("fact", lA, lB),
    "full/fact@city_layers": m_full("fact", *prev),
    "full/word": m_full("word", *best["word"]),
    "full/random": m_full("random", lA, lB),
    "self": m_self(lB),
    "mean": m_mean(lB),
    "space/fact": m_space("fact", *best["space/fact"], anchor),
    "space/random": m_space("random", *best["space/fact"], anchor),
    "rest_space": m_rest(lA, lB),
    "wordmed": m_wordmed(*best["wordmed"], anchor),
    "wordmed/shuffled": None,
}
for k in (8, 32, 128, 512):
    methods[f"pca_{k}"] = m_pca(lA, lB, k)
per_comp = {}
for name, meth in methods.items():
    if name == "wordmed/shuffled":   # control: donor's coordinates permuted across bridge words
        perm_rng = np.random.default_rng(0)
        fn0, layers = m_wordmed(*best["wordmed"], anchor)
        perms = {}
        def fn(p, l, h, fn0=fn0):
            bt = p[1]["btype"]; V, Vp = lens("B", l, bt)
            if bt not in perms:
                perms[bt] = torch.tensor(perm_rng.permutation(V.shape[1]), device=DEV)
            new = fn0(p, l, h); c = Vp @ new
            return h + V @ (c[perms[bt]] - Vp @ h)
        meth = (fn, layers)
    h, own, gens = run(pairs["test"], meth)
    res["test"][name] = summary(h, own)
    if name in ("full/fact", "self", "space/fact", "wordmed", "full/word"):
        bc = collections.defaultdict(list)
        for x, (d, r, e) in zip(h, pairs["test"]):
            bc[r["comp"]].append(x)
        per_comp[name] = {c: {"acc": acc(v), "n": len(v)} for c, v in sorted(bc.items())}
    if name == "full/fact":
        res["examples"] = [{"donor": d["subject"], "donor_bridge": d["bridge"], "recipient": r["subject"],
                            "recipient_bridge": r["bridge"], "expected": e[0], "said": g.strip(), "hit": x}
                           for x, g, (d, r, e) in list(zip(h, gens, pairs["test"]))[:25]]
    log(f"test {name:24s} {acc(h):6.1%} {wilson(h)}  keeps own {acc(own):.1%}")
res["per_comp"] = per_comp

# ---------- 3. cross-question transfer ----------
res["cross"] = {}
bc = collections.defaultdict(list)
for name, meth in (("full/fact", m_full("fact", lA, lB)), ("self", m_self(lB)), ("full/random", m_full("random", lA, lB)),
                   ("space/fact", m_space("fact", *best["space/fact"], anchor))):
    h, own, _ = run(cross, meth)
    res["cross"][name] = summary(h, own)
    if name == "full/fact":
        for x, (d, r, e) in zip(h, cross):
            bc[f"{d['comp']} -> {r['comp']}"].append(x)
    log(f"cross {name:12s} {acc(h):6.1%} {wilson(h)}")
res["cross_by_route"] = {k: {"acc": acc(v), "n": len(v)} for k, v in sorted(bc.items()) if len(v) >= 5}

# ---------- 4. J-lens check after the swap ----------
@torch.no_grad()
def jcheck(prs, fn, lpatch, check):
    out = {l: {"donor_beats_own": [], "donor_top10": [], "base_donor_beats_own": []} for l in check}
    for p in prs:
        d, r, e = p; en = encB[r["id"]]; ids = torch.tensor([en["ids"]], device=DEV)
        td = first_token(tokB, d["bridge"])[0]; tr = first_token(tokB, r["bridge"])[0]
        for patched in (False, True):
            hk = None
            if patched:
                def hook(mod, inp, o):
                    hs = o[0] if isinstance(o, tuple) else o
                    hs[0, en["pos"]] = fn(p, lpatch, hs[0, en["pos"]].float()).to(hs.dtype)
                    return o
                hk = mB.model.layers[lpatch - 1].register_forward_hook(hook)
            hs = mB.model(input_ids=ids, output_hidden_states=True).hidden_states
            if hk:
                hk.remove()
            for l in check:
                lg = readout(mB, (hs[l][0, en["pos"]].float() @ P.JB[l - 1].T)[None])[0]
                if patched:
                    out[l]["donor_beats_own"].append(int(lg[td] > lg[tr]))
                    out[l]["donor_top10"].append(int((lg > lg[td]).sum() < 10))
                else:
                    out[l]["base_donor_beats_own"].append(int(lg[td] > lg[tr]))
    return {l: {k: acc(v) for k, v in o.items()} for l, o in out.items()}

check = sorted({min(LB - 1, lB + 1), min(LB - 1, lB + 3), frac(0.75, LB)})
res["jlens_after_swap"] = {"fact": jcheck(pairs["test"], m_full("fact", lA, lB)[0], lB, check),
                           "random": jcheck(pairs["test"], m_full("random", lA, lB)[0], lB, check)}
for l in check:
    f, r_ = res["jlens_after_swap"]["fact"][l], res["jlens_after_swap"]["random"][l]
    log(f"J-lens layer {l}: donor bridge beats own  fact {f['donor_beats_own']:.1%} | random {r_['donor_beats_own']:.1%} | no swap {f['base_donor_beats_own']:.1%}; donor bridge top-10 fact {f['donor_top10']:.1%}")

# ---------- 5. universal: nearest-neighbour matching of bridge-word lens vectors ----------
nn = {}
words = sorted(set(sum((bridge_vocab(b) for b in ("country", "company", "city", "language")), [])))
for kind in ("fact", "word", "random"):
    la, lb = best["word"] if kind == "word" else (lA, lB)
    VA, _ = P.lens_vectors("A", la, tuple(words)); VB, _ = P.lens_vectors("B", lb, tuple(words))
    M = torch.nn.functional.normalize(VA.T @ R(la, lb, kind).T, dim=1) @ torch.nn.functional.normalize(VB.T, dim=1).T
    nn[kind] = {"top1": acc((M.argmax(1) == torch.arange(len(words), device=DEV)).int().tolist()), "n_words": len(words),
                "layers": [la, lb]}
    log(f"bridge-word nearest neighbour ({kind} rotation): top-1 {nn[kind]['top1']:.1%} of {len(words)}")
res["bridge_word_nn"] = nn
res["chosen"] = {k: list(v) for k, v in best.items()}
json.dump(res, open(out_path, "w"), indent=1)
log("saved", out_path)
