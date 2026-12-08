"""Main experiment: move a hidden reasoning step (the "bridge" country) from a donor
model into a recipient model, using a Plato's Key rotation, and check it with the J-lens.

  Recipient prompt:  "... Milan is a city in a country whose capital is"  -> Rome
  Donor prompt:      "... Kyoto is a city in a country whose capital is"  -> Tokyo
  Hidden step:       Milan -> Italy (recipient), Kyoto -> Japan (donor)
  Swap:              take the donor's hidden states at the city / shared-text positions,
                     rotate + scale them into the recipient, write them over the recipient's.
  Hit:               the recipient now answers "Tokyo".

Steps (as explained to the user):
  1. find the hidden thought: J-lens rank of the bridge country at every layer and position
  2. translate: rotation + scale from donor to recipient
       fact-rotation : Plato's Key map, fit on one-hop CounterFact keys (data/keys_*.npz)
       word-rotation : fit only on J-lens vectors of words both models share (no facts at all)
  3. plant it at one recipient layer, at the city token and/or the shared-text tokens
  4. check the answer (greedy, teacher-forced), with controls
  5. confirm with the J-lens: after the swap, does the recipient "think" the donor's country?
  extra: cross-task — donor states come from capital prompts, recipient is asked the
         official language. A hit there means the country moved, not the capital.

usage: python mh_swap.py <donor> <recipient> <out.json>
"""
import sys, json, time, random, math, re
import numpy as np
import torch
from mh_common import (MODELS, DEV, items, encode, load, greedy_hits, answer_of, first_token,
                       MultiPatch, pad_batch, readout, final_norm)

donor, recip, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
ROOT = "../../"
rng = random.Random(0)
nprng = np.random.default_rng(0)
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

probe = json.load(open(ROOT + "results/multihop/probe.json"))
ITEMS = items()

# ---------------- models, lenses ----------------
tokA, mA = load(donor); tokB, mB = load(recip)
padA = tokA.pad_token_id if tokA.pad_token_id is not None else tokA.eos_token_id
padB = tokB.pad_token_id if tokB.pad_token_id is not None else tokB.eos_token_id
LA, LB = mA.config.num_hidden_layers, mB.config.num_hidden_layers
JA = torch.load(ROOT + f"data/multihop/jlens_{donor}.pt")["J"].to(DEV)
JB = torch.load(ROOT + f"data/multihop/jlens_{recip}.pt")["J"].to(DEV)

# items both models answer correctly (capital); language task uses those also correct on language
def ok(m, rel, c): return probe[m][rel].get(c, 0) == 1
cap_items = [it for it in ITEMS if ok(donor, "capital", it["city"]) and ok(recip, "capital", it["city"])]
log("items both models answer (capital):", len(cap_items))

cities = sorted({it["city"] for it in cap_items}); rng.shuffle(cities)
val_c = set(cities[: len(cities) // 2])
split = {it["city"]: ("val" if it["city"] in val_c else "test") for it in cap_items}

def make_swaps(pool, rel, max_n):
    sw = []
    for f in pool:          # donor item (its answer is the target)
        for g in pool:      # recipient item
            if f["country"] != g["country"] and answer_of(f, rel) != answer_of(g, rel):
                sw.append((f, g))
    rng.shuffle(sw)
    return sw[:max_n]

# ---------------- states ----------------
def role_positions(e):
    return {"city": [e["city_last"]], "shared": e["shared"], "both": [e["city_last"]] + e["shared"],
            "final": [e["ans_start"] - 1]}

@torch.no_grad()
def all_states(tok, model, rel, its):
    """hidden_states[l] at city_last + shared + final positions, for every l."""
    out = {}
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for it in its:
        e = encode(tok, rel, it["city"], answer_of(it, rel))
        ids = torch.tensor([e["ids"][: e["ans_start"]]], device=DEV)
        hs = model.model(input_ids=ids, output_hidden_states=True).hidden_states
        pos = [e["city_last"]] + e["shared"] + [e["ans_start"] - 1]
        out[it["city"]] = {"enc": e, "pos": pos, "H": torch.stack([h[0, pos] for h in hs]).float()}  # [L+1, P, d]
    return out

SA = all_states(tokA, mA, "capital", cap_items)
SB = all_states(tokB, mB, "capital", cap_items)
n_shared_A = {len(v["enc"]["shared"]) for v in SA.values()}
n_shared_B = {len(v["enc"]["shared"]) for v in SB.values()}
log("shared-span token counts donor", n_shared_A, "recipient", n_shared_B)
assert len(n_shared_A) == 1 and n_shared_A == n_shared_B, "shared span must tokenize to the same length"
NS = n_shared_A.pop()
ROLE_IDX = {"city": [0], "shared": list(range(1, 1 + NS)), "both": list(range(0, 1 + NS)), "final": [1 + NS]}

# ---------------- step 1: where is the hidden thought? ----------------
def lens_rank(model, J, l, H, tok_id, lens="J"):
    """rank of tok_id in the readout of H [P, d] at layer l (0 = top)."""
    with torch.no_grad():
        if lens == "J":
            lg = readout(model, H @ J[l - 1].T)
        else:
            lg = readout(model, final_norm(model, H))
        return (lg > lg[:, tok_id: tok_id + 1]).sum(-1).cpu().numpy()

def bridge_map(tok, model, J, S, L):
    res = {}
    for lens in ("J", "logit"):
        R = np.zeros((len(S), L - 1, 2 + NS))
        for k, (c, s) in enumerate(S.items()):
            it = next(i for i in cap_items if i["city"] == c)
            tid = first_token(tok, it["bridge"])[0]
            for l in range(1, L):
                R[k, l - 1] = lens_rank(model, J, l, s["H"][l], tid, lens)
        res[lens] = {"median_rank": np.median(R, 0).tolist(), "top10": (R < 10).mean(0).tolist(),
                     "best_any_pos_top10_by_layer": (R.min(2) < 10).mean(0).tolist()}
    return res

pos_names = ["city"] + [f"shared{i}" for i in range(NS)] + ["final"]
step1 = {donor: bridge_map(tokA, mA, JA, SA, LA), recip: bridge_map(tokB, mB, JB, SB, LB), "positions": pos_names}
for m, L in ((donor, LA), (recip, LB)):
    top = np.array(step1[m]["J"]["best_any_pos_top10_by_layer"])
    lg = np.array(step1[m]["logit"]["best_any_pos_top10_by_layer"])
    log(f"step1 {m}: bridge country in J-lens top-10 (any position) by layer:",
        " ".join(f"{l}:{v:.0%}" for l, v in zip(range(1, L), top)))
    log(f"step1 {m}: same with the logit lens:", " ".join(f"{l}:{v:.0%}" for l, v in zip(range(1, L), lg)))

# ---------------- step 2: maps ----------------
facts = {f["id"]: f for f in json.load(open(ROOT + "data/facts.json"))}
KA = np.load(ROOT + f"data/keys_{donor}.npz"); KB = np.load(ROOT + f"data/keys_{recip}.npz")
rowA = {int(i): r for r, i in enumerate(KA["fact_ids"])}; rowB = {int(i): r for r, i in enumerate(KB["fact_ids"])}
joint = sorted(set(rowA) & set(rowB))
joint = [i for i in joint
         if len(tokA(facts[i]["prefix"])["input_ids"]) > 1 and len(tokB(facts[i]["prefix"])["input_ids"]) > 1
         and facts[i]["answer"].lower() not in facts[i]["subject"].lower()]
KAk = KA["keys"][[rowA[i] for i in joint]]; KBk = KB["keys"][[rowB[i] for i in joint]]
log("one-hop facts for the fact-rotation:", len(joint))

def procrustes(XA, XB):
    A = XA - XA.mean(0); Bm = XB - XB.mean(0)
    U, _, Vt = np.linalg.svd(Bm.T @ A, full_matrices=False)
    return U @ Vt   # dB x dA

def common_words():
    """token ids of words that decode to the same string in both tokenizers."""
    def table(tok):
        t = {}
        for i in range(len(tok)):
            s = tok.decode([i])
            if re.fullmatch(r" [A-Za-z]{3,}", s):
                t.setdefault(s, i)
        return t
    ta, tb = table(tokA), table(tokB)
    common = sorted(set(ta) & set(tb))
    return np.array([ta[w] for w in common]), np.array([tb[w] for w in common]), common

wa, wb, words = common_words()
log("shared words for the word-rotation:", len(words))
WUA = mA.lm_head.weight.detach().float(); WUB = mB.lm_head.weight.detach().float()

def word_rotation(lA, lB):
    with torch.no_grad():
        VA = (WUA[torch.tensor(wa, device=DEV)] @ JA[lA - 1]).cpu().numpy().astype(np.float64)   # [n, dA]
        VB = (WUB[torch.tensor(wb, device=DEV)] @ JB[lB - 1]).cpu().numpy().astype(np.float64)
    VA /= np.linalg.norm(VA, axis=1, keepdims=True); VB /= np.linalg.norm(VB, axis=1, keepdims=True)
    U, _, Vt = np.linalg.svd(VB.T @ VA, full_matrices=False)
    return U @ Vt

def random_rot(dA, dB):
    if dB >= dA:
        Q, _ = np.linalg.qr(nprng.standard_normal((dB, dA)))
    else:
        Q, _ = np.linalg.qr(nprng.standard_normal((dA, dB))); Q = Q.T
    return Q

import functools
@functools.lru_cache(maxsize=None)
def center_scale(lA, lB, role):
    """per-role mean and one global scale, from validation items only."""
    vi = [c for c in SA if split[c] == "val"]
    XA = torch.cat([SA[c]["H"][lA][ROLE_IDX[role]] for c in vi]).cpu().numpy().astype(np.float64)
    XB = torch.cat([SB[c]["H"][lB][ROLE_IDX[role]] for c in vi]).cpu().numpy().astype(np.float64)
    muA, muB = XA.mean(0), XB.mean(0)
    s = np.linalg.norm(XB - muB) / np.linalg.norm(XA - muA)
    return muA, muB, s

ROT_CACHE = {}
def get_R(kind, lA, lB):
    k = (kind, lA, lB)
    if k not in ROT_CACHE:
        if kind == "fact":
            ROT_CACHE[k] = procrustes(KAk[:, lA - 1].astype(np.float64), KBk[:, lB - 1].astype(np.float64))
        elif kind == "fact_shuffled":
            XA = KAk[:, lA - 1].astype(np.float64); XB = KBk[nprng.permutation(len(KBk)), lB - 1].astype(np.float64)
            ROT_CACHE[k] = procrustes(XA, XB)
        elif kind == "word":
            ROT_CACHE[k] = word_rotation(lA, lB)
        elif kind == "random":
            ROT_CACHE[k] = random_rot(mA.config.hidden_size, mB.config.hidden_size)
    return ROT_CACHE[k]

# ---------------- steps 3-4: plant and check ----------------
def planted_vectors(method, f, g, lA, lB, role):
    idx = ROLE_IDX[role]
    if method == "self":                      # recipient's own states for the donor's city: ceiling
        return SB[f["city"]]["H"][lB][idx]
    muA, muB, s = center_scale(lA, lB, role)
    if method == "mean":
        return torch.tensor(np.repeat(muB[None], len(idx), 0), dtype=torch.float32)
    R = get_R(method, lA, lB)
    Z = SA[f["city"]]["H"][lA][idx].cpu().numpy().astype(np.float64)
    return torch.tensor(muB + s * (Z - muA) @ R.T, dtype=torch.float32)

def run(swaps, method, lA, lB, role, rel="capital", return_states=False):
    encs, plan = [], []
    for f, g in swaps:
        e = encode(tokB, rel, g["city"], answer_of(f, rel))
        rp = role_positions(e)[role]
        encs.append(e); plan.append((rp, planted_vectors(method, f, g, lA, lB, role).to(DEV)))
    p = MultiPatch(mB, lB, plan)
    try:
        hits = greedy_hits(mB, encs, padB, patch=p)
    finally:
        p.remove()
    return hits

def acc(h): return float(np.mean(h)) if len(h) else 0.0
def wilson(h, z=1.96):
    n = len(h); p = acc(h)
    if n == 0: return [0, 0]
    d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - w), 1), round(100 * (c + w), 1)]

val_items = [it for it in cap_items if split[it["city"]] == "val"]
test_items = [it for it in cap_items if split[it["city"]] == "test"]
val_sw = make_swaps(val_items, "capital", 160)
test_sw = make_swaps(test_items, "capital", 400)
log("swaps val", len(val_sw), "test", len(test_sw))

# no-patch baseline: does the recipient already say the donor's answer?
base = greedy_hits(mB, [encode(tokB, "capital", g["city"], answer_of(f, "capital")) for f, g in test_sw], padB)
log("no-patch baseline (recipient already gives donor's answer):", f"{acc(base):.1%}")

def grid(L, fr): return sorted({min(max(1, round(x * L)), L - 1) for x in fr})
FR = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

def select(method, role):
    best, bestv, table = None, -1, {}
    for lA in grid(LA, FR):
        for lB in grid(LB, FR):
            v = acc(run(val_sw, method, lA, lB, role)); table[f"{lA},{lB}"] = v
            if v > bestv: best, bestv = (lA, lB), v
    for lA in range(best[0] - 1, best[0] + 2):       # refine +-1
        for lB in range(best[1] - 1, best[1] + 2):
            if 1 <= lA < LA and 1 <= lB < LB and f"{lA},{lB}" not in table:
                v = acc(run(val_sw, method, lA, lB, role)); table[f"{lA},{lB}"] = v
                if v > bestv: best, bestv = (lA, lB), v
    return best, bestv, table

def select_self(role):
    best, bestv = None, -1
    for lB in range(1, LB):
        v = acc(run(val_sw, "self", 1, lB, role))
        if v > bestv: best, bestv = lB, v
    return best, bestv

results = {"donor": donor, "recipient": recip, "n_items": len(cap_items), "n_val_swaps": len(val_sw),
           "n_test_swaps": len(test_sw), "no_patch_baseline": acc(base), "step1": step1, "roles": {}}

for role in ("both", "city", "shared"):
    R = {}
    lBs, vs = select_self(role)
    R["self"] = {"layers": [None, lBs], "val": vs}
    for method in ("fact", "word"):
        (lA, lB), v, table = select(method, role)
        R[method] = {"layers": [lA, lB], "depth": [round(lA / LA, 2), round(lB / LB, 2)], "val": v, "val_grid": table}
        log(f"role={role} {method}: best layers donor {lA}/{LA} recipient {lB}/{LB}, val {v:.1%}")
    # test, each method at its own selected layers; controls at the fact-rotation layers
    lA, lB = R["fact"]["layers"]
    for method, (a, b) in (("fact", R["fact"]["layers"]), ("word", R["word"]["layers"]), ("self", (1, lBs)),
                           ("random", (lA, lB)), ("fact_shuffled", (lA, lB)), ("mean", (lA, lB))):
        h = run(test_sw, method, a, b, role)
        R.setdefault(method, {})
        R[method].update({"test": acc(h), "test_ci": wilson(h), "test_hits": int(sum(h)), "raw": h})
    R["best_control"] = max(R[m]["test"] for m in ("random", "fact_shuffled", "mean"))
    log(f"role={role} TEST  fact {R['fact']['test']:.1%}  word {R['word']['test']:.1%}  self {R['self']['test']:.1%}"
        f"  best control {R['best_control']:.1%}  (n={len(test_sw)})")
    results["roles"][role] = R

# ---------------- step 5: confirm with the J-lens ----------------
role = "both"
lA, lB = results["roles"][role]["fact"]["layers"]
@torch.no_grad()
def lens_after(swaps, method):
    """after planting, best (lowest) J-lens rank over layers lB..LB-2 and the shared+final
    positions, of the donor's country and of the recipient's own country."""
    out = []
    for k, (f, g) in enumerate(swaps):
        e = encode(tokB, "capital", g["city"], answer_of(f, "capital"))
        ids = torch.tensor([e["ids"][: e["ans_start"]]], device=DEV)
        pos = role_positions(e)[role]
        vec = planted_vectors(method, f, g, lA, lB, role).to(DEV) if method != "none" else None
        hook = None
        if vec is not None:
            def hk(mod, inp, o, pos=pos, vec=vec):
                hs = o[0] if isinstance(o, tuple) else o
                hs[0, pos] = vec.to(hs.dtype)
                return o
            hook = mB.model.layers[lB - 1].register_forward_hook(hk)
        try:
            hs = mB.model(input_ids=ids, output_hidden_states=True).hidden_states
        finally:
            if hook: hook.remove()
        read_pos = e["shared"] + [e["ans_start"] - 1]
        tf, tg = first_token(tokB, f["bridge"])[0], first_token(tokB, g["bridge"])[0]
        rf, rg = 10 ** 9, 10 ** 9
        for l in range(lB, LB - 1):
            lg = readout(mB, hs[l][0, read_pos].float() @ JB[l - 1].T)
            rf = min(rf, int((lg > lg[:, tf: tf + 1]).sum(-1).min()))
            rg = min(rg, int((lg > lg[:, tg: tg + 1]).sum(-1).min()))
        out.append((rf, rg))
    return out

step5 = {}
for method in ("none", "fact", "word", "self"):
    r = lens_after(test_sw, method)
    rf = np.array([a for a, b in r]); rg = np.array([b for a, b in r])
    step5[method] = {"donor_country_top10": float((rf < 10).mean()), "own_country_top10": float((rg < 10).mean()),
                     "donor_beats_own": float((rf < rg).mean()),
                     "median_rank_donor_country": float(np.median(rf)), "median_rank_own_country": float(np.median(rg))}
    log(f"step5 {method}: donor country in recipient's J-lens top-10 {step5[method]['donor_country_top10']:.0%}, "
        f"own country {step5[method]['own_country_top10']:.0%}, donor beats own {step5[method]['donor_beats_own']:.0%}")
hits_fact = results["roles"][role]["fact"]["raw"]
rf_fact = lens_after(test_sw, "fact")
flip = [int(a < b) for a, b in rf_fact]
step5["fact_hit_given_lens_flip"] = acc([h for h, fl in zip(hits_fact, flip) if fl])
step5["fact_hit_given_no_lens_flip"] = acc([h for h, fl in zip(hits_fact, flip) if not fl])
log(f"step5: answer flips in {step5['fact_hit_given_lens_flip']:.0%} of swaps where the lens shows the donor's country on top, "
    f"vs {step5['fact_hit_given_no_lens_flip']:.0%} where it does not")
results["step5"] = step5

# smuggling check: in the donor states we plant, is the bridge more present than the answer?
@torch.no_grad()
def bridge_vs_answer():
    rb, ra = [], []
    for it in test_items:
        H = SA[it["city"]]["H"][lA][ROLE_IDX[role]]
        lg = readout(mA, H @ JA[lA - 1].T)
        tb, ta = first_token(tokA, it["bridge"])[0], first_token(tokA, it["capital"])[0]
        rb.append(int((lg > lg[:, tb: tb + 1]).sum(-1).min())); ra.append(int((lg > lg[:, ta: ta + 1]).sum(-1).min()))
    return {"median_rank_bridge": float(np.median(rb)), "median_rank_capital": float(np.median(ra)),
            "bridge_top10": float(np.mean(np.array(rb) < 10)), "capital_top10": float(np.mean(np.array(ra) < 10))}
results["smuggling_check"] = bridge_vs_answer()
log("smuggling check (donor states at the planted layer):", results["smuggling_check"])

# ---------------- extra: cross-task (donor: capital context, recipient: asked the language) ----------------
lang_items = [it for it in test_items if ok(recip, "language", it["city"])]
lang_sw = make_swaps(lang_items, "language", 400)
def run_lang(method):
    encs, plan = [], []
    lA_, lB_ = results["roles"][role][method if method in ("fact", "word") else "fact"]["layers"]
    if method == "self":
        lB_ = results["roles"][role]["self"]["layers"][1]
    for f, g in lang_sw:
        e = encode(tokB, "language", g["city"], answer_of(f, "language"))
        encs.append(e); plan.append((role_positions(e)[role], planted_vectors(method, f, g, lA_, lB_, role).to(DEV)))
    p = MultiPatch(mB, lB_, plan)
    try:
        return greedy_hits(mB, encs, padB, patch=p)
    finally:
        p.remove()
cross = {}
for method in ("fact", "word", "self", "random"):
    h = run_lang(method); cross[method] = {"test": acc(h), "test_ci": wilson(h), "hits": int(sum(h))}
cross["n"] = len(lang_sw)
log("cross-task (asked the language, donor states from capital prompts):",
    {m: f"{v['test']:.1%}" for m, v in cross.items() if m != "n"}, "n =", len(lang_sw))
results["cross_task_language"] = cross
results["seconds"] = round(time.time() - t0)
json.dump(results, open(out_path, "w"), indent=1)
log("saved", out_path)
