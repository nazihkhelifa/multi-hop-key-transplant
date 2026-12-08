"""Print one swap in full, with J-lens readouts at each stage, so the experiment can be read
by eye: donor's thoughts, recipient's thoughts, the rotated vector, and the recipient after
the swap.  Uses the same maps, layers and centering as mh_swap.py (role = city word).

usage: python show_example.py <donor> <recipient> <donor_city> <recipient_city> [method]
       method: fact (Plato's Key, default) or word
"""
import sys, json, random, re
import numpy as np
import torch
from mh_common import (DEV, items, encode, load, first_token, readout, answer_of)

donor, recip, cA, cB = sys.argv[1:5]
method = sys.argv[5] if len(sys.argv) > 5 else "fact"
ROOT = "../../"
TOPK = 8
res = json.load(open(ROOT + f"results/multihop/{donor}_to_{recip}.json"))
lA, lB = res["roles"]["city"][method]["layers"]

tokA, mA = load(donor); tokB, mB = load(recip)
LA, LB = mA.config.num_hidden_layers, mB.config.num_hidden_layers
JA = torch.load(ROOT + f"data/multihop/jlens_{donor}.pt")["J"].to(DEV)
JB = torch.load(ROOT + f"data/multihop/jlens_{recip}.pt")["J"].to(DEV)
ITEMS = {it["city"]: it for it in items()}
fA, gB = ITEMS[cA], ITEMS[cB]

def clean(s):
    s = s.strip()
    return s if s else repr(s)

def top_words(model, tok, J, l, h, k=TOPK):
    lg = readout(model, (h.float() @ J[l - 1].T)[None])[0]
    # keep word-like tokens only (like the J++ lens filter), for readability
    order = torch.argsort(lg, descending=True)
    out = []
    for i in order[:400].tolist():
        s = tok.decode([i])
        if re.fullmatch(r"\s?[A-Za-z][A-Za-z'\-]+", s):
            out.append(clean(s))
        if len(out) == k:
            break
    return out

def rank(model, tok, J, l, h, word):
    lg = readout(model, (h.float() @ J[l - 1].T)[None])[0]
    t = first_token(tok, word)[0]
    return int((lg > lg[t]).sum())

@torch.no_grad()
def states(tok, model, city, item, hook=None):
    e = encode(tok, "capital", city, item["capital"])
    ids = torch.tensor([e["ids"][: e["ans_start"]]], device=DEV)
    out = model(input_ids=ids, output_hidden_states=True)
    return e, out.hidden_states, out.logits[0, -1]

def next_words(tok, logits, k=5):
    p = torch.softmax(logits.float(), -1)
    v, i = p.topk(k)
    return ", ".join(f"{clean(tok.decode([t]))} {pp:.0%}" for t, pp in zip(i.tolist(), v.tolist()))

line = "=" * 92
print(line)
print(f"DONOR  {donor}: '... {cA} is a city in a country whose capital is'  (hidden step: {fA['bridge']}, answer {fA['capital']})")
print(f"RECIP  {recip}: '... {cB} is a city in a country whose capital is'  (hidden step: {gB['bridge']}, answer {gB['capital']})")
print(f"Swap at the city word: donor layer {lA}/{LA} -> recipient layer {lB}/{LB}, map = {method}-rotation")
print(line)

eA, hsA, lgA = states(tokA, mA, cA, fA)
eB, hsB, lgB = states(tokB, mB, cB, gB)

def lens_table(title, model, tok, J, hs, pos, L, words, mark=None):
    print(f"\n{title}")
    print(f"{'layer':>6} | " + " | ".join(f"rank {w:<9}" for w in words) + " | top J-lens words")
    for l in range(2, L, 2 if L <= 24 else 3):
        h = hs[l][0, pos]
        rk = " | ".join(f"{rank(model, tok, J, l, h, w):<14}" for w in words)
        star = " <== swap layer" if l == mark else ""
        print(f"{l:>6} | {rk} | {', '.join(top_words(model, tok, J, l, h, 6))}{star}")

lens_table(f"[1] DONOR {donor}, J-lens at the city word '{cA}' (rank 0 = top word)",
           mA, tokA, JA, hsA, eA["city_last"], LA, [fA["bridge"], fA["capital"]], mark=lA)
print(f"    donor's own answer: {next_words(tokA, lgA)}")
lens_table(f"[2] RECIPIENT {recip}, J-lens at the city word '{cB}', before any swap",
           mB, tokB, JB, hsB, eB["city_last"], LB, [gB["bridge"], fA["bridge"]], mark=lB)
print(f"    recipient's own answer: {next_words(tokB, lgB)}")

# ---- the rotation, rebuilt exactly as in mh_swap.py ----
probe = json.load(open(ROOT + "results/multihop/probe.json"))
ok = lambda m, c: probe[m]["capital"].get(c, 0) == 1
cap_items = [it for it in items() if ok(donor, it["city"]) and ok(recip, it["city"])]
rng = random.Random(0)
cities = sorted({it["city"] for it in cap_items}); rng.shuffle(cities)
val_c = set(cities[: len(cities) // 2])

@torch.no_grad()
def city_state(tok, model, city, item, l):
    e, hs, _ = states(tok, model, city, item)
    return hs[l][0, e["city_last"]].float().cpu().numpy().astype(np.float64)

XA = np.stack([city_state(tokA, mA, c, ITEMS[c], lA) for c in sorted(val_c)])
XB = np.stack([city_state(tokB, mB, c, ITEMS[c], lB) for c in sorted(val_c)])
muA, muB = XA.mean(0), XB.mean(0)
s = np.linalg.norm(XB - muB) / np.linalg.norm(XA - muA)

if method == "fact":
    facts = {f["id"]: f for f in json.load(open(ROOT + "data/facts.json"))}
    KA = np.load(ROOT + f"data/keys_{donor}.npz"); KB = np.load(ROOT + f"data/keys_{recip}.npz")
    rowA = {int(i): r for r, i in enumerate(KA["fact_ids"])}; rowB = {int(i): r for r, i in enumerate(KB["fact_ids"])}
    joint = [i for i in sorted(set(rowA) & set(rowB))
             if len(tokA(facts[i]["prefix"])["input_ids"]) > 1 and len(tokB(facts[i]["prefix"])["input_ids"]) > 1
             and facts[i]["answer"].lower() not in facts[i]["subject"].lower()]
    A = KA["keys"][[rowA[i] for i in joint], lA - 1].astype(np.float64)
    B = KB["keys"][[rowB[i] for i in joint], lB - 1].astype(np.float64)
    A -= A.mean(0); B -= B.mean(0)
    U, _, Vt = np.linalg.svd(B.T @ A, full_matrices=False); R = U @ Vt
    print(f"\nRotation: Plato's Key, fit on {len(joint)} one-hop facts both models know (no city questions).")
else:
    def table(tok):
        t = {}
        for i in range(len(tok)):
            w = tok.decode([i])
            if re.fullmatch(r" [A-Za-z]{3,}", w): t.setdefault(w, i)
        return t
    ta, tb = table(tokA), table(tokB); common = sorted(set(ta) & set(tb))
    with torch.no_grad():
        VA = (mA.lm_head.weight.float()[torch.tensor([ta[w] for w in common], device=DEV)] @ JA[lA - 1]).cpu().numpy().astype(np.float64)
        VB = (mB.lm_head.weight.float()[torch.tensor([tb[w] for w in common], device=DEV)] @ JB[lB - 1]).cpu().numpy().astype(np.float64)
    VA /= np.linalg.norm(VA, axis=1, keepdims=True); VB /= np.linalg.norm(VB, axis=1, keepdims=True)
    U, _, Vt = np.linalg.svd(VB.T @ VA, full_matrices=False); R = U @ Vt
    print(f"\nRotation: word-only, fit on J-lens vectors of {len(common)} words both models share (no facts).")
print(f"  shape {R.shape[0]} x {R.shape[1]}  (recipient width x donor width), global scale s = {s:.3f}")

zA = hsA[lA][0, eA["city_last"]].float().cpu().numpy().astype(np.float64)
z_rot = muB + s * (zA - muA) @ R.T
z_rot_t = torch.tensor(z_rot, dtype=torch.float32, device=DEV)
z_own = hsB[lB][0, eB["city_last"]]

print(f"\n[3] THE VECTOR WE MOVE (city word, before the recipient runs on it)")
print(f"  donor state, read by the DONOR's J-lens at layer {lA}:")
print(f"      rank {fA['bridge']}={rank(mA, tokA, JA, lA, hsA[lA][0, eA['city_last']], fA['bridge'])}  "
      f"top: {', '.join(top_words(mA, tokA, JA, lA, hsA[lA][0, eA['city_last']]))}")
print(f"  rotated + scaled vector, read by the RECIPIENT's J-lens at layer {lB}:")
print(f"      rank {fA['bridge']}={rank(mB, tokB, JB, lB, z_rot_t, fA['bridge'])}  rank {gB['bridge']}={rank(mB, tokB, JB, lB, z_rot_t, gB['bridge'])}  "
      f"top: {', '.join(top_words(mB, tokB, JB, lB, z_rot_t))}")
print(f"  recipient's own state it replaces, read by the RECIPIENT's J-lens at layer {lB}:")
print(f"      rank {fA['bridge']}={rank(mB, tokB, JB, lB, z_own, fA['bridge'])}  rank {gB['bridge']}={rank(mB, tokB, JB, lB, z_own, gB['bridge'])}  "
      f"top: {', '.join(top_words(mB, tokB, JB, lB, z_own))}")
cos = float(torch.nn.functional.cosine_similarity(z_rot_t - torch.tensor(muB, device=DEV, dtype=torch.float32),
                                                   z_own.float() - torch.tensor(muB, device=DEV, dtype=torch.float32), dim=0))
print(f"  cosine(rotated donor vector, recipient's own vector), both centered: {cos:.2f}")

# ---- the swap ----
pos = eB["city_last"]
def hk(mod, inp, o):
    hs = o[0] if isinstance(o, tuple) else o
    if hs.shape[1] > pos:
        hs[0, pos] = z_rot_t.to(hs.dtype)
    return o
h = mB.model.layers[lB - 1].register_forward_hook(hk)
try:
    _, hsS, lgS = states(tokB, mB, cB, gB)
finally:
    h.remove()

print(f"\n[4] RECIPIENT {recip} AFTER THE SWAP")
print(f"  answer before: {next_words(tokB, lgB)}")
print(f"  answer after : {next_words(tokB, lgS)}")
lens_table(f"  J-lens at the city word '{cB}' after the swap (layers before {lB} are unchanged)",
           mB, tokB, JB, hsS, eB["city_last"], LB, [gB["bridge"], fA["bridge"]], mark=lB)
lens_table(f"  J-lens at the last word 'is' (where the answer is produced) after the swap",
           mB, tokB, JB, hsS, eB["ans_start"] - 1, LB, [gB["bridge"], fA["bridge"], fA["capital"]], mark=lB)
print(line)
