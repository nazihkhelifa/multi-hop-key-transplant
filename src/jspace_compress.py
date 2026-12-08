"""Is the blog's 'shared lower-dimensional space' the J-space?

Same one-hop facts, splits, test swaps and swap layers as swap.py / results_published
(the test swaps are rebuilt with the same seed and checked against the published
full-rotation accuracy).

1. OVERLAP. At each model's swap layer, compare subspaces of the d-dim key space:
     pca_k     top-k principal components of the training keys (the blog's compression)
     jread_k   top-k directions the J-lens reads most strongly: top eigenvectors of
               J^T W_U^T W_U J (label-free, uses no facts)
     jactive_k the J-space as Anthropic describes it: the J-lens vectors J^T W_U[w] of the
               words that are ACTIVE (top-25 J-lens readout of the centered key) on the
               training facts, ordered by how often they are active, orthonormalized in order
               (label-free: only the model's own readouts)
     random_k  random subspace
   Reported: fraction of key variance each subspace holds, and how much of each J subspace
   lies inside the blog's PCA-256 subspace (random expectation 256/d).

2. COMPRESSION TRANSFER (the blog's Fig. 4b, with other bases). Project donor and recipient
   training keys onto k basis directions, fit the Procrustes rotation + scale there, map the
   donor's test key, and write it back:
     mode 'mean' (as in the blog): the recipient's other directions are set to the training mean
     mode 'edit': the recipient's other directions keep the recipient's own key
   Success = the recipient's greedy answer is the donor's answer (teacher-forced check).

usage: python jspace_compress.py <donor> <recipient> <out.json>
"""
import sys, json, time, random, re, math
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import MODELS, encode_fact, batch_pad

donor, recip, out_path = sys.argv[1:4]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED, N_VAL_SWAPS = 0, 200
rng = random.Random(SEED)
np_rng = np.random.default_rng(SEED)
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

pub = json.load(open(f"../results_published/{donor}_to_{recip}.json"))
lA, lB = pub["selected_layers"]

# ---------- facts, splits, swaps: identical to swap.py ----------
facts = {f["id"]: f for f in json.load(open("../data/facts.json"))}
KA = dict(np.load(f"../data/keys_{donor}.npz")); KB = dict(np.load(f"../data/keys_{recip}.npz"))
rowA = {int(i): r for r, i in enumerate(KA["fact_ids"])}; rowB = {int(i): r for r, i in enumerate(KB["fact_ids"])}
joint = sorted(set(rowA) & set(rowB))
tokA, tokB = AutoTokenizer.from_pretrained(MODELS[donor]), AutoTokenizer.from_pretrained(MODELS[recip])
first_tok = {i for i in joint if len(tokA(facts[i]["prefix"])["input_ids"]) == 1 or len(tokB(facts[i]["prefix"])["input_ids"]) == 1}
joint = [i for i in joint if i not in first_tok]
joint = [i for i in joint if facts[i]["answer"].lower() not in facts[i]["subject"].lower()]
subjects = sorted({facts[i]["subject"] for i in joint}); rng.shuffle(subjects)
n = len(subjects)
tr_s = set(subjects[: int(0.55 * n)]); va_s = set(subjects[int(0.55 * n): int(0.75 * n)])
split = {i: ("train" if facts[i]["subject"] in tr_s else "val" if facts[i]["subject"] in va_s else "test") for i in joint}
ids = {s: [i for i in joint if split[i] == s] for s in ("train", "val", "test")}

def make_swaps(pool):
    by_rel = {}
    for i in pool:
        by_rel.setdefault(facts[i]["relation"], []).append(i)
    swaps = []
    for f in pool:
        pre = facts[f]["template"].split("{}")[0]
        cands = [g for g in by_rel[facts[f]["relation"]]
                 if facts[g]["subject"] != facts[f]["subject"] and facts[g]["answer"] != facts[f]["answer"]
                 and facts[g]["template"].split("{}")[0] == pre]
        if cands:
            swaps.append((f, rng.choice(cands)))
    return swaps

val_swaps = make_swaps(ids["val"])
if len(val_swaps) > N_VAL_SWAPS:
    val_swaps = rng.sample(val_swaps, N_VAL_SWAPS)
test_swaps = make_swaps(ids["test"])
log("layers", (lA, lB), "| facts per split", {k: len(v) for k, v in ids.items()}, "| test swaps", len(test_swaps))

def keys(K, row, fids, layer):
    return K["keys"][[row[i] for i in fids], layer - 1, :].astype(np.float64)

XA, XB = keys(KA, rowA, ids["train"], lA), keys(KB, rowB, ids["train"], lB)
muA, muB = XA.mean(0), XB.mean(0)
dA, dB = XA.shape[1], XB.shape[1]

# ---------- models: recipient for swaps, both lm_heads for the J-lens ----------
mB = AutoModelForCausalLM.from_pretrained(MODELS[recip], dtype=torch.float32).to(DEV).eval()
mA = AutoModelForCausalLM.from_pretrained(MODELS[donor], dtype=torch.float32)
WA = mA.lm_head.weight.detach().double().numpy(); del mA
WB = mB.lm_head.weight.detach().double().cpu().numpy()
JA = torch.load(f"../data/multihop/jlens_{donor}.pt")["J"][lA - 1].double().numpy()
JB = torch.load(f"../data/multihop/jlens_{recip}.pt")["J"][lB - 1].double().numpy()

def word_ids(tok):
    return np.array([i for i in range(len(tok)) if re.fullmatch(r" [A-Za-z]{3,}", tok.decode([i]))])

# ---------- bases (d x kmax, orthonormal columns) ----------
KMAX = 512
def basis_pca(X, mu):
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return Vt[:KMAX].T

def basis_jread(W, J):
    G = W.T @ W
    w, V = np.linalg.eigh(J.T @ G @ J)
    return V[:, np.argsort(-w)[:KMAX]]

def basis_jactive(W, J, X, mu, tok, top=25):
    wid = word_ids(tok)
    Ww = W[wid]                                    # [nw, d]
    L = (X - mu) @ J.T @ Ww.T                      # J-lens readout of centered keys, word tokens only
    act = np.argsort(-L, axis=1)[:, :top]
    cnt = np.bincount(act.ravel(), minlength=len(wid))
    order = [j for j in np.argsort(-cnt, kind="stable") if cnt[j] > 0][:1024]
    V = (Ww[order] @ J).T                          # lens vectors J^T W_U[w], [d, m]
    V /= np.linalg.norm(V, axis=0, keepdims=True)
    Q, Rr = np.linalg.qr(V)
    keep = np.abs(np.diag(Rr)) > 1e-6              # drop words already spanned by earlier ones
    words = [tok.decode([int(wid[o])]) for o in order]
    return Q[:, keep][:, :KMAX], len(order), [w for w, k in zip(words, keep) if k][:40]

def basis_random(d):
    Q, _ = np.linalg.qr(np_rng.standard_normal((d, KMAX)))
    return Q

BA, BB, info = {}, {}, {}
BA["pca"], BB["pca"] = basis_pca(XA, muA), basis_pca(XB, muB)
BA["jread"], BB["jread"] = basis_jread(WA, JA), basis_jread(WB, JB)
BA["jactive"], nA_act, wA = basis_jactive(WA, JA, XA, muA, tokA)
BB["jactive"], nB_act, wB = basis_jactive(WB, JB, XB, muB, tokB)
BA["random"], BB["random"] = basis_random(dA), basis_random(dB)
info["jactive_words"] = {"donor_active_words": nA_act, "recipient_active_words": nB_act,
                         "donor_first_words": wA, "recipient_first_words": wB,
                         "donor_rank": BA["jactive"].shape[1], "recipient_rank": BB["jactive"].shape[1]}
log("J-active words: donor", nA_act, "recipient", nB_act, "| first donor words:", wA[:15])

# ---------- 1. overlap ----------
KS = [8, 16, 32, 64, 128, 256, 512]
def var_frac(X, mu, Q):
    C = X - mu
    return float(np.linalg.norm(C @ Q) ** 2 / np.linalg.norm(C) ** 2)

overlap = {}
for side, X, mu, Bs, d in (("donor", XA, muA, BA, dA), ("recipient", XB, muB, BB, dB)):
    P256 = Bs["pca"][:, :256]
    o = {"d": d, "random_expectation_in_pca256": 256 / d, "variance": {}, "inside_pca256": {}, "median_cos_with_pca256": {}}
    for name in ("pca", "jread", "jactive", "random"):
        o["variance"][name] = {k: var_frac(X, mu, Bs[name][:, :k]) for k in KS if k <= Bs[name].shape[1]}
        if name != "pca":
            o["inside_pca256"][name] = {k: float(np.linalg.norm(P256.T @ Bs[name][:, :k]) ** 2 / k)
                                        for k in KS if k <= Bs[name].shape[1]}
            o["median_cos_with_pca256"][name] = {k: float(np.median(np.linalg.svd(P256.T @ Bs[name][:, :k], compute_uv=False)))
                                                 for k in KS if k <= Bs[name].shape[1]}
    overlap[side] = o
    log(side, "variance held  k=32:", {nm: round(o["variance"][nm].get(32, float("nan")), 3) for nm in o["variance"]},
        "| inside PCA-256 (k=32):", {nm: round(v.get(32, float("nan")), 3) for nm, v in o["inside_pca256"].items()},
        "random", round(256 / d, 3))

# ---------- 2. compression transfer ----------
pad = tokB.pad_token_id if tokB.pad_token_id is not None else tokB.eos_token_id
encs = [encode_fact(tokB, facts[g]["prompt"], facts[g]["prefix"], facts[f]["answer"]) for f, g in test_swaps]
keep = [k for k, e in enumerate(encs) if e is not None]
sw = [test_swaps[k] for k in keep]; encs = [encs[k] for k in keep]
ZA_test = keys(KA, rowA, [f for f, g in sw], lA)
HB_own = keys(KB, rowB, [g for f, g in sw], lB)            # recipient's own key for its prompt

@torch.no_grad()
def run(vecs, B=64):
    hits = []
    block = mB.model.layers[lB - 1]
    cur = {}
    def hook(mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        hs[cur["rows"], cur["pos"]] = cur["v"].to(hs.dtype)
        return out
    h = block.register_forward_hook(hook)
    try:
        for b in range(0, len(encs), B):
            be = encs[b: b + B]
            ids_, att = batch_pad(be, pad)
            cur["rows"] = torch.arange(len(be), device=DEV)
            cur["pos"] = torch.tensor([e["subj_pos"] for e in be], device=DEV)
            cur["v"] = torch.tensor(vecs[b: b + B], dtype=torch.float32, device=DEV)
            hs = mB.model(input_ids=ids_.to(DEV), attention_mask=att.to(DEV)).last_hidden_state
            for i, e in enumerate(be):
                s, n_ = e["ans_start"], e["n_ans"]
                pred = mB.lm_head(hs[i, s - 1: s - 1 + n_]).argmax(-1).tolist()
                hits.append(int(pred == e["ids"][s: s + n_]))
    finally:
        h.remove()
    return hits

def procrustes(CA, CB):
    U, _, Vt = np.linalg.svd(CB.T @ CA, full_matrices=False)
    return U @ Vt, np.linalg.norm(CB) / np.linalg.norm(CA)

def transfer(QA, QB, mode):
    CA, CB = (XA - muA) @ QA, (XB - muB) @ QB
    R, s = procrustes(CA, CB)
    cB = s * ((ZA_test - muA) @ QA) @ R.T                   # predicted recipient coordinates
    if mode == "mean":
        V = muB + cB @ QB.T
    else:
        V = HB_own + (cB - (HB_own - muB) @ QB) @ QB.T
    return run(V)

def acc(h): return float(np.mean(h))
def wilson(h, z=1.96):
    n_ = len(h); p = acc(h); d = 1 + z * z / n_; c = (p + z * z / (2 * n_)) / d
    w = z * math.sqrt(p * (1 - p) / n_ + z * z / (4 * n_ * n_)) / d
    return [round(100 * (c - w), 1), round(100 * (c + w), 1)]

I_A, I_B = np.eye(dA), np.eye(dB)
full = transfer(I_A, I_B, "mean")
self_h = run(keys(KB, rowB, [f for f, g in sw], lB))
log(f"full rotation {acc(full):.1%} (published {pub['test']['rotation']['acc']}%) | self swap {acc(self_h):.1%} "
    f"(published {pub['test']['self_swap']['acc']}%) | n={len(sw)}")
trans = {"full": {"acc": acc(full), "ci": wilson(full)}, "self": {"acc": acc(self_h), "ci": wilson(self_h)}, "n": len(sw)}
for mode in ("mean", "edit"):
    for name in ("pca", "jread", "jactive", "random"):
        row = {}
        for k in KS:
            if k > min(BA[name].shape[1], BB[name].shape[1]):
                continue
            h = transfer(BA[name][:, :k], BB[name][:, :k], mode)
            row[k] = {"acc": acc(h), "ci": wilson(h), "rel_to_full": acc(h) / max(acc(full), 1e-9)}
        trans[f"{mode}/{name}"] = row
        log(f"{mode:4s} {name:8s} " + "  ".join(f"k={k}:{v['acc']:.1%}" for k, v in row.items()))

json.dump({"donor": donor, "recipient": recip, "layers": [lA, lB], "overlap": overlap, "transfer": trans, "info": info},
          open(out_path, "w"), indent=1)
log("saved", out_path)
