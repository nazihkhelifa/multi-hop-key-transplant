"""Key transplant between two frozen models, following the recipe in Hazy Research's
"Plato's Key" (Nov 25, 2026): orthogonal Procrustes rotation + one global scale,
fit in closed form on keys of facts both models recall; swap layers chosen on
validation transfer accuracy; results on held-out subjects.

usage: swap.py <donor> <recipient> <out.json>
"""
import sys, json, time, math, random
import numpy as np
import torch
from common import load, encode_fact, batch_pad, answer_correct, Patch, hits_fast

donor, recip, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
SEED = 0
N_VAL_SWAPS = 200
rng = random.Random(SEED)
np_rng = np.random.default_rng(SEED)
t0 = time.time()

def log(*a):
    print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

facts = {f["id"]: f for f in json.load(open("../data/facts.json"))}
KA = dict(np.load(f"../data/keys_{donor}.npz"))
KB = dict(np.load(f"../data/keys_{recip}.npz"))
KA["keys"] = KA["keys"].astype(np.float32); KB["keys"] = KB["keys"].astype(np.float32)
rowA = {int(i): r for r, i in enumerate(KA["fact_ids"])}
rowB = {int(i): r for r, i in enumerate(KB["fact_ids"])}
LA, LB = int(KA["n_layers"]), int(KB["n_layers"])
joint = sorted(set(rowA) & set(rowB))
log(donor, "recalls", len(rowA), "|", recip, "recalls", len(rowB), "| both", len(joint))
# Drop facts whose last subject token is the first token of the prompt. Neither model
# family adds a BOS token, so position 0 is the attention-sink position and carries
# massive activations (norms ~100x the median), which dominate a centered least-squares
# fit. Found in a first run: 4 such facts out of 1,296 jointly recalled ones wrecked the rotation above layer 1.
from transformers import AutoTokenizer
from common import MODELS
_tA, _tB = AutoTokenizer.from_pretrained(MODELS[donor]), AutoTokenizer.from_pretrained(MODELS[recip])
first_tok = [i for i in joint if len(_tA(facts[i]["prefix"])["input_ids"]) == 1 or len(_tB(facts[i]["prefix"])["input_ids"]) == 1]
joint = [i for i in joint if i not in set(first_tok)]
log("dropped first-token subjects", len(first_tok), "| kept", len(joint))
# Drop facts whose answer is written inside the subject ("Toyota RAV4" -> "Toyota"):
# recall there can be copying from the prompt, not a lookup in the weights.
lexical = [i for i in joint if facts[i]["answer"].lower() in facts[i]["subject"].lower()]
joint = [i for i in joint if i not in set(lexical)]
log("dropped answer-in-subject facts", len(lexical), "| kept", len(joint))

# ---- split by subject ----
subjects = sorted({facts[i]["subject"] for i in joint})
rng.shuffle(subjects)
n = len(subjects)
tr_s = set(subjects[: int(0.55 * n)]); va_s = set(subjects[int(0.55 * n): int(0.75 * n)])
split = {i: ("train" if facts[i]["subject"] in tr_s else "val" if facts[i]["subject"] in va_s else "test") for i in joint}
ids = {s: [i for i in joint if split[i] == s] for s in ("train", "val", "test")}
log("facts per split", {k: len(v) for k, v in ids.items()})

def make_swaps(pool):
    """donor fact f (its answer is the target), recipient fact g: same relation,
    different subject, different answer."""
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
log("swaps val", len(val_swaps), "test", len(test_swaps))

def keys(K, row, fids, layer):
    return K["keys"][[row[i] for i in fids], layer - 1, :].astype(np.float64)

# ---- maps ----
def fit_rotation(XA, XB, shuffle=False):
    muA, muB = XA.mean(0), XB.mean(0)
    A, B = XA - muA, XB - muB
    if shuffle:
        B = B[np_rng.permutation(len(B))]
    U, S, Vt = np.linalg.svd(B.T @ A, full_matrices=False)  # (dB x dA) = U S Vt
    R = U @ Vt
    s = np.linalg.norm(B) / np.linalg.norm(A)
    return lambda Z: muB + s * (Z - muA) @ R.T

def random_rotation(XA, XB):
    muA, muB = XA.mean(0), XB.mean(0)
    dA, dB = XA.shape[1], XB.shape[1]
    s = np.linalg.norm(XB - muB) / np.linalg.norm(XA - muA)
    if dB >= dA:
        Q, _ = np.linalg.qr(np_rng.standard_normal((dB, dA)))
    else:
        Q, _ = np.linalg.qr(np_rng.standard_normal((dA, dB))); Q = Q.T
    return lambda Z: muB + s * (Z - muA) @ Q.T

def mean_key(XA, XB):
    muB = XB.mean(0)
    return lambda Z: np.repeat(muB[None], len(Z), 0)

def fit_ridge(XA, XB, alpha, rescale=False):
    muA, muB = XA.mean(0), XB.mean(0)
    A, B = XA - muA, XB - muB
    G = A.T @ A
    lam = alpha * np.trace(G) / G.shape[0]
    W = np.linalg.solve(G + lam * np.eye(G.shape[0]), A.T @ B)
    c = 1.0
    if rescale:
        c = np.linalg.norm(B) / max(np.linalg.norm(A @ W), 1e-9)
    return lambda Z: muB + c * (Z - muA) @ W

# ---- recipient model ----
tok, model = load(recip)
pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

enc_cache = {}
def enc(f, g):
    k = (f, g)
    if k not in enc_cache:
        enc_cache[k] = encode_fact(tok, facts[g]["prompt"], facts[g]["prefix"], facts[f]["answer"])
    return enc_cache[k]

def run(swaps, layer, vecs, B=64):
    """Patch vecs[i] at recipient layer `layer`, last subject token of recipient prompt g,
    and check whether greedy decoding gives donor answer f."""
    keep = [k for k, (f, g) in enumerate(swaps) if enc(f, g) is not None]
    hits = []
    patch = Patch(model, layer)
    try:
        with torch.no_grad():
            for b in range(0, len(keep), B):
                kk = keep[b: b + B]
                be = [enc(*swaps[k]) for k in kk]
                ids_, att = batch_pad(be, pad)
                patch.set([e["subj_pos"] for e in be], torch.tensor(np.stack([vecs[k] for k in kk]), dtype=torch.float32))
                hits += hits_fast(model, ids_, att, be)
    finally:
        patch.remove()
    return hits

# sanity: unpatched recipient reproduces its own answers on recalled test facts,
# and the fast check agrees with the full-logits check
with torch.no_grad():
    sf = ids["test"][:64]
    se = [encode_fact(tok, facts[i]["prompt"], facts[i]["prefix"], facts[i]["answer"]) for i in sf]
    sids, satt = batch_pad(se, pad)
    full = answer_correct(model(input_ids=sids, attention_mask=satt).logits, se)
    fast = hits_fast(model, sids, satt, se)
    log("sanity own-answer recall", sum(fast), "/", len(se), "| fast==full", fast == full)

def acc(h):
    return sum(h) / max(len(h), 1)

def wilson(h, z=1.96):
    n = len(h); p = acc(h)
    if n == 0: return (0, 0)
    d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * (c - w), 1), round(100 * (c + w), 1))

def transfer(swaps, lA, lB, mapper_fn):
    XA, XB = keys(KA, rowA, ids["train"], lA), keys(KB, rowB, ids["train"], lB)
    m = mapper_fn(XA, XB)
    vecs = m(keys(KA, rowA, [f for f, g in swaps], lA))
    return run(swaps, lB, vecs)

def self_swap(swaps, lB):
    vecs = keys(KB, rowB, [f for f, g in swaps], lB)
    return run(swaps, lB, vecs)

def grid(L, fr):
    return sorted({min(max(1, round(x * L)), L - 1) for x in fr})

def knn_sets(K, row, fids, L, k=10):
    """Huh et al. 2024 preprocessing: clip at the mean per-sample 95% |x| quantile,
    L2-normalize (no centering), k nearest by inner product, self excluded."""
    out = {}
    for l in range(1, L):
        X = keys(K, row, fids, l)
        q = np.mean(np.quantile(np.abs(X), 0.95, axis=1))
        X = np.clip(X, -q, q); X = X / np.linalg.norm(X, axis=1, keepdims=True)
        S = X @ X.T; np.fill_diagonal(S, -np.inf)
        out[l] = np.argsort(-S, 1)[:, :k]
    return out

def mknn_full(fids, k=10):
    a, b = knn_sets(KA, rowA, fids, LA, k), knn_sets(KB, rowB, fids, LB, k)
    return {(la, lb): float(np.mean([len(set(a[la][i]) & set(b[lb][i])) / k for i in range(len(fids))]))
            for la in a for lb in b}

def mknn_old(lA, lB, fids, k=10):
    def nn(X):
        X = X - X.mean(0); X = X / np.linalg.norm(X, axis=1, keepdims=True)
        S = X @ X.T; np.fill_diagonal(S, -np.inf)
        return np.argsort(-S, 1)[:, :k]
    a, b = nn(keys(KA, rowA, fids, lA)), nn(keys(KB, rowB, fids, lB))
    return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(fids))]))

# ---- stage 1: coarse grid on validation ----
coarse = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65]
gA, gB = grid(LA, coarse), grid(LB, coarse)
val_grid = {}
for lA in gA:
    for lB in gB:
        val_grid[(lA, lB)] = acc(transfer(val_swaps, lA, lB, fit_rotation))
    log("coarse lA", lA, {lB: round(val_grid[(lA, lB)], 3) for lB in gB})
best = max(val_grid, key=val_grid.get)
log("coarse best", best, val_grid[best])

# ---- stage 2: refine around the best cell ----
rA = [l for l in range(best[0] - 2, best[0] + 3) if 1 <= l < LA]
rB = [l for l in range(best[1] - 2, best[1] + 3) if 1 <= l < LB]
for lA in rA:
    for lB in rB:
        if (lA, lB) not in val_grid:
            val_grid[(lA, lB)] = acc(transfer(val_swaps, lA, lB, fit_rotation))
best = max(val_grid, key=val_grid.get)
lA, lB = best
log("selected layers", best, "val acc", val_grid[best])

# ---- mKNN layer choice (PRH metric) on the same validation facts ----
mk = mknn_full(ids["val"])
best_mk = max(mk, key=mk.get)
if best_mk not in val_grid:
    val_grid[best_mk] = acc(transfer(val_swaps, best_mk[0], best_mk[1], fit_rotation))
log("mKNN best (all layer pairs)", best_mk, round(mk[best_mk], 3), "depth", round(best_mk[0] / LA, 2), round(best_mk[1] / LB, 2), "its val transfer", val_grid[best_mk])

# ---- ridge alpha on validation at the selected layers ----
ridge_val = {a: acc(transfer(val_swaps, lA, lB, lambda XA, XB, a=a: fit_ridge(XA, XB, a))) for a in (1e-3, 1e-2, 1e-1, 1.0)}
a_best = max(ridge_val, key=ridge_val.get)
log("ridge val", ridge_val)

# ---- self-swap by recipient layer on validation (for the depth plot) ----
self_val = {l: acc(self_swap(val_swaps, l)) for l in gB}
log("self-swap val by layer", self_val)

# ---- test ----
res, raw = {}, {}
kept_test = [sw for sw in test_swaps if enc(*sw) is not None]
def record(name, h):
    raw[name] = [int(x) for x in h]
    res[name] = {"acc": round(100 * acc(h), 1), "ci95": wilson(h), "n": len(h), "hits": int(sum(h))}
    log("TEST", name, res[name])

def cluster_boot(a_hits, b_hits=None, B=2000):
    """resample donor answers (clusters) with replacement; CI for acc or for ratio a/b"""
    br = np.random.default_rng(1)
    ans = [facts[f]["answer"] for f, g in kept_test]
    groups = {}
    for i, x in enumerate(ans):
        groups.setdefault(x, []).append(i)
    keys_ = list(groups)
    a = np.array(a_hits); b = np.array(b_hits) if b_hits is not None else None
    vals = []
    for _ in range(B):
        pick = br.choice(len(keys_), len(keys_), replace=True)
        idx = np.concatenate([groups[keys_[j]] for j in pick])
        vals.append(a[idx].sum() / (b[idx].sum() if b is not None else len(idx)))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(lo) * (1 if b is not None else 100), 3), round(float(hi) * (1 if b is not None else 100), 3)]

record("rotation", transfer(test_swaps, lA, lB, fit_rotation))
record("self_swap", self_swap(test_swaps, lB))
record("random_rotation", transfer(test_swaps, lA, lB, random_rotation))
record("shuffled_rotation", transfer(test_swaps, lA, lB, lambda XA, XB: fit_rotation(XA, XB, shuffle=True)))
record("mean_key", transfer(test_swaps, lA, lB, mean_key))
record("ridge", transfer(test_swaps, lA, lB, lambda XA, XB: fit_ridge(XA, XB, a_best)))
record("ridge_rescaled", transfer(test_swaps, lA, lB, lambda XA, XB: fit_ridge(XA, XB, a_best, rescale=True)))
record("rotation_at_mknn_layers", transfer(test_swaps, best_mk[0], best_mk[1], fit_rotation))

per_rel = {}
for k, (f, g) in enumerate(kept_test):
    r = facts[f]["relation"]
    d = per_rel.setdefault(r, {"n": 0, "rotation": 0, "self_swap": 0})
    d["n"] += 1; d["rotation"] += raw["rotation"][k]; d["self_swap"] += raw["self_swap"][k]
def macro(name, min_n=5):
    v = [d[name] / d["n"] for d in per_rel.values() if d["n"] >= min_n]
    return round(100 * float(np.mean(v)), 1) if v else None

summary = {
    "donor": donor, "recipient": recip,
    "layers_donor": LA, "layers_recipient": LB,
    "recalled_donor": len(rowA), "recalled_recipient": len(rowB), "recalled_both": len(joint) + len(first_tok), "dropped_first_token": len(first_tok), "kept": len(joint),
    "n_encodable_donor": int(KA["n_encodable"]), "n_encodable_recipient": int(KB["n_encodable"]),
    "facts_per_split": {k: len(v) for k, v in ids.items()},
    "val_swaps": len(val_swaps), "test_swaps": len(test_swaps),
    "selected_layers": [lA, lB], "selected_depth": [round(lA / LA, 3), round(lB / LB, 3)],
    "val_acc_selected": round(100 * val_grid[best], 1),
    "mknn_layers": list(best_mk), "mknn_depth": [round(best_mk[0] / LA, 3), round(best_mk[1] / LB, 3)],
    "mknn_value": round(mk[best_mk], 3), "mknn_at_selected": round(mk[(lA, lB)], 3),
    "ridge_alpha": a_best, "ridge_val": ridge_val,
    "retention_vs_self_swap": round(sum(raw["rotation"]) / max(sum(raw["self_swap"]), 1), 3),
    "retention_ci95_cluster": cluster_boot(raw["rotation"], raw["self_swap"]),
    "rotation_ci95_cluster": cluster_boot(raw["rotation"]),
    "self_swap_ci95_cluster": cluster_boot(raw["self_swap"]),
    "dropped_answer_in_subject": len(lexical),
    "per_relation": per_rel,
    "macro_rotation": macro("rotation"), "macro_self_swap": macro("self_swap"),
    "distinct_donor_answers_test": len({facts[f]["answer"] for f, g in kept_test}),
    "mknn_full_grid_top5": sorted([[a, b, round(v, 3)] for (a, b), v in mk.items()], key=lambda x: -x[2])[:5],
    "mknn_by_recipient_layer_at_selected_donor": {lb: round(mk[(lA, lb)], 3) for lb in range(1, LB)},
    "raw_hits": raw,
    "test_swaps_list": [[facts[f]["relation"], facts[f]["subject"], facts[f]["answer"], facts[g]["subject"], facts[g]["answer"]] for f, g in kept_test],
    "test": res,
    "val_grid": {f"{a},{b}": round(v, 4) for (a, b), v in sorted(val_grid.items())},
    "mknn_grid": {f"{a},{b}": round(v, 4) for (a, b), v in sorted(mk.items())},
    "self_swap_val_by_layer": self_val,
    "seconds": round(time.time() - t0),
}
json.dump(summary, open(out_path, "w"), indent=1)
log("done", out_path)
