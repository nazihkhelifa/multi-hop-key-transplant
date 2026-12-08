"""Word-alignment check: do the two models' J-spaces line up by one rotation, for words
the rotation never saw?

For a donor layer lA and recipient layer lB, every word w that both tokenizers write the
same way has a J-lens vector in each model: v_A(w) = J_A^T W_U,A[w], v_B(w) likewise.
  * fit an orthogonal rotation R on half of the words (train)
  * for each held-out word, rotate v_A(w) and find its nearest neighbor (cosine) among
    the recipient's held-out word vectors. Hit if the neighbor is w itself.
Also reported for the Plato's Key fact rotation (fit on one-hop facts, never on words)
applied to the same held-out words, a random rotation, and the 18 country words alone.

Layers: the city-word layers chosen in mh_swap.py, plus a sweep over matched depths.

usage: python mh_align.py <donor> <recipient> <out.json>
"""
import sys, json, re, time
import numpy as np
import torch
from mh_common import DEV, load, COUNTRIES, first_token

donor, recip, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
ROOT = "../../"
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
rng = np.random.default_rng(0)

prev = json.load(open(ROOT + f"results/multihop/{donor}_to_{recip}.json"))
tokA, mA = load(donor); tokB, mB = load(recip)
LA, LB = mA.config.num_hidden_layers, mB.config.num_hidden_layers
JA = torch.load(ROOT + f"data/multihop/jlens_{donor}.pt")["J"].to(DEV)
JB = torch.load(ROOT + f"data/multihop/jlens_{recip}.pt")["J"].to(DEV)
WUA = mA.lm_head.weight.detach().float(); WUB = mB.lm_head.weight.detach().float()

def table(tok):
    t = {}
    for i in range(len(tok)):
        s = tok.decode([i])
        if re.fullmatch(r" [A-Za-z]{3,}", s):
            t.setdefault(s, i)
    return t
ta, tb = table(tokA), table(tokB)
words = sorted(set(ta) & set(tb))
countries = [" " + v[0] for v in COUNTRIES.values()]
log("shared words", len(words))

perm = rng.permutation(len(words))
train = [words[i] for i in perm[: len(words) // 2]]
test = [w for w in (words[i] for i in perm[len(words) // 2:]) if w not in countries]
test_eval = test[:4000]                    # nearest-neighbor pool and queries
train = [w for w in train if w not in countries]   # countries never used to fit

def vecs(W, J, l, tab, ws):
    with torch.no_grad():
        V = W[torch.tensor([tab[w] for w in ws], device=DEV)] @ J[l - 1]
    V = V.double()
    return V / V.norm(dim=1, keepdim=True)

def procrustes(XA, XB):     # rows paired; returns R (dB x dA)
    U, _, Vt = torch.linalg.svd(XB.T @ XA, full_matrices=False)
    return U @ Vt

def fact_rotation(lA, lB):
    facts = {f["id"]: f for f in json.load(open(ROOT + "data/facts.json"))}
    KA = np.load(ROOT + f"data/keys_{donor}.npz"); KB = np.load(ROOT + f"data/keys_{recip}.npz")
    rowA = {int(i): r for r, i in enumerate(KA["fact_ids"])}; rowB = {int(i): r for r, i in enumerate(KB["fact_ids"])}
    joint = [i for i in sorted(set(rowA) & set(rowB))
             if len(tokA(facts[i]["prefix"])["input_ids"]) > 1 and len(tokB(facts[i]["prefix"])["input_ids"]) > 1
             and facts[i]["answer"].lower() not in facts[i]["subject"].lower()]
    A = torch.tensor(KA["keys"][[rowA[i] for i in joint], lA - 1], dtype=torch.float64, device=DEV)
    B = torch.tensor(KB["keys"][[rowB[i] for i in joint], lB - 1], dtype=torch.float64, device=DEV)
    return procrustes(A - A.mean(0), B - B.mean(0))

def random_rotation():
    dA, dB = mA.config.hidden_size, mB.config.hidden_size
    if dB >= dA:
        Q, _ = torch.linalg.qr(torch.randn(dB, dA, dtype=torch.float64, device=DEV))
    else:
        Q, _ = torch.linalg.qr(torch.randn(dA, dB, dtype=torch.float64, device=DEV)); Q = Q.T
    return Q

def nn_accuracy(R, QA, PB):
    """QA: donor vectors [n, dA]; PB: recipient vectors [n, dB], same word order."""
    M = QA @ R.T
    M = M / M.norm(dim=1, keepdim=True)
    S = M @ PB.T                                   # [n, n] cosine
    rank = (S > S.diag()[:, None]).sum(1)
    return {"top1": float((rank == 0).double().mean()), "top10": float((rank < 10).double().mean()),
            "median_rank": float(rank.double().median()), "pool": int(len(rank))}

def evaluate(lA, lB, with_fact=True):
    TA, TB = vecs(WUA, JA, lA, ta, train), vecs(WUB, JB, lB, tb, train)
    R_word = procrustes(TA, TB)
    QA, PB = vecs(WUA, JA, lA, ta, test_eval), vecs(WUB, JB, lB, tb, test_eval)
    CA, CB = vecs(WUA, JA, lA, ta, countries), vecs(WUB, JB, lB, tb, countries)
    out = {"layers": [lA, lB], "depth": [round(lA / LA, 2), round(lB / LB, 2)]}
    rots = {"word": R_word, "random": random_rotation()}
    if with_fact:
        rots["fact"] = fact_rotation(lA, lB)
    for name, R in rots.items():
        out[name] = {"held_out_words": nn_accuracy(R, QA, PB),
                     # countries: query each country among the 18 countries + the held-out pool
                     "countries": nn_accuracy(R, torch.cat([CA, QA]), torch.cat([CB, PB]))}
        # keep only the country rows for the country score
        M = torch.cat([CA, QA]) @ R.T; M = M / M.norm(dim=1, keepdim=True)
        S = M[: len(countries)] @ torch.cat([CB, PB]).T
        rank = (S > S[torch.arange(len(countries)), torch.arange(len(countries))][:, None]).sum(1)
        out[name]["countries"] = {"top1": float((rank == 0).double().mean()), "top10": float((rank < 10).double().mean()),
                                  "median_rank": float(rank.double().median()), "pool": int(S.shape[1])}
    return out

res = {"donor": donor, "recipient": recip, "n_shared_words": len(words), "n_train": len(train),
       "n_test_pool": len(test_eval), "chance_top1": 1 / len(test_eval)}

lA, lB = prev["roles"]["city"]["fact"]["layers"]
res["at_city_swap_layers"] = evaluate(lA, lB)
r = res["at_city_swap_layers"]
log(f"layers {lA}->{lB}:", {k: (f"{r[k]['held_out_words']['top1']:.1%}", f"countries {r[k]['countries']['top1']:.0%}")
                            for k in ("word", "fact", "random")}, f"chance {1/len(test_eval):.3%}")

sweep = []
for fr in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
    a, b = max(1, min(LA - 1, round(fr * LA))), max(1, min(LB - 1, round(fr * LB)))
    e = evaluate(a, b, with_fact=True)
    sweep.append(e)
    log(f"depth {fr:.0%} layers {a}->{b}: word-rotation held-out top1 {e['word']['held_out_words']['top1']:.1%} "
        f"top10 {e['word']['held_out_words']['top10']:.1%} | fact-rotation top1 {e['fact']['held_out_words']['top1']:.1%} "
        f"| countries (word) {e['word']['countries']['top1']:.0%} | random {e['random']['held_out_words']['top1']:.2%}")
res["depth_sweep"] = sweep
json.dump(res, open(out_path, "w"), indent=1)
log("saved", out_path)
