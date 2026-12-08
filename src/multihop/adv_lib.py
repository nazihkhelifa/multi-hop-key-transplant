"""Shared machinery for the advanced experiments (A-D) on one donor -> recipient pair.

Conventions, same as mh_swap.py / mh_strict.py:
  * hidden_states[l] = residual stream after block l; edits hook block l-1's output.
  * The edited position is the last token of the subject (city or person).
  * Layers are NOT re-tuned here: the donor/recipient layers are the city-word layers that
    mh_swap.py selected on validation (results/multihop/<donor>_to_<recip>.json).
  * Rotations: "fact" = Plato's Key orthogonal Procrustes on one-hop CounterFact keys;
    "word" = Procrustes on J-lens vectors of shared words; "random" = random semi-orthogonal.
  * Means and the global scale are computed per (task, layer) over the subjects of that
    task (labels are never used; test subjects contribute to the means, as noted in README).
"""
import json, functools, re, math
import numpy as np
import torch
from mh_common import (DEV, COUNTRIES, items, person_items, encode_task, load, greedy_hits, first_token, readout)

ROOT = "../../"
ALL_BRIDGES = [v[0] for v in COUNTRIES.values()]


def acc(h):
    return float(np.mean(h)) if len(h) else float("nan")


def wilson(h, z=1.96):
    n = len(h)
    if n == 0:
        return [float("nan"), float("nan")]
    p = acc(h); d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - w), 1), round(100 * (c + w), 1)]


class Pair:
    def __init__(self, donor, recip, seed=0):
        self.donor, self.recip = donor, recip
        self.rng = np.random.default_rng(seed)
        self.tokA, self.mA = load(donor); self.tokB, self.mB = load(recip)
        self.padB = self.tokB.pad_token_id if self.tokB.pad_token_id is not None else self.tokB.eos_token_id
        self.LA, self.LB = self.mA.config.num_hidden_layers, self.mB.config.num_hidden_layers
        self.JA = torch.load(ROOT + f"data/multihop/jlens_{donor}.pt")["J"].to(DEV)
        self.JB = torch.load(ROOT + f"data/multihop/jlens_{recip}.pt")["J"].to(DEV)
        self.WUA = self.mA.lm_head.weight.detach().float(); self.WUB = self.mB.lm_head.weight.detach().float()
        prev = json.load(open(ROOT + f"results/multihop/{donor}_to_{recip}.json"))
        self.lA, self.lB = prev["roles"]["city"]["fact"]["layers"]
        self.strict = json.load(open(ROOT + f"results/multihop/strict_{donor}_to_{recip}.json"))["methods"]
        p1 = json.load(open(ROOT + "results/multihop/probe.json")); p2 = json.load(open(ROOT + "results/multihop/probe_adv.json"))
        self.probe = {m: {"city": p1[m]["capital"], "person": p2[m]["person"], "hop1": p2[m]["hop1"],
                          "city_language": p1[m]["language"]} for m in (donor, recip)}
        self.items = {"city": items(), "person": person_items()}
        self._keys = None

    # ---------- knowledge ----------
    def knows(self, model, task, subject):
        return self.probe[model][task].get(subject, 0) == 1

    # ---------- states ----------
    @functools.lru_cache(maxsize=None)
    def _state(self, side, task, rel, subject, answer):
        tok, model = (self.tokA, self.mA) if side == "A" else (self.tokB, self.mB)
        e = encode_task(tok, task, rel, subject, answer)
        ids = torch.tensor([e["ids"][: e["ans_start"]]], device=DEV)
        with torch.no_grad():
            hs = model.model(input_ids=ids, output_hidden_states=True).hidden_states
        return torch.stack([h[0, e["city_last"]] for h in hs]).float()     # [L+1, d]

    def state(self, side, task, it, rel="capital"):
        return self._state(side, task, rel, it["city"], it["capital"] if rel == "capital" else it["bridge"])

    @functools.lru_cache(maxsize=None)
    def center_scale(self, taskA, taskB, lA, lB):
        XA = torch.stack([self.state("A", taskA, it)[lA] for it in self.items[taskA]]).cpu().numpy().astype(np.float64)
        XB = torch.stack([self.state("B", taskB, it)[lB] for it in self.items[taskB]]).cpu().numpy().astype(np.float64)
        muA, muB = XA.mean(0), XB.mean(0)
        return muA, muB, np.linalg.norm(XB - muB) / np.linalg.norm(XA - muA)

    # ---------- rotations ----------
    def keys(self):
        if self._keys is None:
            facts = {f["id"]: f for f in json.load(open(ROOT + "data/facts.json"))}
            KA = np.load(ROOT + f"data/keys_{self.donor}.npz"); KB = np.load(ROOT + f"data/keys_{self.recip}.npz")
            rowA = {int(i): r for r, i in enumerate(KA["fact_ids"])}; rowB = {int(i): r for r, i in enumerate(KB["fact_ids"])}
            joint = [i for i in sorted(set(rowA) & set(rowB))
                     if len(self.tokA(facts[i]["prefix"])["input_ids"]) > 1 and len(self.tokB(facts[i]["prefix"])["input_ids"]) > 1
                     and facts[i]["answer"].lower() not in facts[i]["subject"].lower()]
            self._keys = (KA["keys"][[rowA[i] for i in joint]], KB["keys"][[rowB[i] for i in joint]])
        return self._keys

    @functools.lru_cache(maxsize=None)
    def rotation(self, lA, lB, kind="fact"):
        dA, dB = self.mA.config.hidden_size, self.mB.config.hidden_size
        if kind == "random":
            if dB >= dA:
                Q, _ = np.linalg.qr(self.rng.standard_normal((dB, dA)))
            else:
                Q, _ = np.linalg.qr(self.rng.standard_normal((dA, dB))); Q = Q.T
            return Q
        if kind == "fact":
            KA, KB = self.keys()
            A = KA[:, lA - 1].astype(np.float64); B = KB[:, lB - 1].astype(np.float64)
            A = A - A.mean(0); B = B - B.mean(0)
        elif kind == "word":
            ta, tb = self.word_tables()
            common = sorted(set(ta) & set(tb))
            with torch.no_grad():
                A = (self.WUA[torch.tensor([ta[w] for w in common], device=DEV)] @ self.JA[lA - 1]).cpu().numpy().astype(np.float64)
                B = (self.WUB[torch.tensor([tb[w] for w in common], device=DEV)] @ self.JB[lB - 1]).cpu().numpy().astype(np.float64)
            A /= np.linalg.norm(A, axis=1, keepdims=True); B /= np.linalg.norm(B, axis=1, keepdims=True)
        U, _, Vt = np.linalg.svd(B.T @ A, full_matrices=False)
        return U @ Vt

    @functools.lru_cache(maxsize=None)
    def word_tables(self):
        def table(tok):
            t = {}
            for i in range(len(tok)):
                s = tok.decode([i])
                if re.fullmatch(r" [A-Za-z]{3,}", s):
                    t.setdefault(s, i)
            return t
        return table(self.tokA), table(self.tokB)

    def rotate(self, hA, lA, lB, taskA, taskB, kind="fact"):
        """donor state (tensor [dA]) -> recipient coordinates (tensor [dB])."""
        muA, muB, s = self.center_scale(taskA, taskB, lA, lB)
        z = hA.cpu().numpy().astype(np.float64)
        return torch.tensor(muB + s * (z - muA) @ self.rotation(lA, lB, kind).T, dtype=torch.float32, device=DEV)

    def donor_layer(self, lB_, lA0, lB0):
        return int(min(self.LA - 1, max(1, round(lA0 + (lB_ - lB0) * self.LA / self.LB))))

    # ---------- lens dictionaries ----------
    @functools.lru_cache(maxsize=None)
    def lens_vectors(self, side, l, words):
        tok, W, J = (self.tokA, self.WUA, self.JA) if side == "A" else (self.tokB, self.WUB, self.JB)
        tw = [first_token(tok, w.strip())[0] for w in words]
        V = (W[torch.tensor(tw, device=DEV)] @ J[l - 1]).T.contiguous()     # [d, k]
        return V, torch.linalg.pinv(V)

    def bridge_rank(self, side, l, h, word):
        model, tok, J = (self.mA, self.tokA, self.JA) if side == "A" else (self.mB, self.tokB, self.JB)
        lg = readout(model, (h.float() @ J[l - 1].T)[None])[0]
        t = first_token(tok, word)[0]
        return int((lg > lg[t]).sum())

    def top_words(self, side, l, h, k, pool=None):
        """top-k shared words (strings) in the J-lens readout of h."""
        model, J = (self.mA, self.JA) if side == "A" else (self.mB, self.JB)
        ta, tb = self.word_tables()
        tab = ta if side == "A" else tb
        common = pool or sorted(set(ta) & set(tb))
        ids = torch.tensor([tab[w] for w in common], device=DEV)
        lg = readout(model, (h.float() @ J[l - 1].T)[None])[0][ids]
        return [common[i] for i in torch.topk(lg, k).indices.tolist()]

    # ---------- run edits on the recipient ----------
    def run(self, encs, fns, layers):
        """fns[i](l, h) -> new vector for example i's subject position at layer l (or None).
        Returns greedy hits."""
        state = {"b": (0, 0)}
        hooks = []
        def hook(mod, inp, out, l):
            hs = out[0] if isinstance(out, tuple) else out
            if hs.shape[1] == 1:
                return out
            b0, b1 = state["b"]
            for j, i in enumerate(range(b0, b1)):
                pos = encs[i]["city_last"]
                new = fns[i](l, hs[j, pos].float())
                if new is not None:
                    hs[j, pos] = new.to(hs.dtype)
            return out
        for l in layers:
            hooks.append(self.mB.model.layers[l - 1].register_forward_hook(functools.partial(hook, l=l)))
        try:
            hits = []
            for b in range(0, len(encs), 32):
                state["b"] = (b, min(b + 32, len(encs)))
                hits += greedy_hits(self.mB, encs[b: b + 32], self.padB)
        finally:
            for h in hooks:
                h.remove()
        return hits

    def enc_B(self, task, subject, answer, rel="capital"):
        return encode_task(self.tokB, task, rel, subject, answer)
