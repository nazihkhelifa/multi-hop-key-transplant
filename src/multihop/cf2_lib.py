"""Helpers for the CounterFact two-hop experiments: encoding, greedy generation with
alias matching, generation with hidden-state edits at the subject's last token, and
subject-token states at every layer."""
import re, functools
import torch
from mh_common import DEV

NEW_TOKENS = 8


def norm(s):
    return re.sub(r"^[\s\"'“”:,.\-]+", "", s).lower()


def hit(gen, aliases):
    g = norm(gen)
    return int(any(g.startswith(a.lower()) for a in aliases))


def encode(tok, it):
    """ids of the prompt and the index of the subject's last token (None if not prefix-stable)."""
    a = tok(it["prefix"], add_special_tokens=True)["input_ids"]
    b = tok(it["prompt"], add_special_tokens=True)["input_ids"]
    if b[: len(a)] != a:
        return None
    return {"ids": b, "pos": len(a) - 1}


@torch.no_grad()
def generate(tok, model, encs, edit=None, layers=(), B=32):
    """Greedy generation. edit(i, l, h) -> new vector for example i at layer l (or None),
    applied at the subject position on the prompt pass only."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    outs = []
    state = {"b0": 0, "off": None}
    def hook(mod, inp, out, l):
        hs = out[0] if isinstance(out, tuple) else out
        if hs.shape[1] == 1 or edit is None:
            return out
        for j in range(hs.shape[0]):
            i = state["b0"] + j
            p = state["off"][j] + encs[i]["pos"]
            new = edit(i, l, hs[j, p].float())
            if new is not None:
                hs[j, p] = new.to(hs.dtype)
        return out
    hooks = [model.model.layers[l - 1].register_forward_hook(functools.partial(hook, l=l)) for l in layers]
    try:
        for b in range(0, len(encs), B):
            be = encs[b: b + B]
            L = max(len(e["ids"]) for e in be)
            ids = torch.full((len(be), L), pad, dtype=torch.long)
            att = torch.zeros((len(be), L), dtype=torch.long)
            off = []
            for j, e in enumerate(be):                     # left padding
                o = L - len(e["ids"]); off.append(o)
                ids[j, o:] = torch.tensor(e["ids"]); att[j, o:] = 1
            state["b0"], state["off"] = b, off
            g = model.generate(input_ids=ids.to(DEV), attention_mask=att.to(DEV), max_new_tokens=NEW_TOKENS,
                               do_sample=False, pad_token_id=pad)
            outs += tok.batch_decode(g[:, L:], skip_special_tokens=True)
    finally:
        for h in hooks:
            h.remove()
    return outs


@torch.no_grad()
def subject_states(tok, model, its):
    """{item id: tensor [L+1, d]} hidden state at the subject's last token, every layer."""
    out = {}
    for it in its:
        e = encode(tok, it)
        hs = model.model(input_ids=torch.tensor([e["ids"]], device=DEV), output_hidden_states=True).hidden_states
        out[it["id"]] = torch.stack([h[0, e["pos"]] for h in hs]).float()
    return out
