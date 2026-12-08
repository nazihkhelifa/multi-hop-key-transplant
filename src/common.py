import json, os, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(int(os.environ.get("THREADS", "4")))
torch.manual_seed(0)

MODELS = {
    "qwen05": "Qwen/Qwen2.5-0.5B",
    "qwen15": "Qwen/Qwen2.5-1.5B",
    "smol360": "HuggingFaceTB/SmolLM2-360M",
}


def load(short):
    name = MODELS[short]
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    model.eval()
    return tok, model


def layers_of(model):
    return model.model.layers


def encode_fact(tok, prompt, prefix, answer):
    """Token ids for prompt + ' ' + answer, the index of the last subject token,
    and the slice of answer tokens. Returns None if tokenization is not prefix-stable."""
    ids_prefix = tok(prefix, add_special_tokens=True)["input_ids"]
    ids_prompt = tok(prompt, add_special_tokens=True)["input_ids"]
    ids_full = tok(prompt + " " + answer, add_special_tokens=True)["input_ids"]
    if ids_prompt[: len(ids_prefix)] != ids_prefix:
        return None
    if ids_full[: len(ids_prompt)] != ids_prompt:
        return None
    n_ans = len(ids_full) - len(ids_prompt)
    if n_ans < 1:
        return None
    return {"ids": ids_full, "subj_pos": len(ids_prefix) - 1, "ans_start": len(ids_prompt), "n_ans": n_ans}


def batch_pad(encs, pad_id):
    L = max(len(e["ids"]) for e in encs)
    ids = torch.full((len(encs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(encs), L), dtype=torch.long)
    for i, e in enumerate(encs):
        ids[i, : len(e["ids"])] = torch.tensor(e["ids"])
        att[i, : len(e["ids"])] = 1
    return ids, att


def answer_correct(logits, encs):
    """Greedy decoding reproduces the answer iff the argmax at every answer position
    equals the next answer token (teacher forcing check)."""
    pred = logits.argmax(-1)
    out = []
    for i, e in enumerate(encs):
        s, n = e["ans_start"], e["n_ans"]
        target = torch.tensor(e["ids"][s : s + n])
        out.append(bool((pred[i, s - 1 : s - 1 + n] == target).all()))
    return out


class Patch:
    """Replace the residual stream after block (layer-1) at given positions with given vectors.
    hidden_states[layer] in HF numbering == output of layers[layer-1]."""

    def __init__(self, model, layer):
        self.block = layers_of(model)[layer - 1]
        self.rows, self.pos, self.vecs = None, None, None
        self.h = self.block.register_forward_hook(self.hook)

    def set(self, pos, vecs):
        self.pos = pos
        self.vecs = vecs

    def hook(self, mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        if self.pos is not None and hs.shape[1] > max(self.pos):
            idx = torch.arange(hs.shape[0])
            hs[idx, torch.tensor(self.pos)] = self.vecs.to(hs.dtype)
        return out

    def remove(self):
        self.h.remove()


def hits_fast(model, ids, att, encs):
    """Same check as answer_correct, but applies the LM head only at the answer
    positions (the vocabulary projection dominates cost for small models)."""
    h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
    rows, cols, tgt, owner = [], [], [], []
    for i, e in enumerate(encs):
        s, n = e["ans_start"], e["n_ans"]
        for j in range(n):
            rows.append(i); cols.append(s - 1 + j); tgt.append(e["ids"][s + j]); owner.append(i)
    logits = model.lm_head(h[torch.tensor(rows), torch.tensor(cols)])
    ok = (logits.argmax(-1) == torch.tensor(tgt)).tolist()
    res = [True] * len(encs)
    for o, k in zip(owner, ok):
        if not k:
            res[o] = False
    return res
