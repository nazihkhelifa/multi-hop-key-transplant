"""For one model: which facts it recalls (greedy), and its key (hidden state at the
last subject token) at every layer, for the facts it recalls.

usage: extract.py <short_model> <facts.json> <out.npz> [limit]
"""
import sys, time, json
import numpy as np
import torch
from common import load, encode_fact, batch_pad, answer_correct

short, facts_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
facts = json.load(open(facts_path))
if limit:
    facts = facts[:limit]
tok, model = load(short)
pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
L = model.config.num_hidden_layers

encs, ids_ok = [], []
for f in facts:
    e = encode_fact(tok, f["prompt"], f["prefix"], f["answer"])
    if e is not None:
        encs.append(e); ids_ok.append(f["id"])
print(short, "encodable", len(encs), "of", len(facts), flush=True)

order = np.argsort([len(e["ids"]) for e in encs])  # length-sorted batches
recalled = np.zeros(len(encs), dtype=bool)
keys = {}
B = 64
t0 = time.time()
with torch.no_grad():
    for bi in range(0, len(order), B):
        idx = order[bi : bi + B]
        be = [encs[i] for i in idx]
        ids, att = batch_pad(be, pad)
        out = model(input_ids=ids, attention_mask=att, output_hidden_states=True)
        ok = answer_correct(out.logits, be)
        hs = torch.stack(out.hidden_states[1:L], 1)  # layers 1..L-1, [b, L-1, T, d]
        for j, i in enumerate(idx):
            recalled[i] = ok[j]
            if ok[j]:
                keys[i] = hs[j, :, be[j]["subj_pos"], :].to(torch.float16).numpy()
        if bi // B % 20 == 0:
            print(f"{bi+len(idx)}/{len(order)} recalled={recalled.sum()} {time.time()-t0:.0f}s", flush=True)

rec_idx = np.array(sorted(keys))
np.savez(out_path,
         fact_ids=np.array(ids_ok)[rec_idx],
         keys=np.stack([keys[i] for i in rec_idx]),  # [n, L-1, d], layer k+1 at index k
         n_encodable=len(encs),
         n_layers=L)
print(short, "recalled", len(rec_idx), "of", len(encs), f"{time.time()-t0:.0f}s", flush=True)
