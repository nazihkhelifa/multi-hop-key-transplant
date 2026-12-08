"""Step 1 tool: fit a Jacobian lens (Gurnee, Sofroniew, Lindsey et al., 2026) for one model.

For each layer l, J_l = average over source positions t (t >= SKIP) of
    sum_{t' >= t} d h_final[t'] / d h_l[t]
where h_final is the model's last hidden state (after the final norm) and h_l is the
residual stream after block l. Readout of an activation h at layer l:
    logits = lm_head(J_l h).
The J-lens vector of token w at layer l is J_l^T W_U[w].
Fit on N_SEQ wikitext-2 sequences of SEQ tokens (like the J++ post: 64 x 128).
Plain gradients: this is the original J-lens, not the J++ / R-lens variants.

usage: python jlens.py <short_model> <out.pt> [n_seq]
"""
import sys, time
import torch
import pyarrow.parquet as pq
from mh_common import load, DEV

import os
from huggingface_hub import hf_hub_download

# WikiText-2 raw train split, pinned to the revision used for the published lenses.
# Set WIKITEXT_PARQUET to use a local copy instead.
WIKI = os.environ.get("WIKITEXT_PARQUET") or hf_hub_download(
    "Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet",
    repo_type="dataset", revision="b08601e04326c79dfdd32d625aee71d232d685c3")
SEQ, SKIP, B = 128, 16, 4
K = int(os.environ.get("JK", "16"))

short, out_path = sys.argv[1], sys.argv[2]
N_SEQ = int(sys.argv[3]) if len(sys.argv) > 3 else 64
tok, model = load(short)
for p in model.parameters():
    p.requires_grad_(False)
L, d = model.config.num_hidden_layers, model.config.hidden_size

text = "\n".join(t for t in pq.ParquetFile(WIKI).read().column("text").to_pylist() if len(t) > 200)
ids_all = tok(text[:3_000_000], add_special_tokens=False)["input_ids"]
seqs = torch.tensor(ids_all[: N_SEQ * SEQ]).view(N_SEQ, SEQ)

J = torch.zeros(L - 1, d, d, device=DEV)   # J[l-1] for hidden_states[l], l = 1..L-1
n_src = 0
t0 = time.time()
for b in range(0, N_SEQ, B):
    x = seqs[b: b + B].to(DEV)
    emb = model.model.embed_tokens(x).detach().requires_grad_(True)
    with torch.enable_grad():
        out = model.model(inputs_embeds=emb, output_hidden_states=True)
        hs = out.hidden_states           # 0 = embeddings, L = final (normed)
        final = hs[-1]                   # [B, T, d]
        inner = list(hs[1:L])            # residual after blocks 1..L-1
        for i0 in range(0, d, K):
            k = min(K, d - i0)
            go = torch.zeros(k, *final.shape, device=DEV, dtype=final.dtype)
            go[torch.arange(k), :, :, torch.arange(i0, i0 + k)] = 1.0
            grads = torch.autograd.grad(final, inner, grad_outputs=go, is_grads_batched=True, retain_graph=True)
            for li, g in enumerate(grads):            # g: [k, B, T, d]
                J[li, i0: i0 + k] += g[:, :, SKIP:, :].float().sum((1, 2))
    n_src += x.shape[0] * (SEQ - SKIP)
    print(f"{short} batch {b // B + 1}/{(N_SEQ + B - 1) // B} {time.time() - t0:.0f}s", flush=True)
    del out, hs, final, inner

J /= n_src
torch.save({"J": J.cpu(), "n_src": n_src, "n_seq": N_SEQ, "seq": SEQ, "skip": SKIP, "model": short}, out_path)
print("saved", out_path, f"{time.time() - t0:.0f}s")
