# Key transplant between small LLMs

A small CPU-only rerun of the recipe from Hazy Research's post
["Plato's Key"](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Cheng, Liu, Yau and Ré, November 25, 2026).

Take a donor model's hidden state at the last token of a subject, map it into another
model with one orthogonal Procrustes rotation and one global scale, write it over the
recipient's hidden state at its own last subject token, and check whether the recipient
now gives the donor's answer. No weights change and nothing is trained: the map is one
SVD and one number.

Models: Qwen2.5-0.5B, Qwen2.5-1.5B and SmolLM2-360M, all base models. Facts: CounterFact
from the ROME paper. Everything ran on a 4-core cloud CPU without a GPU.

## Results

Test swaps use subjects the fit never saw. A hit means the recipient's greedy answer is
the donor's answer.

| Donor to recipient | Test swaps | Rotation | Self-swap | Rotation / self-swap | Best control | Rotation at the most similar layers |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B to SmolLM2-360M | 206 | 32.0% (66) | 34.5% (71) | 93% | 5.8% | 0.0% (0) |
| SmolLM2-360M to Qwen2.5-0.5B | 206 | 31.1% (64) | 45.6% (94) | 68% | 7.8% | 5.8% (12) |
| Qwen2.5-1.5B to Qwen2.5-0.5B | 238 | 33.2% (79) | 37.0% (88) | 90% | 6.3% | 0.0% (0) |
| Qwen2.5-1.5B to SmolLM2-360M | 245 | 38.4% (94) | 42.9% (105) | 90% | 8.6% | 1.2% (3) |

- **Self-swap** puts the recipient's own key for the donor's subject in place of its key
  for the recipient's subject. It needs no cross-model map, so it is the reference.
- **Best control** is the best of a random rotation, a rotation fit on shuffled pairs and
  the recipient's average key.
- **Most similar layers** are the layer pair where mutual nearest neighbors
  ([Huh et al., 2024](https://arxiv.org/abs/2405.07987), k = 10, their preprocessing)
  rate the two models most alike, searched over all stored layer pairs. They sat at 82 to
  93% of depth. The layers chosen by transfer on validation sat at 25 to 63%.

Pooled over the four pairs: rotation 303 of 895, self-swap 358 of 895, rotation at the
most similar layers 15 of 895.

## Run

From the repository root:

```bash
python3 -m venv venv
./venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
./venv/bin/pip install transformers==5.24.1 numpy==2.5.5
export HF_HOME=$PWD/models
mkdir -p data
curl -L -o data/counterfact.json https://rome.baulab.info/data/dsets/counterfact.json

cd src
../venv/bin/python prepare_facts.py ../data/counterfact.json ../data/facts.json   # 12,630 facts, 16 relations
for m in qwen05 smol360 qwen15; do ../venv/bin/python extract.py $m ../data/facts.json ../data/keys_$m.npz; done
./run_pairs.sh                 # four donor -> recipient pairs, results in ../results/*.json
../venv/bin/python summarize.py
```

On 4 vCPUs extraction took about 6, 5 and 31 minutes, and each pair took 9 to 15 minutes.
Run the pairs one at a time: two jobs sharing 4 cores ran several times slower.

## What each script does

- `src/prepare_facts.py`: one fact per (relation, subject) for 16 CounterFact relations.
- `src/extract.py`: which facts a model knows (greedy decoding reproduces the answer,
  checked with teacher forcing) and its key at every layer for those facts.
- `src/swap.py`: for one donor and one recipient:
  - splits facts by subject, 55% train, 20% validation, 25% test, seed 0;
  - fits the rotation and scale on training facts both models know;
  - picks the swap layers on validation swaps by transfer accuracy (a coarse grid at 5 to
    65% of depth, then a 5 x 5 refinement around the best cell);
  - reports on test swaps: rotation, self-swap, random rotation, shuffled-pair rotation,
    mean key, ridge regression with and without rescaling, and the rotation at the
    mutual-nearest-neighbor layers.
- `src/common.py`: model loading, tokenization checks, the patching hook and the hit check.
- `src/summarize.py`: collects the four pairs into `results/summary.json`.

## Results files

- `results/<donor>_to_<recipient>.json`: everything for one pair, including the selected
  layers, the validation grid, the mutual nearest-neighbor grid, per-relation numbers,
  cluster bootstrap intervals over donor answers, and per-swap records:
  `test_swaps_list` holds each test swap as
  `[relation, donor subject, donor answer, recipient subject, recipient answer]`, and
  `raw_hits[method][i]` is 1 if swap `i` was a hit for that method.
- `results/summary.json`: one row per pair.
- `results/earlier_runs/`: two runs from before the filters below, kept on purpose.
  `broken_run_with_first_token_facts_qwen05_to_smol360.log` is the run where four
  first-token facts dragged the selected donor layer down to layer 1.
  `earlier_run_before_answer_in_subject_filter_qwen05_to_smol360.json` is the run before
  the answer-in-subject filter, with mutual nearest neighbors searched only over the
  transfer grid.

## Two filters, and why

1. **Facts whose last subject token is the first token of the prompt are dropped.**
   Neither model family adds a start-of-sequence token, so position 0 carries massive
   activations. In the first run, 4 such facts (iOS, Spain, iPad, iPhone) out of 1,296
   facts both models knew had keys tens to about 200 times the median norm. They dominated
   the centered fit and cut validation transfer from about 34% to 15%.
2. **Facts whose answer appears inside the subject are dropped** ("Toyota RAV4" is
   produced by Toyota), because recall there can be copying from the prompt rather than a
   lookup in the weights. This removed 446 of 1,292 facts in the first pair.

Swaps also require the same text before the subject in the donor and recipient prompts,
so the donor key was built in the same context it is inserted into.

## Limits

- One random split and 206 to 245 test swaps per pair.
- Fewer training facts (462 to 550) than hidden dimensions.
- The test sets are dominated by language and country relations: 569 of 895 swaps and
  247 of 303 rotation hits come from the three language relations (P103, P37, P364).
- Five of the 16 relations (P413, P136, P1412, P106, P131) have no test swaps at all, so
  the results say nothing about them.
- This repository does not rerun the post's dark-memory, chaining, Wasserstein or
  principal-component experiments.

## License

Code: MIT, see `LICENSE`. CounterFact is not included; it is downloaded from the ROME
project page.
