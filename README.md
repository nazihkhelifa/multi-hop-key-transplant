# Can a language model hand another the middle step?

Multi-hop key transplant between two small LLMs, with the Jacobian lens.

This is an independent follow-up to
["Plato's Key"](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
(Cheng, Liu, Yau and Ré, November 2026). It tests the question the post leaves open in
"Looking ahead": does key transfer extend to **multi-hop reasoning**?

Take a two-hop question: *"Osaka is a city in a country whose capital is"*. The model has
to find a hidden middle step, the **bridge** (Japan), and then answer Tokyo. This
repository asks two things:

1. Can one model's hidden state at the subject be moved into a different model, through
   one rotation and one scale, so that the recipient goes on to answer the *donor's*
   question with its own weights?
2. Is the transferred information the bridge itself? To test this, we move only the
   coordinates that the **Jacobian lens** (J-lens) of
   [Gurnee, Sofroniew et al. (2026)](https://transformer-circuits.pub/2026/workspace/index.html)
   reads as the candidate bridge words.

Models: **Qwen2.5-0.5B** (24 layers, width 896) and **SmolLM2-360M** (32 layers,
width 960). Both are base models from different families. No weights are changed and no
model is trained.

📄 **Write-up with figures and worked examples:** https://nazihkhelifa.github.io/multi-hop-key-transplant/
(source: [`docs/index.html`](docs/index.html)).

> Status: preliminary. The work covers two small models and one split and seed per
> experiment. See [Limitations](#limitations).

---

## Headline results

All numbers are on held-out test swaps. A **hit** means the recipient's answer is the
**donor's** two-hop answer. Without any edit, that rate is 0%. Brackets give 95% intervals.

### 1. City → country → capital (53 cities, 18 countries, 400 test swaps per direction)

The edit writes into one position, the last token of the city, at one layer.

| | Qwen → SmolLM | SmolLM → Qwen |
|---|---|---|
| Layers (donor → recipient) | 7 → 12 | 22 → 7 |
| **Plato's Key rotation, whole state** | **65.25%** (261) [60.5–69.8] | **73.5%** (294) [69.0–77.6] |
| Same-model self swap (ceiling) | 86.25% | 84.5% |
| Rotation fitted only on shared-word J-lens vectors (no facts) | 55.5% | 59.25% |
| Random rotation | 3.75% | 0.0% |
| Rotation fitted on shuffled pairs | 2.75% | 2.5% |
| Recipient's mean state | 3.75% | 0.5% |
| Edit the 7 relation tokens instead ("is a city in a country whose") | 0% | 0% |

### 2. Move only the bridge: J-space edits (same 400 swaps)

`V` holds the recipient's J-lens vectors for the 18 candidate countries. Only the
coordinates `V⁺h` change: `h ← h + V(α·V⁺z − V⁺h)`, where `z` is the rotated donor state.

| | Qwen → SmolLM | SmolLM → Qwen |
|---|---|---|
| Whole-state transfer (from table 1) | 65.25% | 73.5% |
| **Bridge coordinates only, 18 of 896/960 dims** | **70.75%** (283) [66.1–75.0] | **58.0%** (232) [53.1–62.7] |
| Only the two coordinates of the own and donor country | 79.75% (319) | 81.75% (327) |
| Everything *except* the bridge coordinates | 1.0% | 0.25% |
| Random rotation, bridge-coordinate edit | 3.5% | 1.75% |
| Same-model bridge-coordinate edit (ceiling) | 83.25% | 88.0% |

The two-coordinate row is not label-free: it uses the known own and donor countries to
choose the two directions. The 18-country row uses only the candidate list.

### 3. Two-hop questions built from CounterFact (264 test swaps)

Example: *"Magnus Carlsen has a citizenship from a country whose capital is"*. There are
eight question types. The bridge is a country, company, city or language, and the
candidate list has 34, 32, 12 or 20 words depending on the bridge type.

| | Qwen → SmolLM | SmolLM → Qwen |
|---|---|---|
| Whole-state transfer | 58.3% (154) [52.3–64.1] | 46.2% (122) [40.3–52.2] |
| **Bridge coordinates only** | **65.5%** (173) [59.6–71.0] | **53.4%** (141) [47.4–59.3] |
| Everything except the bridge coordinates | 4.5% | 1.9% |
| Random rotation, bridge-coordinate edit | 4.9% | 5.3% |
| Same-model self swap | 54.2% | 47.7% |
| **Word-indexed: no rotation at all** | 53.0% (140) [47.0–59.0] | 42.0% (111) [36.2–48.1] |
| Word-indexed with shuffled word assignment | 0.4% | 4.5% |

For the word-indexed rows, the donor's coordinates on its own bridge-word lens vectors are
written onto the recipient's lens vectors for the *same words*. Each coordinate is
standardized per word: `c = μ_B + α·σ_B·(c_A − μ_A)/σ_A`. No fitted map is involved.

### 4. Cross-question transfer

The donor answers one question type and the recipient is asked another, for example
capital → official language. If only the final answer were being copied, this could not
work.

| | Qwen → SmolLM | SmolLM → Qwen |
|---|---|---|
| City task: donor asked capital, recipient asked language (400 swaps) | 70.75% [66.1–75.0] | 65.25% [60.5–69.8] |
| CounterFact, bridge coordinates only (256 swaps) | 56.2% [50.1–62.2] | 48.8% [42.8–54.9] |
| CounterFact, whole state | 43.8% | 48.0% |
| CounterFact, random rotation | 3.5% | 7.4% |

### 5. Where is the bridge? J-lens probe at the city token (53 cities)

The table gives the share of prompts whose bridge country is in the top 10 at the city's
last token.

| Layer | Qwen J-lens | Qwen logit lens | | Layer | SmolLM J-lens | SmolLM logit lens |
|---|---|---|---|---|---|---|
| 5 | 40% | 0% | | 8 | 49% | 0% |
| 7 | 89% | 0% | | 10 | 72% | 0% |
| 10 | 96% | 0% | | 13 | 89% | 0% |
| 15 | 96% | 0% | | 21 | 98% | 0% |

The ordinary logit lens never exceeds 19% at the city token in either model. The full
per-layer series is in `results/multihop/qwen05_to_smol360.json` → `step1`.

### One worked example

Qwen reads "Osaka" and its layer-7 state is written into SmolLM's layer 12 while SmolLM
reads "Coimbra":

- **Before the swap,** SmolLM's lens at the city token reads Portuguese, Portugal and
  Lisbon. Its answer is Lisbon at 83%.
- **The moved vector,** read by SmolLM's own lens, ranks Japan first, ahead of Japanese,
  Tokyo and Nagasaki. Its cosine with the state it replaces is −0.06.
- **After the swap,** SmolLM's answer is **Tokyo at 90%**.

The full layer-by-layer readouts are in
[`results/multihop/example_osaka_coimbra_q2s.txt`](results/multihop/example_osaka_coimbra_q2s.txt).
A failure case is in
[`example_gwangju_antalya_q2s.txt`](results/multihop/example_gwangju_antalya_q2s.txt).

---

## Method in brief

- **One-hop map:** orthogonal Procrustes rotation `R` plus one global scale `s`
  (Plato's Key). It is fitted on the hidden states at the last subject token of the 846
  one-hop CounterFact facts that both models recall. It is never fitted on two-hop
  questions or bridge labels. The fitted scale is s = 11.632 for Qwen → SmolLM.
- **Transfer:** `z = μ_B + s·R(h_A − μ_A)`, written over the recipient's residual stream
  at the last subject token. "Layer *l*" is the residual stream after block *l*.
- **J-lens:** for each layer, `J_l` is the average over source positions *t* of
  Σ<sub>t′≥t</sub> ∂h<sub>final</sub>[t′]/∂h<sub>l</sub>[t].
  - It is estimated from 64 chunks of 128 tokens of WikiText-2, using positions 16–127,
    which gives 7,168 source positions.
  - A word's lens vector is `J_lᵀ W_U[w]`, taken from the word's first token.
  - This is a simplified version of Anthropic's construction. Our "J-space" is just the
    span of a fixed candidate-word list, read through the pseudo-inverse.
- **Model selection:** layers, layer bands and α are chosen on validation subjects only.
  Test subjects are disjoint from validation subjects.

---

## Repository layout

```
src/                      one-hop pipeline (from P0rt/platos-key-small-models, MIT)
  prepare_facts.py        CounterFact -> facts.json
  extract.py              subject-token hidden states for every fact and layer -> keys_*.npz
  swap.py                 one-hop Procrustes transfer with controls
  summarize.py, run_pairs.sh
  jspace_compress.py      is Plato's Key's "shared low-dim space" the J-space? (PCA vs J-lens bases)
  multihop/
    mh_common.py          two-hop city items, prompts, model loading, patch hooks
    jlens.py              fit the Jacobian lens for one model
    probe_items.py        which city questions each model answers on its own
    mh_swap.py            main city experiment: J-lens probe, whole-state transfer, controls, cross-task
    mh_strict.py          J-space (bridge-coordinate) edits and the everything-except-bridge control
    mh_align.py           do the two models' word lens vectors align under one rotation?
    cf2_data.py           build two-hop questions from CounterFact facts both models know
    cf2_probe.py          which of those each model answers on its own
    cf2_lib.py            generation with edits, alias matching
    cf2_swap.py           CounterFact two-hop: whole state, bridge-only, word-indexed, PCA, cross-question
    soc_probe.py          probe the SOCRATES two-hop dataset on both models
    show_example.py       print one swap layer by layer, with J-lens readouts
    probe_adv.py, adv_lib.py, adv_rescue.py   reasoning-rescue experiment (not yet run)
results/multihop/         every JSON result and log of the multi-hop experiments
results_published/        the upstream repository's published one-hop results
results/qwen05_to_smol360.json   our own one-hop rerun of Qwen -> SmolLM
data/multihop/cf2_items.json     the CounterFact two-hop question set
docs/index.html           the write-up
docs/UPSTREAM_README.md   the original one-hop README
```

---

## Reproduce

Python 3.13 was used here. numpy 2.5.5 has no wheel for Python 3.11.

The one-hop part runs on CPU. The J-lens fit backpropagates through every layer, so a
CUDA GPU is strongly recommended. The scripts pick up the GPU automatically.

```bash
python -m venv venv
# CPU:  pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
# GPU:  pip install torch==2.15.0  (CUDA build for your system)
./venv/bin/pip install -r requirements.txt
export HF_HOME=$PWD/models
mkdir -p data/multihop results/multihop
curl -L -o data/counterfact.json https://rome.baulab.info/data/dsets/counterfact.json
```

On Windows, use `venv\Scripts\python` and `$env:HF_HOME="$PWD\models"`.

**Step 1 · One-hop keys and maps** (run from `src/`):

```bash
cd src
../venv/bin/python prepare_facts.py ../data/counterfact.json ../data/facts.json
for m in qwen05 smol360; do ../venv/bin/python extract.py $m ../data/facts.json ../data/keys_$m.npz; done
../venv/bin/python swap.py qwen05 smol360 ../results/qwen05_to_smol360.json    # optional rerun
```

**Step 2 · J-lens** (run from `src/multihop/`). WikiText-2 is downloaded automatically at
a pinned revision.

```bash
cd multihop
../../venv/bin/python jlens.py qwen05  ../../data/multihop/jlens_qwen05.pt
../../venv/bin/python jlens.py smol360 ../../data/multihop/jlens_smol360.pt
```

**Step 3 · City-task experiments:**

```bash
../../venv/bin/python probe_items.py ../../results/multihop/probe.json
for p in "qwen05 smol360" "smol360 qwen05"; do set -- $p
  ../../venv/bin/python mh_swap.py   $1 $2 ../../results/multihop/${1}_to_${2}.json
  ../../venv/bin/python mh_strict.py $1 $2 ../../results/multihop/strict_${1}_to_${2}.json
  ../../venv/bin/python mh_align.py  $1 $2 ../../results/multihop/align_${1}_to_${2}.json
done
```

**Step 4 · CounterFact two-hop:**

```bash
../../venv/bin/python cf2_data.py  ../../data/multihop/cf2_items.json     # or use the committed file
../../venv/bin/python cf2_probe.py ../../data/multihop/cf2_items.json ../../results/multihop/cf2_probe.json
for p in "qwen05 smol360" "smol360 qwen05"; do set -- $p
  ../../venv/bin/python cf2_swap.py $1 $2 ../../results/multihop/cf2_${1}_to_${2}.json
done
```

**Step 5 · Inspect one swap:**

```bash
../../venv/bin/python show_example.py qwen05 smol360 Osaka Coimbra
```

**Optional:**
- `soc_probe.py` needs the SOCRATES dataset (Yang et al.) placed at
  `data/multihop/socrates/SOCRATES_v1.csv`. It is not redistributed here.
- `jspace_compress.py` runs from `src/` and needs the one-hop keys and both lenses.

---

## Limitations

- **Scale:** two frozen small models, 360M and 500M parameters, and one cross-family pair.
- **Map-fitting overlap on CounterFact:** the fact rotation is fitted on one-hop facts
  that include the hop-one facts behind the CounterFact two-hop subjects, with a different
  prompt. The city task does not have this overlap, and the word-indexed method uses no
  fitted map.
- **Replication:** one split and one seed per experiment. Chain types are unbalanced, and
  some cross-question routes have only 15–21 swaps.
- **Answer leakage** is not fully ruled out. The donor's lens can show the capital as well
  as the country. The cross-question tests reduce this concern but do not close it.
- **Scoring:** the city task scores the recipient's next-word ranking (teacher-forced) and
  stores no generated text. CounterFact scores 8 greedy tokens against gold aliases.
- **One-hop numbers:** the one-hop figures in the write-up come from the upstream
  published results (`results_published/`). Our own rerun of Qwen → SmolLM, at layers
  6 → 14, gave 35.9% for the rotation against 36.4% for the self swap. The reverse
  direction was not rerun.
- **No reasoning rescue yet:** the code for repairing questions the recipient gets wrong
  (`adv_rescue.py`) is included, but it has not been run.

---

## Credits and license

- **One-hop pipeline:** [P0rt/platos-key-small-models](https://github.com/P0rt/platos-key-small-models)
  by Sergei Parfenov, MIT. It reruns
  [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key).
- **Jacobian lens and J-space:** Gurnee, Sofroniew et al., *Verbalizable Representations
  Form a Global Workspace in Language Models*, Anthropic, 2026.
- **Data:** CounterFact (Meng et al., ROME) and WikiText-2.

This repository is not affiliated with the authors of Plato's Key or with Anthropic. MIT License, see
[LICENSE](LICENSE).
