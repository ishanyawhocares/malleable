<p align="center">
  <img src="assets/logo.svg" width="120" alt="Malleable logo">
</p>

<h1 align="center">Malleable</h1>

<p align="center">
  <b>Pretraining language models to keep learning.</b><br>
  A research codebase for training transformers whose weights can absorb a new fact
  with one gradient step, use it in new contexts, and not break what they already know.
</p>

<p align="center">
  <a href="https://github.com/ishanyawhocares/malleable/actions/workflows/tests.yml"><img src="https://github.com/ishanyawhocares/malleable/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <a href="https://colab.research.google.com/github/ishanyawhocares/malleable/blob/main/notebooks/colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="python">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="license">
</p>

---

## The problem

Language models stop learning when pretraining ends. Fine-tuning one on a new fact
usually goes wrong in three ways:

1. **It memorises the wording.** The model can finish the exact sentence it was taught,
   but cannot answer a question about it.
2. **It cannot reason with it.** Told that someone lives in a city, it does not
   conclude which country they live in, even though it knows the city's country.
3. **It forgets.** Each update damages unrelated knowledge.

Retrieval and long context work around this. They do not fix it.

## The idea

Standard pretraining asks only one question of the weights: *do you predict the next
token?* Malleable adds a second: *if you take one plain gradient step on something
new, do you learn it properly?*

At every training step, for a few new-fact episodes:

1. Take a temporary SGD step on the single sentence that teaches the fact.
2. With the updated weights, ask about the fact in different words and ask for an
   inference that needs it (**learn** loss).
3. With the updated weights, measure loss on ordinary pretraining text (**retain** loss).
4. Backpropagate both losses *through the update step* into the original weights.

```
loss = next_token(θ) + w_learn · probes(θ') + w_retain · next_token(θ')
       where θ' = θ − α ∇ next_token(θ; new sentence)
```

The weights are pushed towards places in parameter space where ordinary SGD updates
generalise and stay local. Nothing changes at inference time: no memory module, no
retrieval, no special architecture. It is still one plain transformer updated with
plain SGD.

## Related work

Pieces of this exist; the combination, as a language-model pretraining objective with
scaling curves, is what this repo is for. Closest neighbours:

- **MAML** (Finn et al., 2017) - meta-learning through inner gradient steps.
- **OML** (Javed and White, 2019) - meta-learning representations for continual learning.
- **Editable Neural Networks** (Sinitsin et al., 2020) - training so that edits stay local.
- **MEND, ROME, MEMIT** - editing facts in a trained model after the fact.
- **Titans, test-time training** - architectures that learn at test time.
- **Physics of Language Models 3.1** (Allen-Zhu and Li, 2023) - why models fail to
  extract knowledge they have memorised.

Checking this list properly is open work: see [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md).

## The testbed

A synthetic world, so that nothing can leak in from real data and every answer is checkable.

- Made-up countries, cities and people. Each person has a home city and a job.
- **Pretraining people**: every fact about them is written out in several forms
  (statements, questions, inferences). This teaches the model how forms relate.
- **Meta people**: used only to build new-fact episodes during training.
- **Evaluation people**: never seen in training.

At evaluation time the model learns a sequence of new facts **one after another**
(100 in `configs/small.json`), each from a single sentence and a single SGD step. Then it is asked:

| probe | taught | asked |
|---|---|---|
| recall | `Bora Teith lives in Stoumel.` | `Bora Teith lives in` -> `Stoumel.` |
| paraphrase | | `Q: Where does Bora Teith live? A:` -> `Stoumel.` |
| inference | (and known: Stoumel is in Kaivo) | `Q: Which country does Bora Teith live in? A:` -> `Kaivo.` |

Reported per probe kind: accuracy right after learning each fact (`immediate/*`), after
all facts (`final/*`, which shows forgetting), plus how much old knowledge survives
(`retain_*`) and how pretraining loss moves (`lm_*`).

## Quick start

```bash
git clone https://github.com/ishanyawhocares/malleable && cd malleable
pip install -r requirements.txt

# baseline and method, same data, same steps
python scripts/train.py configs/small.json --mode standard  --out_dir runs/standard
python scripts/train.py configs/small.json --mode malleable --out_dir runs/malleable

python scripts/compare.py runs/standard runs/malleable --plot runs/compare.png
```

No GPU? Use the Colab or Kaggle notebook: [notebooks/colab.ipynb](notebooks/colab.ipynb).
`configs/small.json` is sized for a free T4 GPU.

Other useful commands:

```bash
make test                                     # unit tests, CPU, about 20 seconds
python scripts/train.py configs/small.json --mode malleable --first_order   # cheaper approximation
python scripts/evaluate.py runs/standard/model.pt --eval_replay 8           # baseline with replay
python scripts/train.py configs/small.json --mode malleable --wandb         # log to Weights & Biases
```

## Code map

Every file is short and does one thing.

| file | what it does |
|---|---|
| `malleable/config.py` | all hyperparameters, one dataclass |
| `malleable/names.py`, `templates.py`, `world.py` | the synthetic world |
| `malleable/corpus.py` | world -> pretraining documents, teaching sentences, probes |
| `malleable/batches.py`, `data.py` | text -> tensors |
| `malleable/model.py` | a small GPT (manual attention, so second derivatives work) |
| `malleable/inner.py` | the differentiable inner SGD step |
| `malleable/train.py` | both training objectives and the loop |
| `malleable/evaluate.py` | the sequential new-fact evaluation |
| `malleable/tracking.py`, `report.py` | JSONL logs, W&B, tables and plots |

## Tracking experiments

- Every run writes `config.json`, `metrics.jsonl` and `model.pt` to its `out_dir`.
- `--wandb` mirrors metrics to Weights & Biases.
- Results, including negative ones, go in [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md).
- The plan and decision criteria are in [docs/PLAN.md](docs/PLAN.md).

## Status

Early. The code runs and is tested, and the baseline reproduces the problem (see
below). The malleable run on the same setting has not been done yet.

**Baseline, `configs/small.json`, standard mode, CPU, 1 seed:**

| | before learning | after learning 100 new facts |
|---|---|---|
| old facts, question form | 0.975 | 0.450 |
| new facts, recall | - | 0.110 |
| new facts, paraphrase | - | 0.050 |
| new facts, inference (chance 0.20) | - | 0.160 |

The model knows its pretraining world, but learning new facts one at a time with
plain SGD barely works beyond the exact wording and wipes out half of what it knew.
That is the gap Malleable is trying to close.
**If a standard model with replay or a tuned learning rate matches the malleable
model, the idea is dead, and we will say so here.**

## License

MIT
