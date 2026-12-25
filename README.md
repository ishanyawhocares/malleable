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

