"""The test that matters: learn new facts one after another with plain SGD.

For each new fact we take `eval_steps` SGD steps on its single teaching sentence.
We report, per probe kind (recall, paraphrase, inference):
  before    - accuracy before any learning (should be near zero)
  immediate - accuracy right after learning that fact
  final     - accuracy after all facts have been learned (forgetting shows up here)
and how much old knowledge survives (retain_*) and how pretraining loss moves (lm_*).
"""

import copy
import random
from collections import defaultdict

import torch

from .batches import pad_texts, probe_batch
from .corpus import probes as make_probes
from .losses import exact_match, lm_loss


@torch.no_grad()
def probe_accuracy(model, probes, device, chunk=256):
    """Mean exact match per probe kind."""
    hits = defaultdict(list)
    for i in range(0, len(probes), chunk):
        part = probes[i:i + chunk]
        x, y = probe_batch(part)
        em = exact_match(model(x.to(device)), y.to(device)).tolist()
        for pr, e in zip(part, em):
            hits[pr.kind].append(e)
    return {k: sum(v) / len(v) for k, v in hits.items()}


@torch.no_grad()
def heldout_lm(model, data, device, batches=8, batch_size=32):
    gen = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(batches):
        x, y = data.stream.sample(batch_size, generator=gen)
        losses.append(lm_loss(model(x.to(device)), y.to(device)).item())
    return sum(losses) / len(losses)


def old_knowledge_probes(data, n=200):
    """Question-form probes about people from the pretraining corpus."""
    pool = data.world.facts("pretrain")
    facts = random.Random(0).sample(pool, min(n, len(pool)))
    return [p for f in facts for p in make_probes(data.world, f) if p.kind != "recall"]


def prefixed(metrics, prefix):
    return {f"{prefix}/{k}": v for k, v in metrics.items()}


def evaluate_sequential(model, data, cfg, device, n_facts=None):
    episodes = data.eval_episodes[:n_facts or cfg.eval_facts]
    learner = copy.deepcopy(model)
    learner.eval()
    opt = torch.optim.SGD(learner.parameters(), lr=cfg.eval_lr)
    all_probes = [p for ep in episodes for p in ep.probes]
    old = old_knowledge_probes(data)
    gen = torch.Generator().manual_seed(1)

    out = prefixed(probe_accuracy(learner, all_probes, device), "before")
    out.update(prefixed(probe_accuracy(learner, old, device), "retain_before"))
    out["lm_before"] = heldout_lm(learner, data, device)

    immediate = defaultdict(list)
    for ep in episodes:
        x, y = pad_texts([ep.passage])
        for _ in range(cfg.eval_steps):
            loss = lm_loss(learner(x.to(device)), y.to(device))
            if cfg.eval_replay:
                rx, ry = data.stream.sample(cfg.eval_replay, generator=gen)
                loss = loss + lm_loss(learner(rx.to(device)), ry.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        for kind, acc in probe_accuracy(learner, ep.probes, device).items():
            immediate[kind].append(acc)

    out.update({f"immediate/{k}": sum(v) / len(v) for k, v in immediate.items()})
    out.update(prefixed(probe_accuracy(learner, all_probes, device), "final"))
    out.update(prefixed(probe_accuracy(learner, old, device), "retain_after"))
    out["lm_after"] = heldout_lm(learner, data, device)
    return out
