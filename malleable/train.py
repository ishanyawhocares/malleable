"""Training loop for both modes.

standard:  next-token loss on pretraining text, plus next-token loss on the meta
           episodes written out as text (passage and probes), so both modes see the
           same tokens.
malleable: next-token loss on pretraining text, plus for each meta episode:
           take an inner SGD step on the passage, then score the probes (learn) and a
           fresh pretraining batch (retain) with the updated weights, and backprop
           through the inner step.
"""

import os

import torch

from .batches import pad_texts, probe_batch
from .checkpoint import save
from .data import build_data
from .evaluate import evaluate_sequential
from .inner import adapt, forward_with, params_of
from .losses import lm_loss
from .model import GPT
from .tokenizer import VOCAB_SIZE
from .tracking import Tracker
from .utils import lr_at, pick_device, seed_everything


def episode_texts(ep):
    """The passage and each probe as separate rows, so every row fits in the block."""
    return [ep.passage] + [p.prompt + p.answer for p in ep.probes]


def standard_loss(model, data, cfg, device):
    x, y = data.stream.sample(cfg.batch_size)
    loss = lm_loss(model(x.to(device)), y.to(device))
    eps = [data.meta_episode() for _ in range(cfg.meta_batch)]
    ex, ey = pad_texts([t for e in eps for t in episode_texts(e)])
    extra = lm_loss(model(ex.to(device)), ey.to(device))
    return loss + extra, {"lm": loss.item(), "episode_lm": extra.item()}


def malleable_loss(model, data, cfg, device):
    params = params_of(model)
    x, y = data.stream.sample(cfg.batch_size)
    loss = lm_loss(forward_with(model, params, x.to(device)), y.to(device))
    learn_total, retain_total = 0.0, 0.0
    for _ in range(cfg.meta_batch):
        ep = data.meta_episode()
        px, py = pad_texts([ep.passage])
        new = adapt(model, params, px.to(device), py.to(device), cfg.inner_lr,
                    cfg.inner_steps, create_graph=not cfg.first_order)
        qx, qy = probe_batch(ep.probes)
        learn_total = learn_total + lm_loss(forward_with(model, new, qx.to(device)), qy.to(device))
        rx, ry = data.stream.sample(max(1, cfg.batch_size // 4))
        retain_total = retain_total + lm_loss(forward_with(model, new, rx.to(device)), ry.to(device))
    learn, retain = learn_total / cfg.meta_batch, retain_total / cfg.meta_batch
    total = loss + cfg.w_learn * learn + cfg.w_retain * retain
    return total, {"lm": loss.item(), "learn": learn.item(), "retain": retain.item()}


LOSSES = {"standard": standard_loss, "malleable": malleable_loss}


def train(cfg):
    seed_everything(cfg.seed)
    device = pick_device(cfg.device)
    data = build_data(cfg)
    model = GPT(cfg, VOCAB_SIZE).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95))
    tracker = Tracker(cfg.out_dir, cfg, use_wandb=cfg.wandb, name=os.path.basename(cfg.out_dir))
    cfg.save(os.path.join(cfg.out_dir, "config.json"))
    print(f"mode {cfg.mode} | {model.num_params() / 1e6:.2f}M params | device {device}")
    loss_fn = LOSSES[cfg.mode]

    for step in range(cfg.steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, cfg)
        model.train()
        loss, parts = loss_fn(model, data, cfg, device)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

        if step % cfg.log_every == 0:
            tracker.log(step, loss=loss.item(), lr=opt.param_groups[0]["lr"], **parts)
        if cfg.eval_every and step > 0 and step % cfg.eval_every == 0:
            tracker.log(step, **evaluate_sequential(model, data, cfg, device, n_facts=cfg.eval_facts // 4))

    final = evaluate_sequential(model, data, cfg, device)
    tracker.log(cfg.steps, **final)
    save(model, cfg, cfg.steps, os.path.join(cfg.out_dir, "model.pt"))
    tracker.close()
    return model, final
