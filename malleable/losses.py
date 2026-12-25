"""Losses and accuracy. Targets of -1 are ignored everywhere."""

import torch
import torch.nn.functional as F


def lm_loss(logits, y):
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-1)


@torch.no_grad()
def exact_match(logits, y):
    """Per row: 1.0 if every scored token is predicted correctly (greedy, teacher-forced)."""
    mask = y != -1
    correct = (logits.argmax(-1) == y) | ~mask
    return correct.all(dim=1).float()
