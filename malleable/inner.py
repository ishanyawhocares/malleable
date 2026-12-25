"""The inner update: a few plain SGD steps on a new passage, written functionally.

Because the update is a differentiable function of the starting weights, the outer
loss can be backpropagated through it. That is the whole trick.
"""

import torch
from torch.func import functional_call

from .losses import lm_loss


def params_of(model):
    return {k: v for k, v in model.named_parameters()}


def forward_with(model, params, x):
    return functional_call(model, params, (x,))


def adapt(model, params, x, y, lr, steps=1, create_graph=True):
    """Return new weights after `steps` SGD steps on (x, y), starting from `params`."""
    for _ in range(steps):
        loss = lm_loss(forward_with(model, params, x), y)
        grads = torch.autograd.grad(loss, list(params.values()), create_graph=create_graph)
        params = {k: p - lr * g for (k, p), g in zip(params.items(), grads)}
    return params
