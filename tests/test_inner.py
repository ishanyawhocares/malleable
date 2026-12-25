import torch

from malleable.batches import pad_texts
from malleable.inner import adapt, forward_with, params_of
from malleable.losses import lm_loss
from malleable.model import GPT
from malleable.tokenizer import VOCAB_SIZE


def test_adapt_lowers_passage_loss(cfg):
    torch.manual_seed(0)
    model = GPT(cfg, VOCAB_SIZE)
    x, y = pad_texts(["Bora Teith lives in Stoumel."])
    params = params_of(model)
    before = lm_loss(forward_with(model, params, x), y).item()
    new = adapt(model, params, x, y, lr=0.5, steps=3, create_graph=False)
    after = lm_loss(forward_with(model, new, x), y).item()
    assert after < before


def test_adapt_matches_manual_sgd(cfg):
    torch.manual_seed(0)
    model = GPT(cfg, VOCAB_SIZE)
    x, y = pad_texts(["Bora Teith lives in Stoumel."])
    new = adapt(model, params_of(model), x, y, lr=0.1, steps=1, create_graph=False)
    lm_loss(model(x), y).backward()
    with torch.no_grad():
        for name, p in model.named_parameters():
            assert torch.allclose(new[name], p - 0.1 * p.grad, atol=1e-6)


def test_second_order_gradient_flows(cfg):
    model = GPT(cfg, VOCAB_SIZE)
    x, y = pad_texts(["Bora Teith lives in Stoumel."])
    new = adapt(model, params_of(model), x, y, lr=0.1, create_graph=True)
    lm_loss(forward_with(model, new, x), y).backward()
    assert all(p.grad is not None for p in model.parameters())
