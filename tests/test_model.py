import torch

from malleable.model import GPT
from malleable.tokenizer import VOCAB_SIZE


def test_forward_shape(cfg):
    model = GPT(cfg, VOCAB_SIZE)
    x = torch.randint(0, VOCAB_SIZE, (2, 10))
    assert model(x).shape == (2, 10, VOCAB_SIZE)


def test_causal(cfg):
    model = GPT(cfg, VOCAB_SIZE).eval()
    x = torch.randint(0, VOCAB_SIZE, (1, 12))
    y = x.clone()
    y[0, -1] = (y[0, -1] + 1) % VOCAB_SIZE
    assert torch.allclose(model(x)[0, :-1], model(y)[0, :-1], atol=1e-6)
