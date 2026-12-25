import random

import torch

from malleable.batches import PretrainStream, pad_texts, probe_batch
from malleable.corpus import Probe
from malleable.tokenizer import decode, encode


def test_stream_targets_are_shifted_inputs():
    stream = PretrainStream(["abcdefghijklmnop"] * 4, 8, random.Random(0))
    x, y = stream.sample(3)
    assert x.shape == y.shape == (3, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_pad_texts_masks_padding():
    x, y = pad_texts(["ab", "abcd"])
    assert (y[0] == -1).sum() == 2
    assert (y[1] == -1).sum() == 0


def test_probe_batch_scores_only_answer():
    x, y = probe_batch([Probe("Q: who? A:", " Bo.", "paraphrase")])
    scored = y[0][y[0] != -1].tolist()
    assert decode(scored) == " Bo."
    assert len(scored) == len(encode(" Bo."))
