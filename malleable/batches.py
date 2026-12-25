"""Tensors from text: random pretraining windows, padded passages and probe batches."""

import torch

from .tokenizer import PAD_ID, encode


class PretrainStream:
    """Random fixed-length windows from the concatenated pretraining documents."""

    def __init__(self, docs, block_size, rng):
        rng.shuffle(docs)
        self.data = torch.tensor(encode("\n".join(docs) + "\n"), dtype=torch.long)
        self.block_size = block_size

    def sample(self, batch_size, generator=None):
        hi = len(self.data) - self.block_size - 1
        starts = torch.randint(0, hi, (batch_size,), generator=generator)
        x = torch.stack([self.data[s:s + self.block_size] for s in starts])
        y = torch.stack([self.data[s + 1:s + 1 + self.block_size] for s in starts])
        return x, y


def pad_texts(texts):
    """Next-token inputs and targets for variable-length texts; padding is ignored in the loss."""
    seqs = [encode("\n" + t) for t in texts]
    width = max(len(s) for s in seqs) - 1
    x = torch.full((len(seqs), width), PAD_ID, dtype=torch.long)
    y = torch.full((len(seqs), width), -1, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s) - 1] = torch.tensor(s[:-1])
        y[i, :len(s) - 1] = torch.tensor(s[1:])
    return x, y


def probe_batch(probes):
    """Like pad_texts, but only the answer tokens are scored."""
    seqs, starts = [], []
    for pr in probes:
        prompt = encode("\n" + pr.prompt)
        seqs.append(prompt + encode(pr.answer))
        starts.append(len(prompt) - 1)
    width = max(len(s) for s in seqs) - 1
    x = torch.full((len(seqs), width), PAD_ID, dtype=torch.long)
    y = torch.full((len(seqs), width), -1, dtype=torch.long)
    for i, (s, a) in enumerate(zip(seqs, starts)):
        x[i, :len(s) - 1] = torch.tensor(s[:-1])
        y[i, a:len(s) - 1] = torch.tensor(s[a + 1:])
    return x, y
