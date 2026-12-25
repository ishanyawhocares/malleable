"""Character-level tokenizer with a fixed alphabet.

A fixed alphabet means names invented at evaluation time never fall out of vocabulary.
"""

import string

PAD = "\0"
CHARS = PAD + "\n" + string.ascii_letters + " .,?:'-"
STOI = {c: i for i, c in enumerate(CHARS)}
VOCAB_SIZE = len(CHARS)
PAD_ID = STOI[PAD]


def encode(text):
    return [STOI[c] for c in text]


def decode(ids):
    return "".join(CHARS[i] for i in ids if i != PAD_ID)
