"""Pronounceable made-up names, so no fact can leak in from the real world."""

import random

ONSETS = [
    "b", "d", "f", "g", "k", "l", "m", "n", "p", "r",
    "s", "t", "v", "z", "br", "dr", "kr", "st", "th", "sh",
]
VOWELS = ["a", "e", "i", "o", "u", "ai", "ou", "ei"]
CODAS = ["", "", "n", "r", "l", "s", "th", "m"]


def syllable(rng):
    return rng.choice(ONSETS) + rng.choice(VOWELS) + rng.choice(CODAS)


def word(rng, min_syl=2, max_syl=3):
    n = rng.randint(min_syl, max_syl)
    return "".join(syllable(rng) for _ in range(n)).capitalize()


def unique_words(rng, n, taken, **kw):
    out = []
    while len(out) < n:
        w = word(rng, **kw)
        if w not in taken:
            taken.add(w)
            out.append(w)
    return out


def unique_people(rng, n, taken):
    out = []
    while len(out) < n:
        name = f"{word(rng)} {word(rng)}"
        if name not in taken:
            taken.add(name)
            out.append(name)
    return out


def make_rng(seed):
    return random.Random(seed)
