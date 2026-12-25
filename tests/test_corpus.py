import random

from malleable.corpus import passage, pretrain_documents, probes
from malleable.world import Fact, build_world


def test_eval_people_never_in_pretraining(cfg):
    w = build_world(cfg)
    text = " ".join(pretrain_documents(w, random.Random(0)))
    assert not any(name in text for name in w.splits["eval"])
    assert not any(name in text for name in w.splits["meta"])


def test_recall_probe_completes_the_passage(cfg):
    w = build_world(cfg)
    fact = w.facts("eval")[0]
    recall = probes(w, fact)[0]
    assert recall.kind == "recall"
    assert recall.prompt + recall.answer == passage(w, fact)


def test_lives_in_has_inference_probe(cfg):
    w = build_world(cfg)
    name = w.splits["eval"][0]
    fact = Fact(name, "lives_in", w.people[name]["lives_in"])
    inference = [p for p in probes(w, fact) if p.kind == "inference"]
    assert inference and w.country_of(name) in inference[0].answer
