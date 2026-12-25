"""Turns the world into text: pretraining documents, new-fact passages and probes."""

from dataclasses import dataclass

from .templates import CITY_QUESTION, CITY_STATEMENTS, RELATIONS
from .world import Fact


@dataclass(frozen=True)
class Probe:
    prompt: str
    answer: str
    kind: str  # "recall", "paraphrase" or "inference"


def fill(template, world, fact):
    country = world.city_country.get(fact.obj, "")
    return template.format(p=fact.person, o=fact.obj, country=country)


def person_document(world, name, rng):
    """Every statement, question and inference about one person, shuffled."""
    lines = []
    for rel, obj in world.people[name].items():
        spec = RELATIONS[rel]
        fact = Fact(name, rel, obj)
        lines += [fill(t, world, fact) for t in spec["statements"]]
        lines.append("".join(fill(t, world, fact) for t in spec["question"]))
        if spec["inference"]:
            lines.append("".join(fill(t, world, fact) for t in spec["inference"]))
    rng.shuffle(lines)
    return " ".join(lines)


def city_document(world, city, rng):
    country = world.city_country[city]
    lines = [t.format(city=city, country=country) for t in CITY_STATEMENTS]
    lines.append("".join(t.format(city=city, country=country) for t in CITY_QUESTION))
    rng.shuffle(lines)
    return " ".join(lines)


def pretrain_documents(world, rng):
    docs = [person_document(world, p, rng) for p in world.splits["pretrain"]]
    docs += [city_document(world, c, rng) for c in world.city_country]
    return docs


def passage(world, fact, template_idx=0):
    """The single sentence used to teach a new fact."""
    return fill(RELATIONS[fact.relation]["statements"][template_idx], world, fact)


def probes(world, fact, template_idx=0):
    """Recall uses the teaching template, paraphrase the question, inference the country."""
    spec = RELATIONS[fact.relation]
    statement = fill(spec["statements"][template_idx], world, fact)
    cut = statement.rindex(fact.obj)
    out = [Probe(statement[:cut].rstrip(), " " + statement[cut:], "recall")]
    q, a = spec["question"]
    out.append(Probe(fill(q, world, fact), fill(a, world, fact), "paraphrase"))
    if spec["inference"]:
        q, a = spec["inference"]
        out.append(Probe(fill(q, world, fact), fill(a, world, fact), "inference"))
    return out

