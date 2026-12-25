"""A small synthetic world: countries, cities and people with a home city and a job.

People are split three ways:
  pretrain - everything about them appears in the pretraining corpus
  meta     - used only to build new-fact episodes during training
  eval     - never seen in training; learned one fact at a time at evaluation
"""

from dataclasses import dataclass, field

from .names import make_rng, unique_people, unique_words
from .templates import JOBS


@dataclass(frozen=True)
class Fact:
    person: str
    relation: str  # "lives_in" or "job"
    obj: str


@dataclass
class World:
    city_country: dict
    people: dict                      # name -> {"lives_in": city, "job": job}
    splits: dict = field(default_factory=dict)  # split name -> list of names

    def facts(self, split):
        return [Fact(p, r, o) for p in self.splits[split] for r, o in self.people[p].items()]

    def country_of(self, person):
        return self.city_country[self.people[person]["lives_in"]]


def build_world(cfg):
    rng = make_rng(cfg.world_seed)
    taken = set(JOBS)
    countries = unique_words(rng, cfg.n_countries, taken, min_syl=2, max_syl=2)
    cities = unique_words(rng, cfg.n_cities, taken)
    city_country = {c: countries[i % len(countries)] for i, c in enumerate(cities)}

    sizes = {"pretrain": cfg.n_people, "meta": cfg.n_meta_people, "eval": cfg.n_eval_people}
    people, splits = {}, {}
    for split, n in sizes.items():
        names = unique_people(rng, n, taken)
        splits[split] = names
        for name in names:
            people[name] = {"lives_in": rng.choice(cities), "job": rng.choice(JOBS)}
    return World(city_country, people, splits)
