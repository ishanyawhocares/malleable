"""Everything a run needs from the synthetic world, built once from the config."""

import random
from dataclasses import dataclass

from .batches import PretrainStream
from .corpus import passage, pretrain_documents, probes
from .templates import RELATIONS
from .world import build_world


@dataclass
class Episode:
    fact: object
    passage: str
    probes: list


def make_episode(world, fact, rng):
    idx = rng.randrange(len(RELATIONS[fact.relation]["statements"]))
    return Episode(fact, passage(world, fact, idx), probes(world, fact, idx))


@dataclass
class Data:
    world: object
    stream: PretrainStream
    meta_facts: list
    eval_episodes: list
    rng: random.Random

    def meta_episode(self):
        return make_episode(self.world, self.rng.choice(self.meta_facts), self.rng)


def build_data(cfg):
    world = build_world(cfg)
    rng = random.Random(cfg.seed)
    stream = PretrainStream(pretrain_documents(world, rng), cfg.block_size, rng)
    eval_rng = random.Random(cfg.world_seed + 1)
    eval_facts = world.facts("eval")
    eval_rng.shuffle(eval_facts)
    eval_episodes = [make_episode(world, f, eval_rng) for f in eval_facts]
    return Data(world, stream, world.facts("meta"), eval_episodes, rng)
