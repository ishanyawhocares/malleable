"""Experiment configuration. One flat dataclass, loadable from JSON."""

import json
from dataclasses import asdict, dataclass, fields


@dataclass
class Config:
    # world
    n_people: int = 400          # people seen during pretraining
    n_meta_people: int = 400     # people used to build meta-learning episodes
    n_eval_people: int = 200     # people only ever seen at evaluation time
    n_cities: int = 40
    n_countries: int = 10
    world_seed: int = 0

    # model
    block_size: int = 96
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.0

    # optimisation
    mode: str = "standard"       # "standard" or "malleable"
    steps: int = 3000
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup: int = 100

    # malleable objective
    inner_lr: float = 0.003
    inner_steps: int = 1
    meta_batch: int = 4          # new-fact episodes per outer step
    first_order: bool = False    # skip second derivatives through the inner step
    w_learn: float = 1.0         # weight on using the new fact after the update
    w_retain: float = 1.0        # weight on not damaging old knowledge

    # evaluation
    eval_facts: int = 200        # facts learned one after another at eval time
    eval_lr: float = 0.003
    eval_steps: int = 1
    eval_replay: int = 0         # pretraining sequences replayed per eval update

    # bookkeeping
    seed: int = 1337
    log_every: int = 50
    eval_every: int = 500
    out_dir: str = "runs/default"
    device: str = "auto"
    wandb: bool = False

    @classmethod
    def load(cls, path, **overrides):
        with open(path) as f:
            data = json.load(f)
        data.update({k: v for k, v in overrides.items() if v is not None})
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data):
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self):
        return asdict(self)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
