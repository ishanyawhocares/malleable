import os

import torch

from .config import Config
from .model import GPT
from .tokenizer import VOCAB_SIZE


def save(model, cfg, step, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "step": step}, path)


def load(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    cfg = Config.from_dict(ckpt["config"])
    model = GPT(cfg, VOCAB_SIZE).to(device)
    model.load_state_dict(ckpt["model"])
    return model, cfg, ckpt["step"]
