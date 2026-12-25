import os

import pytest

from malleable.tracking import read_metrics
from malleable.train import train


@pytest.mark.parametrize("mode", ["standard", "malleable"])
def test_train_runs_and_logs(cfg, mode):
    cfg.mode = mode
    _, final = train(cfg)
    assert "final/paraphrase" in final and "retain_after/paraphrase" in final
    assert os.path.exists(os.path.join(cfg.out_dir, "model.pt"))
    rows = read_metrics(os.path.join(cfg.out_dir, "metrics.jsonl"))
    assert rows[-1]["step"] == cfg.steps


def test_first_order_runs(cfg):
    cfg.mode, cfg.first_order = "malleable", True
    train(cfg)
