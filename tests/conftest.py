import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from malleable.config import Config  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    return Config.load(os.path.join(os.path.dirname(__file__), "..", "configs", "tiny.json"),
                       out_dir=str(tmp_path), steps=4, device="cpu")
