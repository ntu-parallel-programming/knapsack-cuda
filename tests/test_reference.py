"""The vendored official implementation must stay byte-identical to upstream."""

import hashlib
from pathlib import Path

import numpy as np

from knapsack_cuda.reference import diff_knapsack as dk

PINNED_SHA256 = "b8b97d8385e44c2efa98ac0ae3601a1d3cc670cc831b542fb0b8bc30e38a0478"


def test_vendored_file_is_pristine():
    path = Path(dk.__file__)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PINNED_SHA256


def test_reference_runs():
    rng = np.random.default_rng(0)
    theta = rng.uniform(1.0, 5.0, size=(2, 5))
    weights = rng.integers(1, 4, size=(2, 5))
    capacity = 6
    values, v_table, q_table = dk.dp_value(theta, capacity, 1.0, weights)
    assert values.shape == (2,)
    assert v_table.shape == (2, 6, capacity + 1)
    assert q_table.shape == (2, 6, capacity + 1)
    assert np.all(np.isfinite(values))
