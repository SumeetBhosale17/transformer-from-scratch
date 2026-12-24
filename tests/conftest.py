"""Shared fixtures. Conventions: every random draw comes from an explicit Generator."""

import numpy as np
import pytest

@pytest.fixture
def rng():
    """A fresh, seeded generator for test, so test order never changes the numbers."""
    return np.random.default_rng(1234)