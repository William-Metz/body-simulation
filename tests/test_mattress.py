# tests/test_mattress.py
import numpy as np
from src.mattress import Column


def test_column_initial_height():
    col = Column(row=0, col=0, width=0.1, depth=0.1)
    assert col.height == 0.5  # Default 50%


def test_column_set_height_clamps():
    col = Column(row=0, col=0, width=0.1, depth=0.1)
    col.set_height(1.5)
    assert col.height == 1.0
    col.set_height(-0.5)
    assert col.height == 0.0


def test_column_world_position():
    col = Column(row=2, col=3, width=0.1, depth=0.1)
    pos = col.get_world_position()
    assert np.isclose(pos[0], 0.3)  # col * width
    assert np.isclose(pos[1], 0.2)  # row * depth
