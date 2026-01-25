# tests/test_mattress.py
import numpy as np
from src.mattress import Column, Mattress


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


def test_mattress_default_grid():
    mattress = Mattress()
    assert mattress.rows == 32
    assert mattress.cols == 16
    assert len(mattress.columns) == 32 * 16
    assert mattress.column_width == 0.05  # 5cm columns per spec
    assert mattress.column_depth == 0.05


def test_mattress_custom_grid():
    mattress = Mattress(rows=4, cols=8)
    assert mattress.rows == 4
    assert mattress.cols == 8


def test_mattress_get_column():
    mattress = Mattress(rows=4, cols=4)
    col = mattress.get_column(2, 3)
    assert col.row == 2
    assert col.col == 3


def test_mattress_set_all_heights():
    mattress = Mattress(rows=2, cols=2)
    mattress.set_all_heights(0.75)
    for col in mattress.columns:
        assert col.height == 0.75


def test_mattress_dimensions():
    mattress = Mattress(rows=16, cols=8, column_width=0.1, column_depth=0.1)
    assert np.isclose(mattress.total_width, 0.8)
    assert np.isclose(mattress.total_depth, 1.6)
