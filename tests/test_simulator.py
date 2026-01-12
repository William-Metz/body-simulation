# tests/test_simulator.py
import numpy as np
from src.body import Body, Segment
from src.mattress import Mattress
from src.simulator import Simulator


def test_simulator_creation():
    body = Body()
    mattress = Mattress()
    sim = Simulator(body, mattress)
    assert sim.body is body
    assert sim.mattress is mattress


def test_segment_falls_to_mattress():
    """A floating segment should fall and rest on mattress."""
    mattress = Mattress(rows=4, cols=4, column_width=0.2, column_depth=0.2)
    mattress.set_all_heights(0.5)  # Columns at 50%

    segment = Segment(
        name="test",
        dimensions=(0.2, 0.2, 0.1),
        mass=5.0,
        position=np.array([0.4, 0.4, 0.5])  # Start high
    )
    body = Body(segments=[segment])

    sim = Simulator(body, mattress)
    sim.settle(max_iterations=100)

    # Segment should have fallen close to column height
    col_top = mattress.columns[0].get_top_z()
    expected_z = col_top + segment.height / 2
    assert abs(segment.position[2] - expected_z) < 0.01


def test_settle_returns_stable():
    body = Body()
    mattress = Mattress()
    mattress.set_all_heights(0.5)

    sim = Simulator(body, mattress)
    stable = sim.settle()

    assert stable is True
