# tests/test_visualizer.py
import numpy as np
import pytest
from src.body import Body
from src.mattress import Mattress
from src.visualizer import Visualizer


def test_visualizer_creation():
    body = Body()
    mattress = Mattress()
    viz = Visualizer(body, mattress)
    assert viz.body is body
    assert viz.mattress is mattress


def test_visualizer_builds_meshes():
    body = Body()
    mattress = Mattress(rows=4, cols=4)
    viz = Visualizer(body, mattress)

    # Should create meshes without error
    viz._build_body_meshes()
    mattress_mesh = viz._build_mattress_surface()

    assert len(viz._body_actors) > 0
    assert mattress_mesh is not None


def test_visualizer_updates_pressure():
    body = Body()
    mattress = Mattress(rows=4, cols=4)
    viz = Visualizer(body, mattress)

    pressures = np.random.rand(4, 4)
    # Should not raise
    viz.update_pressure_display(pressures)
