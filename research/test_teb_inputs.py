import numpy as np
import pytest
from teb_inputs import reference


def test_prune_before_selecting_window():
    path = np.array([[-1., 0, 0], [-.5, 0, 0], [0, 0, 0], [.05, 0, 0], [.1, 0, .7]])
    remaining, local, via, terminal = reference(path, np.zeros(3), 10.)
    assert len(remaining) == 4  # strict prune radius
    assert len(local) == 3
    np.testing.assert_allclose(via, [[.1, 0]])
    assert terminal and local[-1, 2] == pytest.approx(.7)


def test_via_before_robot_replacement():
    path = np.array([[0., 0, 0], [.11, 0, 0], [.2, 0, .9]])
    robot = np.array([.04, 0, .5])
    _, local, via, _ = reference(path, robot, 10.)
    np.testing.assert_allclose(local[0], robot)
    np.testing.assert_allclose(via, [[.11, 0]])


def test_heading_wrap():
    path = np.array([[0., 0, 0], [.5, 0, 0], [.2, .01, 0],
                     [0, 0, 0], [-.3, 0, 0], [-.5, 0, 0]])
    _, local, _, terminal = reference(path, np.zeros(3), .4)
    assert not terminal
    assert abs(local[-1, 2]) > 3.1
