import numpy as np
import pytest
from geometry_msgs.msg import PoseStamped
from turn_response import Route, body_motion, rolling, split_error


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('aligned', [True, False])
def test_projection(side, aligned):
    poses = [PoseStamped() for _ in range(3)]
    for i, pose in enumerate(poses):
        pose.pose.position.x = float(i)
        pose.pose.orientation.w = 1.
    yaw = np.arctan(side*.1) if aligned else 0.
    states = np.array([[0, 0, 0, yaw], [1, 1, side*.1, yaw]])
    result = split_error(Route(poses), states)
    assert result['from_forward_m'] == pytest.approx(.1 if aligned else 0.)
    assert result['from_side_m'] == pytest.approx(0. if aligned else .1)


def test_drive():
    np.testing.assert_allclose(rolling([[1, 1, 1, 1], [-1, 1, -1, 1]], .3, 1),
                               [[.3, 0], [0, .6]])


def test_yaw_and_time():
    states = np.array([[0, 0, 0, np.pi-.1], [1, -1, 0, .1-np.pi]])
    assert body_motion(states, [0, 1]) == pytest.approx((1, 0, .2))
    for times in ([0, 0], [-1, 0], [0, 2]):
        with pytest.raises(ValueError):
            body_motion(states, times)
