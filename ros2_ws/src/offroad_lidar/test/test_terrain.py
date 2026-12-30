import numpy as np
from geometry_msgs.msg import Transform
from terrain import ElevationMap, transform_points


def test_steps_and_bounds():
    points = np.array([[0, 0, 0], [1, 0, .3], [2, 0, .31], [-3, 0, 0],
                       [0, 1, 0], [0, 1, .4], [3, 0, 4], [np.nan, 0, 0]])
    surface = ElevationMap(6, 1., .22)
    grid, _ = surface.update(points, 0., (0, 0, 1))
    assert grid[3].tolist() == [0, -1, -1, 100, 100, 0]
    assert grid[4, 3] == 100
    assert (surface.update(np.empty((0, 3)), 9., (0, 0, 1))[0] == -1).all()


def test_sensor_pose():
    pose = Transform()
    pose.rotation.z = pose.rotation.w = np.sqrt(.5)
    pose.translation.x = 2.
    np.testing.assert_allclose(transform_points(np.array([[1., 0, 0]]), pose), [[2, 1, 0]])


def test_memory_and_confidence():
    surface = ElevationMap(8, .15, .22, memory=2.)
    sensor = (0, 0, 1)
    surface.update(np.array([[0, 0, 0.]]), 0., sensor)
    initial = surface.variance[4, 4]
    surface.update(np.array([[0, 0, .04]]), .1, sensor)
    assert 0 < surface.height[4, 4] < .04
    assert 0 < surface.variance[4, 4] < initial
    grid, usable = surface.update(np.empty((0, 3)), 1., sensor)
    assert not usable and grid[4, 4] == 0
    grid, _ = surface.update(np.empty((0, 3)), 3., sensor)
    assert grid[4, 4] == -1


def test_slope_and_change():
    surface = ElevationMap(8, .15, .22)
    sensor = (0, 0, 1)
    grid, _ = surface.update(np.array([[0, 0, 0], [.16, 0, .12]]), 0., sensor)
    assert grid[4, 4] == grid[4, 5] == 100
    grid, _ = surface.update(np.array([[0, 0, .5]]), .1, sensor)
    assert grid[4, 4] == 100


def test_footprint_only_seeds_unknown_space():
    surface = ElevationMap(40, .15, .22)
    grid = np.full((40, 40), -1, dtype=np.int8)
    grid[20, 20] = 100
    pose = Transform()
    pose.rotation.z = pose.rotation.w = np.sqrt(.5)
    surface.mark_footprint(grid, pose)
    assert grid[20, 20] == 100
    assert grid[25, 20] == 0
    assert grid[20, 25] == -1


def test_occlusion_does_not_clear_obstacles():
    surface = ElevationMap(8, .15, .22)
    sensor = (0, 0, 1)
    surface.update(np.array([[0, 0, 0], [0, 0, .4]]), 0., sensor)
    grid, _ = surface.update(np.empty((0, 3)), 2., sensor)
    assert grid[4, 4] == 100
    grid, _ = surface.update(np.array([[0, 0, 0]]), 3., sensor)
    assert grid[4, 4] == 0


def test_lidarsimtuned_velocity_limits():
    from pathlib import Path
    from geometry_msgs.msg import Twist
    from terrain import VelocityLimits

    repo = Path(__file__).resolve().parents[4]
    limits = VelocityLimits(repo / 'nav_stack/src/Barakuda/barakuda_bringup/config/lidarsimtuned/teb_default.yaml')
    cmd = Twist()
    cmd.linear.x, cmd.linear.y, cmd.angular.z = 5., .2, -2.
    bounded = limits.apply(cmd)
    assert (bounded.linear.x, bounded.linear.y, bounded.angular.z) == (2.78, 0., -1.)
    cmd.linear.x, cmd.angular.z = -1., .3
    bounded = limits.apply(cmd)
    assert (bounded.linear.x, bounded.angular.z) == (-.5, .3)
    cmd.linear.x = float('nan')
    assert limits.apply(cmd) == Twist()


def test_mbf_terminal_status_stops_and_blocks_late_commands():
    from types import SimpleNamespace
    from action_msgs.msg import GoalStatus, GoalStatusArray
    from geometry_msgs.msg import Twist
    from terrain import Terrain

    sent = []
    node = SimpleNamespace(command_enabled=False, last_map=object(), check_map=lambda: None,
                           limits=SimpleNamespace(apply=lambda cmd: cmd),
                           velocity=SimpleNamespace(publish=sent.append))

    def status(*states):
        Terrain.execution_status(node, GoalStatusArray(status_list=[GoalStatus(status=s) for s in states]))

    cmd = Twist()
    cmd.linear.x = 1.
    Terrain.forward(node, cmd)
    assert sent[-1] == Twist()
    status(GoalStatus.STATUS_EXECUTING)
    Terrain.forward(node, cmd)
    assert sent[-1] == cmd
    status(GoalStatus.STATUS_ABORTED)
    assert sent[-1] == Twist()
    Terrain.forward(node, cmd)
    assert sent[-1] == Twist()
    status(GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_EXECUTING)
    Terrain.forward(node, cmd)
    assert sent[-1] == cmd
    status(GoalStatus.STATUS_CANCELING)
    assert sent[-1] == Twist()


def test_scan_selection():
    from collections import deque
    from unittest.mock import Mock
    from sensor_msgs.msg import PointCloud2
    from terrain import Terrain, Time, TransformException

    node = Mock(last_scan=None)
    node.get_clock().now.return_value = Time.from_msg(Time(seconds=2).to_msg())
    def lookup(target, frame, stamp):
        if frame == 'base_link' and stamp.nanoseconds == 1950000000:
            raise TransformException('base delayed')
        return frame

    node.buffer.lookup_transform.side_effect = lookup
    def queue(*times):
        node.pending = deque(maxlen=10)
        for ms in times:
            msg = PointCloud2()
            msg.header.frame_id = 'sensor'
            msg.header.stamp = Time(nanoseconds=ms * 1000000).to_msg()
            node.pending.append((msg, ms))

    node.latest_tf = False
    queue(1800, 1900, 1950)
    assert Terrain.next_scan(node)[-1] == 1900
    node.latest_tf = True
    queue(1900, 1950, 1800, 2050)
    assert Terrain.next_scan(node)[2:] == ('sensor', 'base_link', 1900)
    assert [ms for _, ms in node.pending] == [1950, 2050]
    assert Terrain.next_scan(node) is None
    node.buffer.lookup_transform.side_effect = None
    assert Terrain.next_scan(node)[-1] == 1950
    node.last_scan = Time.from_msg(Time(seconds=2).to_msg())
    queue(1900, 500, 3200)
    assert Terrain.next_scan(node) is None
    assert not node.pending
