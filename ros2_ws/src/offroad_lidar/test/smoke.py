"""Run only on an isolated ROS domain with lidar.launch.py using simulated time."""
import math
import sys
import time

import numpy as np
import rclpy
from dome import ground_returns
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from nav2_msgs.action import ComputePathToPose, NavigateThroughPoses, NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from tf2_ros import TransformBroadcaster


def main():
    rclpy.init()
    node = rclpy.create_node('barakuda_fixture')
    clock = node.create_publisher(Clock, '/clock', 5)
    tf = TransformBroadcaster(node)
    odom = node.create_publisher(Odometry, '/imu/odometry', 5)
    lidar = node.create_publisher(PointCloud2, '/ouster/points', 5)
    obstacle = '--obstacle' in sys.argv
    detour = '--detour' in sys.argv
    route = '--route' in sys.argv
    mbf = '--mbf' in sys.argv
    cancel = '--cancel' in sys.argv
    cancellation = None
    trajectories = []
    ready = set()
    if mbf:
        from pathlib import Path as FilePath
        import yaml
        from ament_index_python.packages import get_package_share_directory
        config = FilePath(get_package_share_directory('offroad_teb')) / 'teb_default.yaml'
        max_intervals = yaml.safe_load(config.read_text())['TebLocalPlannerROS']['max_samples']
        from mbf_msgs.action import ExePath, GetPath, MoveBase
        from nav_msgs.msg import Path
        from collections import deque
        from nav2_msgs.msg import Costmap
        maps = deque(maxlen=1)

        def on_global(grid):
            if obstacle:
                maps.append(grid)
            ready.add('global')

        node.create_subscription(Costmap, '/mbf_global_costmap', on_global, 1)
        node.create_subscription(Costmap, '/mbf_local_costmap', lambda _: ready.add('local'), 1)
        node.create_subscription(Path, '/teb_trajectory', lambda p: trajectories.append(len(p.poses)), 10)
        action = GetPath if obstacle else MoveBase
        name = 'get_path' if obstacle else 'move_base'
        if cancel:
            action, name = ExePath, 'exe_path'
        client = ActionClient(node, action, '/mbf_simple_server/' + name)
    elif route:
        client = ActionClient(node, NavigateThroughPoses, 'navigate_through_poses')
    elif obstacle:
        client = ActionClient(node, ComputePathToPose, 'compute_path_to_pose')
    else:
        client = ActionClient(node, NavigateToPose, 'navigate_to_pose')
    rate = float(sys.argv[sys.argv.index('--rate') + 1]) if '--rate' in sys.argv else 1.
    commands = []
    pending = []
    active = Twist()
    received = None

    def on_command(cmd):
        commands.append(cmd)
        pending.append((time.monotonic(), cmd))

    node.create_subscription(Twist, '/cmd_vel', on_command, 10)
    ground = np.arange(-5., 9., .10)
    x, y = np.meshgrid(ground, ground)
    points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -.48874)))
    sensor = TransformStamped()
    sensor.child_frame_id = 'os_sensor'
    sensor.transform.translation.z = 1.
    sensor.transform.rotation.w = 1.
    dome = '--dome' in sys.argv
    if dome:
        points = ground_returns(sensor.transform)
        print('OSDome ground returns', len(points))
    position = 0.
    lateral = yaw = distance = 0.
    clearance = math.inf
    wall_x = 3. if detour else 2.
    if obstacle or detour:
        offset = float(sys.argv[sys.argv.index('--wall-offset') + 1]) if '--wall-offset' in sys.argv else 0.
        wall = np.array([[wall_x, y + offset, .5 - .48874] for y in np.arange(-.65, .66, .05)])
        points = np.vstack((points, wall))
    waypoint_gap = math.inf
    if mbf:
        goal = action.Goal()
        if cancel:
            goal.path.header.frame_id = 'odom'
            for i in range(41):
                target = PoseStamped()
                target.header.frame_id = 'odom'
                target.pose.position.x = i * .1
                target.pose.orientation.w = 1.
                goal.path.poses.append(target)
        else:
            target = goal.target_pose
    elif route:
        goal = NavigateThroughPoses.Goal()
        waypoint = PoseStamped()
        waypoint.header.frame_id = 'odom'
        waypoint.pose.position.x = 2.
        waypoint.pose.position.y = 1.
        waypoint.pose.orientation.w = 1.
        target = PoseStamped()
        goal.poses = [waypoint, target]
    elif obstacle:
        goal = ComputePathToPose.Goal()
        target = goal.goal
    else:
        goal = NavigateToPose.Goal()
        target = goal.pose
    target.header.frame_id = 'odom'
    target.pose.position.x = 6. if detour else (4. if obstacle or route or cancel else 2.)
    target.pose.orientation.w = 1.
    intermediate = mbf and route
    if intermediate:
        target.pose.position.x = 2.
        target.pose.position.y = 1.
    request = result = None
    frozen_once = False
    start = previous = time.monotonic()
    while (time.monotonic() - start) * rate < 45:
        now = time.monotonic()
        # Integrate each command only after its arrival in the simulated plant.
        for boundary, new_command in pending + [(now, None)]:
            dt = (boundary - previous) * rate
            turn = active.angular.z * dt
            travel = active.linear.x * dt
            position += travel * math.cos(yaw + turn / 2)
            lateral += travel * math.sin(yaw + turn / 2)
            distance += abs(travel)
            yaw += turn
            previous = boundary
            if new_command is not None:
                active = new_command
                received = boundary
        pending.clear()
        if detour and '--trace' in sys.argv and received is not None:
            print('pose/cmd', position, lateral, yaw, active.linear.x, active.angular.z,
                  'age_s', now - received, 'poses', trajectories[-1] if trajectories else 0,
                  flush=True)
        c, s = math.cos(yaw), math.sin(yaw)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        if detour:
            local = (wall - [position, lateral, 0.]) @ rotation
            gaps = np.maximum(np.abs(local[:, :2]) - [.95, .6], 0.)
            clearance = min(clearance, np.linalg.norm(gaps, axis=1).min())
            if clearance <= 0:
                # Let MBF finish its action before the fixture shuts down ROS.
                if result and not result.done():
                    stop = handle.cancel_goal_async()
                    rclpy.spin_until_future_complete(node, stop, timeout_sec=1.)
                    rclpy.spin_until_future_complete(node, result, timeout_sec=2.)
                raise AssertionError(f'Footprint intersects wall at {position=}, {lateral=}, {yaw=}')
        if route:
            waypoint_gap = min(waypoint_gap, math.hypot(position - 2., lateral - 1.))
        if '--freeze' in sys.argv and not frozen_once and commands and commands[-1].linear.x > .1:
            frozen_once = True
            count = len(commands)
            deadline = time.monotonic() + 1.6
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.03)
            assert len(commands) > count and commands[-1] == Twist()
            print('active motion stopped with clock frozen')
            resumed = time.monotonic()
            start += resumed - now
            now = resumed
            pending.clear()
            active = commands[-1]
            received = None
        previous = now
        stamp = rclpy.time.Time(seconds=(now - start) * rate + 1.).to_msg()
        clock.publish(Clock(clock=stamp))
        base = TransformStamped()
        base.header.stamp = stamp
        base.header.frame_id = 'odom'
        base.child_frame_id = 'base_link'
        base.transform.translation.x = position
        base.transform.translation.y = lateral
        base.transform.rotation.z = math.sin(yaw / 2)
        base.transform.rotation.w = math.cos(yaw / 2)
        sensor.header.stamp = stamp
        sensor.header.frame_id = 'base_link'
        tf.sendTransform([base, sensor])
        msg = Odometry()
        msg.header = base.header
        msg.child_frame_id = 'base_link'
        msg.pose.pose.position.x = position
        msg.pose.pose.position.y = lateral
        msg.pose.pose.orientation = base.transform.rotation
        if commands:
            msg.twist.twist = commands[-1]
        odom.publish(msg)
        sensor.header.frame_id = 'os_sensor'
        scan = points if dome else (points - [position, lateral, 1.]) @ rotation
        lidar.publish(create_cloud_xyz32(sensor.header, scan))
        if (request is None and client.server_is_ready() and now - start > 6
                and (not mbf or len(ready) == 2)):
            request = client.send_goal_async(goal)
        if request and request.done() and result is None:
            handle = request.result()
            assert handle.accepted
            result = handle.get_result_async()
        if cancel and result and cancellation is None and commands and commands[-1].linear.x > .1:
            cancellation = handle.cancel_goal_async()
        if result and result.done():
            if cancel:
                assert cancellation is not None
                if not cancellation.done():
                    rclpy.spin_once(node, timeout_sec=.05)
                    continue
                print('cancel status', result.result().status, 'outcome', result.result().result.outcome)
                assert cancellation.result().goals_canceling
                assert result.result().status == 5
                assert result.result().result.outcome == ExePath.Result.CANCELED
                assert max(trajectories, default=0) >= 3
                deadline = time.monotonic() + .5
                while time.monotonic() < deadline:
                    rclpy.spin_once(node, timeout_sec=.02)
                assert commands[-1] == Twist()
                print('active ExePath canceled and stopped')
                return
            print('status', result.result().status, 'position', position, 'commands', len(commands))
            if mbf:
                print('MBF outcome', result.result().result.outcome, result.result().result.message)
                assert result.result().result.outcome == 0
                if not obstacle:
                    assert max(trajectories, default=0) >= 3, 'No optimized TEB received'
                    print('TEB trajectories', len(trajectories), 'max poses', max(trajectories))
            assert result.result().status == 4
            if intermediate:
                intermediate = False
                target.pose.position.x = 4.
                target.pose.position.y = 0.
                request = result = None
                continue
            if detour and mbf:
                assert max(trajectories) - 1 < max_intervals, 'TEB reached max_samples'
                if '--freeze' in sys.argv:
                    assert frozen_once, 'The fixture never paused in motion'
            if route:
                print('minimum distance to waypoint', waypoint_gap)
                assert waypoint_gap < .7
            if obstacle:
                poses = result.result().result.path.poses
                assert len(poses) > 2
                print('path poses', len(poses))
                crossing = [abs(p.pose.position.y) for p in poses if abs(p.pose.position.x - 2.) < .15]
                print('lateral deviation at wall', min(crossing))
                if mbf:
                    # GridPath routes a point on csf_inflated. TEB handles footprint clearance.
                    grid = maps[-1]
                    m = grid.metadata
                    costs = np.frombuffer(grid.data, np.uint8).reshape(m.size_y, m.size_x)
                    cells = [(math.floor((p.pose.position.y - m.origin.position.y) / m.resolution),
                              math.floor((p.pose.position.x - m.origin.position.x) / m.resolution))
                             for p in poses]
                    assert max(np.abs(np.diff(cells, axis=0)).ravel()) <= 2
                    assert all(costs[cell] != 254 for cell in cells)
                    assert min(crossing) > .65
                    assert costs[int(-m.origin.position.y / m.resolution),
                                 int((wall_x - m.origin.position.x) / m.resolution)] == 254
                else:
                    assert min(crossing) > 1.2
            else:
                print('lateral', lateral, 'length', distance, 'clearance', clearance,
                      'simulated elapsed', (now - start - 6) * rate)
                assert math.hypot(position - target.pose.position.x, lateral) < (1.0 if mbf else .3)
            # Freeze simulated time as well as input. A steady timer must still stop.
            if '--freeze' not in sys.argv:
                clock.publish(Clock(clock=rclpy.time.Time(seconds=(now - start) * rate + 3.).to_msg()))
            commands.clear()
            deadline = time.monotonic() + 2.
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.05)
            assert commands and commands[-1] == Twist()
            print('stop on missing scans passed')
            return
        while (time.monotonic() - now) * rate < .09:
            rclpy.spin_once(node, timeout_sec=.01)
    raise RuntimeError(f'Navigation timeout, x={position}, commands={len(commands)}')


if __name__ == '__main__':
    main()
