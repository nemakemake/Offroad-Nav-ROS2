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
    if route:
        client = ActionClient(node, NavigateThroughPoses, 'navigate_through_poses')
    elif obstacle:
        client = ActionClient(node, ComputePathToPose, 'compute_path_to_pose')
    else:
        client = ActionClient(node, NavigateToPose, 'navigate_to_pose')
    commands = []
    node.create_subscription(Twist, '/cmd_vel', commands.append, 10)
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
        wall = np.array([[wall_x, y, .5 - .48874] for y in np.arange(-.65, .66, .05)])
        points = np.vstack((points, wall))
    waypoint_gap = math.inf
    if route:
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
    target.pose.position.x = 6. if detour else (4. if obstacle or route else 2.)
    target.pose.orientation.w = 1.
    request = result = None
    frozen_once = False
    start = previous = time.monotonic()
    while time.monotonic() - start < 45:
        now = time.monotonic()
        if commands:
            dt = now - previous
            turn = commands[-1].angular.z * dt
            travel = commands[-1].linear.x * dt
            position += travel * math.cos(yaw + turn / 2)
            lateral += travel * math.sin(yaw + turn / 2)
            distance += abs(travel)
            yaw += turn
        c, s = math.cos(yaw), math.sin(yaw)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        if detour:
            local = (wall - [position, lateral, 0.]) @ rotation
            gaps = np.maximum(np.abs(local[:, :2]) - [.95, .6], 0.)
            clearance = min(clearance, np.linalg.norm(gaps, axis=1).min())
            assert clearance > 0, 'Footprint intersects wall'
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
            start += time.monotonic() - now
            now = time.monotonic()
        previous = now
        stamp = rclpy.time.Time(seconds=now - start + 1.).to_msg()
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
        if request is None and client.server_is_ready() and now - start > 6:
            request = client.send_goal_async(goal)
        if request and request.done() and result is None:
            handle = request.result()
            assert handle.accepted
            result = handle.get_result_async()
        if result and result.done():
            print('status', result.result().status, 'position', position, 'commands', len(commands))
            assert result.result().status == 4
            if route:
                print('minimum distance to waypoint', waypoint_gap)
                assert waypoint_gap < .7
            if obstacle:
                poses = result.result().result.path.poses
                crossing = [abs(p.pose.position.y) for p in poses if abs(p.pose.position.x - 2.) < .15]
                print('lateral deviation at wall', min(crossing))
                assert min(crossing) > 1.2
            else:
                print('lateral', lateral, 'length', distance, 'clearance', clearance,
                      'elapsed', now - start - 6)
                assert math.hypot(position - target.pose.position.x, lateral) < .3
            # Freeze simulated time as well as input. A steady timer must still stop.
            if '--freeze' not in sys.argv:
                clock.publish(Clock(clock=rclpy.time.Time(seconds=now - start + 3.).to_msg()))
            commands.clear()
            deadline = time.monotonic() + 2.
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.05)
            assert commands and commands[-1] == Twist()
            print('stop on missing scans passed')
            return
        while time.monotonic() - now < .09:
            rclpy.spin_once(node, timeout_sec=.01)
    raise RuntimeError(f'Navigation timeout, x={position}, commands={len(commands)}')


if __name__ == '__main__':
    main()
