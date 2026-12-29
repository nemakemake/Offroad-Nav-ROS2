"""Probe the actual MBF GetPath plugin in a dedicated local simulation domain."""
from array import array
from contextlib import contextmanager
import os
import signal
import subprocess
import time

import numpy as np
import rclpy
from mbf_msgs.action import GetPath
from nav2_msgs.msg import Costmap
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile
from replay_csf import HALF, SIZE, STEP, cell, make_map


def request(node, client, publisher, costs, *, start=None, target=(2.51, .01)):
    grid = Costmap()
    grid.header.frame_id = 'odom'
    m = grid.metadata
    m.size_x = m.size_y = SIZE
    m.origin.position.x = m.origin.position.y = -HALF
    m.origin.orientation.w = 1.
    m.resolution = STEP
    grid.data = array('B', costs.tobytes())
    until = time.monotonic() + 10
    while not publisher.get_subscription_count():
        if time.monotonic() > until:
            raise TimeoutError('global costmap subscriber')
        rclpy.spin_once(node, timeout_sec=.1)
    publisher.publish(grid)
    until = time.monotonic() + .25
    while time.monotonic() < until:
        rclpy.spin_once(node, timeout_sec=.05)
    goal = GetPath.Goal()
    goal.use_start_pose = True
    for pose in (goal.start_pose, goal.target_pose):
        pose.header.frame_id = 'odom'
        pose.pose.orientation.w = 1.
    if start is not None:
        goal.start_pose.pose = start
    goal.target_pose.pose.position.x, goal.target_pose.pose.position.y = target
    future = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, future, timeout_sec=8)
    result = future.result().get_result_async()
    rclpy.spin_until_future_complete(node, result, timeout_sec=8)
    return result.result().result


@contextmanager
def planner():
    if os.getenv('ROS_AUTOMATIC_DISCOVERY_RANGE') != 'LOCALHOST' or not os.getenv('ROS_DOMAIN_ID'):
        raise RuntimeError('Use an isolated local domain')
    rclpy.init()
    node = rclpy.create_node('easy_plan_probe')
    pub = node.create_publisher(Costmap, '/mbf_global_costmap',
                                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    client = ActionClient(node, GetPath, '/mbf_simple_server/get_path')
    launch = subprocess.Popen(['ros2', 'launch', 'offroad_lidar', 'lidar.launch.py',
                               'scene:=easy', 'backend:=mbf', 'rviz:=false', 'use_sim_time:=false'],
                              start_new_session=True)
    try:
        if not client.wait_for_server(timeout_sec=15):
            raise TimeoutError('MBF')
        yield node, client, pub
    finally:
        launch.send_signal(signal.SIGINT)
        launch.wait(timeout=15)
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    from easy_rays import scan
    raw, xyz = scan()
    print('CPU hits', len(raw), flush=True)
    with planner() as (node, client, pub):
        for count in (0, 1):
            outcomes = []
            for case in ('clean', 'neighbor', 'blocked_goal', 'blocked', 'short'):
                mapper = make_map('easy', count)
                a, b = raw, xyz
                if case == 'short':
                    # Inject one sub-range point near the mount, never a scene obstacle.
                    a = np.vstack([raw, [.001, 0, 0]])
                    b = np.vstack([xyz, [1.0998, -.0006, .39085]])
                mapper.update(b, a, np.zeros(3), 1)
                costs, _ = mapper.mbf_layers(mapper.inflated)
                if case == 'neighbor':
                    costs[333, 350] = 254
                if case == 'blocked_goal':
                    costs[334, 350] = 254
                if case == 'blocked':
                    costs[:, 345] = 254
                result = request(node, client, pub, costs)
                print('PROBE', count, case, result.outcome, len(result.path.poses), result.message, flush=True)
                outcomes.append(result.outcome)
                if result.outcome == 0:
                    assert result.path.poses
                    for pose in result.path.poses:
                        pt = pose.pose.position
                        assert costs[cell((pt.x, pt.y))] != 254
            assert outcomes == [0, 0, GetPath.Result.NO_PATH_FOUND, GetPath.Result.NO_PATH_FOUND, 0], outcomes


if __name__ == '__main__':
    main()
