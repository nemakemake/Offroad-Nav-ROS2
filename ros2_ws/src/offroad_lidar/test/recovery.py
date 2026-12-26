"""Inject map failures into Jazzy MBF on an isolated domain, without hardware."""
import argparse
from array import array
import os
from pathlib import Path
import signal
import subprocess
import time

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist, TwistStamped
from mbf_msgs.action import ExePath, GetPath, MoveBase
from nav2_msgs.msg import Costmap
from nav_msgs.msg import Odometry
import rclpy
from rclpy.action import ActionClient
from rclpy.parameter import Parameter
from rclpy.parameter_client import AsyncParameterClient
from rclpy.qos import DurabilityPolicy, QoSProfile
from tf2_ros import TransformBroadcaster
import yaml


def exercise(node, config):
    root = '/mbf_simple_server/'
    move = ActionClient(node, MoveBase, root + 'move_base')
    follow = ActionClient(node, ExePath, root + 'exe_path')
    tf = TransformBroadcaster(node)
    odom = node.create_publisher(Odometry, '/imu/odometry', 5)
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    local, world = [node.create_publisher(Costmap, '/mbf_' + layer + '_costmap', qos)
                    for layer in ('local', 'global')]
    commands = []
    sub = node.create_subscription(TwistStamped, root + 'cmd_vel',
                                   lambda msg: commands.append(msg.twist), 20)
    x = 0.

    def tick():
        pose = TransformStamped()
        pose.header.stamp = node.get_clock().now().to_msg()
        pose.header.frame_id = 'odom'
        pose.child_frame_id = 'base_link'
        pose.transform.translation.x = x
        pose.transform.rotation.w = 1.
        tf.sendTransform(pose)
        msg = Odometry(header=pose.header, child_frame_id='base_link')
        msg.pose.pose.position.x = x
        msg.pose.pose.orientation.w = 1.
        odom.publish(msg)

    node.create_timer(.02, tick)

    def wait(predicate, seconds=8.):
        deadline = time.monotonic() + seconds
        while not predicate():
            assert time.monotonic() < deadline, 'MBF fixture timeout'
            rclpy.spin_once(node, timeout_sec=.02)

    def settle():
        end = time.monotonic() + .15
        wait(lambda: time.monotonic() >= end)

    def publish(pub, wall=False):
        grid = Costmap()
        grid.header.frame_id = 'odom'
        grid.header.stamp = node.get_clock().now().to_msg()
        m = grid.metadata
        m.size_x = m.size_y = 200
        m.resolution = .15
        m.origin.position.x = m.origin.position.y = -15.
        m.origin.orientation.w = 1.
        grid.data = array('B', [0]) * 40000
        if wall:
            for row in range(200):
                grid.data[row * 200 + 108] = 254
        pub.publish(grid)

    wait(lambda: all([move.server_is_ready(), follow.server_is_ready(),
                      local.get_subscription_count(), world.get_subscription_count(),
                      sub.get_publisher_count()]))
    settle()
    route = ExePath.Goal()
    route.path.header.frame_id = 'odom'
    for i in range(41):
        p = PoseStamped()
        p.header.frame_id = 'odom'
        p.pose.orientation.w = 1.
        p.pose.position.x = i / 10.
        route.path.poses.append(p)
    goal = MoveBase.Goal(target_pose=route.path.poses[-1])

    params = AsyncParameterClient(node, '/mbf_simple_server')

    def change(name, value):
        future = params.set_parameters([Parameter(name, value=value)])
        wait(future.done)
        assert future.result().results[0].successful

    def run(label, client, request, expected, release=False):
        nonlocal x
        commands.clear()
        feedback = []
        sent = client.send_goal_async(request, feedback_callback=lambda f: feedback.append(f.feedback.outcome))
        wait(sent.done)
        assert sent.result().accepted
        result = sent.result().get_result_async()
        if release:
            wait(lambda: ExePath.Result.NO_VALID_CMD in feedback or result.done())
            assert not result.done() and all(v == Twist() for v in commands)
            publish(local)
        if expected == ExePath.Result.CANCELED:
            wait(lambda: ExePath.Result.NO_VALID_CMD in feedback or result.done())
            assert not result.done()
            cancel = sent.result().cancel_goal_async()
            wait(cancel.done)
            assert cancel.result().goals_canceling
        if expected == 0:
            wait(lambda: any(v.linear.x > 0 for v in commands) or result.done())
            assert not result.done(), result.result()
            # Inject arrival after a valid velocity, independent of plant dynamics.
            x = 4.
        wait(result.done)
        settle()
        reply = result.result()
        print(label, reply.status, reply.result.outcome, reply.result.message,
              'feedback', feedback, 'commands', len(commands), flush=True)
        assert reply.result.outcome == expected
        if expected == ExePath.Result.OSCILLATION:
            assert reply.status == GoalStatus.STATUS_ABORTED and commands[-1] == Twist()
            assert any(v.linear.x > 0 for v in commands)
        elif expected == ExePath.Result.CANCELED:
            assert reply.status == GoalStatus.STATUS_CANCELED and commands
            assert all(v == Twist() for v in commands)
        elif expected:
            assert reply.status == GoalStatus.STATUS_ABORTED and all(v == Twist() for v in commands)
        else:
            assert reply.status == GoalStatus.STATUS_SUCCEEDED and commands[-1] == Twist()
        if expected in (ExePath.Result.NO_VALID_CMD, ExePath.Result.MAP_ERROR):
            assert len(commands) == 1 + config['controller_max_retries']
            assert feedback and set(feedback) == {expected}

    publish(world, True)
    settle()
    run('blocked global plan', move, goal, GetPath.Result.NO_PATH_FOUND)
    run('missing local map', follow, route, ExePath.Result.MAP_ERROR)
    publish(world)
    publish(local, True)
    settle()
    run('persistent local wall', follow, route, ExePath.Result.NO_VALID_CMD)
    run('MoveBase local failure', move, goal, ExePath.Result.NO_VALID_CMD)
    run('cancel during retry', follow, route, ExePath.Result.CANCELED)
    change('controller_patience', .15)
    run('short controller patience', follow, route, ExePath.Result.PAT_EXCEEDED)
    change('controller_patience', config['controller_patience'])
    run('temporary local wall', follow, route, 0, release=True)
    x = 0.
    settle()
    change('oscillation_timeout', .5)
    run('stationary odometry', follow, route, ExePath.Result.OSCILLATION)
    change('oscillation_timeout', config['oscillation_timeout'])
    run('next MoveBase goal', move, goal, 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain', required=True, type=int)
    args = parser.parse_args()
    os.environ.update(ROS_DOMAIN_ID=str(args.domain), ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST')
    path = Path(get_package_share_directory('offroad_lidar')) / 'config/mbf.yaml'
    executable = Path(get_package_prefix('mbf_simple_nav')) / 'lib/mbf_simple_nav/mbf_simple_nav_node'
    rclpy.init()
    node = rclpy.create_node('recovery_fixture')
    proc = subprocess.Popen([executable, '--ros-args', '--params-file', path])
    try:
        exercise(node, yaml.safe_load(path.read_text())['mbf_simple_server']['ros__parameters'])
        assert proc.poll() is None
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5.)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        node.destroy_node()
        rclpy.shutdown()
