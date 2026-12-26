"""Read-only ROS 2 checks. Never creates a velocity publisher."""
import argparse
import json
import os
from pathlib import Path
import time

import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2, Imu
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformListener


def check(node, timeout):
    tf = Buffer()
    listener = TransformListener(tf, node)
    clocks = []
    scans = []
    flags = dict.fromkeys(['clock', 'odometry', 'imu', 'points', 'tf', 'cmd_subscriber'], False)

    def clock(msg):
        stamp = Time.from_msg(msg.clock).nanoseconds
        if clocks and stamp > clocks[-1]:
            flags['clock'] = True
        clocks[:] = [stamp]

    def odom(msg):
        flags['odometry'] = msg.header.frame_id == 'odom' and msg.child_frame_id == 'base_link'

    def imu(msg):
        flags['imu'] = msg.header.frame_id == 'os_imu'

    def cloud(msg):
        if msg.header.frame_id != 'os_sensor' or not msg.width * msg.height:
            return
        if not {'x', 'y', 'z'} <= {field.name for field in msg.fields}:
            return
        import numpy as np
        xyz = point_cloud2.read_points_numpy(msg, field_names=['x', 'y', 'z'], skip_nans=True)
        stamp = Time.from_msg(msg.header.stamp)
        if stamp.nanoseconds and (np.isfinite(xyz).all(axis=1) & (xyz != 0).any(axis=1)).sum() >= 100:
            if scans and stamp.nanoseconds > scans[-1].nanoseconds:
                flags['points'] = True
            scans.append(stamp)
            del scans[:-10]

    for kind, topic, callback in [(Clock, '/clock', clock), (Odometry, '/imu/odometry', odom),
                                  (Imu, '/ouster/imu', imu), (PointCloud2, '/ouster/points', cloud)]:
        node.create_subscription(kind, topic, callback, qos_profile_sensor_data)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.1)
        flags['cmd_subscriber'] = any(i.topic_type == 'geometry_msgs/msg/Twist'
                                      for i in node.get_subscriptions_info_by_topic('/cmd_vel'))
        flags['tf'] = any(clocks and 0 <= clocks[-1] - t.nanoseconds < 1_000_000_000
                          and tf.can_transform('odom', 'os_sensor', t)
                          and tf.can_transform('odom', 'base_link', t) for t in scans)
        if all(flags.values()):
            break
    return flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timeout', type=float, default=60.)
    parser.add_argument('--output', type=Path, default=Path('.isaac51/check.json'))
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node('offroad_isaac_check')
    try:
        flags = check(node, args.timeout)
        report = dict(domain=os.getenv('ROS_DOMAIN_ID'), checks=flags, passed=all(flags.values()))
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))
        return 0 if report['passed'] else 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
