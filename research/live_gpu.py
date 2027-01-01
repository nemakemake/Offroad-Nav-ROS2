"""Read-only live easy GPU observer. No command or navigation publishers."""
import argparse
from collections import deque
from pathlib import Path
import time

import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from tf2_ros import Buffer, TransformListener, TransformException

from analyze_bag import cloud_xyz, ns
from replay_gpu import generate


def scans(node, idle):
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    pending = deque(maxlen=5)
    node.create_subscription(PointCloud2, '/ouster/points', lambda msg: pending.append(msg), qos_profile_sensor_data)
    last = 0
    deadline = time.monotonic() + idle
    while rclpy.ok() and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.05)
        if not pending:
            continue
        msg = pending[0]
        stamp = ns(msg.header.stamp)
        if stamp <= last:
            pending.popleft()
            continue
        t = Time.from_msg(msg.header.stamp)
        try:
            sensor = buffer.lookup_transform('odom', msg.header.frame_id, t).transform
            base = buffer.lookup_transform('odom', 'base_link', t).transform
        except TransformException:
            continue
        pending.popleft()
        raw = cloud_xyz(msg).astype(np.float32)
        last = stamp
        yield stamp, raw[np.isfinite(raw).all(axis=1)], None, sensor, base
        deadline = time.monotonic() + idle
    listener.unregister()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--idle', type=float, default=60.)
    parser.add_argument('--mbf', action='store_true', help='Feed terrain with paired GPU layers')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    rclpy.init()
    node = rclpy.create_node('offroad_gpu_observer')
    if args.mbf:
        from gpu_costmaps import convert, Costmap
        pubs = [node.create_publisher(Costmap, 'gpu_'+k+'_costmap', 1)
                for k in ('global', 'local')]
    try:
        with (args.out/'maps.csv').open('x', buffering=1) as stream:
            print('ns,x,y,above_0_3,inflated_above_0_3', file=stream)
            count = 0
            for i, (stamp, center, maps) in enumerate(generate(scans(node, args.idle))):
                if args.mbf:
                    for pub, msg in zip(pubs, convert(stamp, center, maps)):
                        pub.publish(msg)
                count += 1
                print(stamp, *center[:2], *(np.count_nonzero(maps[k] > .3)
                      for k in ('csf_gpu', 'csf_inflated')), sep=',', file=stream)
                if i % 50 == 0:
                    np.savez_compressed(args.out/f'{stamp}.npz', center=center, **maps)
            if not count:
                raise RuntimeError('No GPU maps')
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
