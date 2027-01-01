"""Live easy GPU observer with optional MBF costmap output and diagnostic capture."""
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


def scans(node, idle, sync=None):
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
        raw = cloud_xyz(msg).astype(np.float32)
        original = stamp
        if sync is not None:
            aligned = sync.lookup(buffer, stamp, msg.header.frame_id, raw, sensor)
            if aligned is None:
                continue
            stamp, sensor, base = aligned
        pending.popleft()
        last = original
        yield stamp, raw[np.isfinite(raw).all(axis=1)], None, sensor, base
        deadline = time.monotonic() + idle
    listener.unregister()


class Trace:
    """Bounded raw scans, actual input transforms and unquantized output layers."""
    def __init__(self, path, limit):
        self.path = path
        self.path.mkdir()
        self.files = deque(maxlen=limit)

    def __call__(self, stamp, raw, b, rb, r, t, center, maps):
        dest = self.path / f'{stamp}.npz'
        tmp = self.path / 'pending'
        with tmp.open('wb') as stream:
            np.savez(stream, raw=raw, b=b, rb=rb, r=r, t=t, center=center, **maps)
        tmp.replace(dest)
        if len(self.files) == self.files.maxlen:
            self.files.popleft().unlink()
        self.files.append(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--idle', type=float, default=60.)
    parser.add_argument('--mbf', action='store_true', help='Feed terrain with paired GPU layers')
    parser.add_argument('--trace', action='store_true', help='Keep the last 32 GPU inputs and layers')
    parser.add_argument('--native-clock', type=Path, help='Experimental easy non-buffered RTX log')
    args = parser.parse_args()
    sync = None
    if args.native_clock:
        from rtx_sync import NativeSync
        sync = NativeSync(args.native_clock)
    args.out.mkdir(exist_ok=False)
    trace = Trace(args.out/'trace', 32) if args.trace else None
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
            for i, (stamp, center, maps) in enumerate(generate(scans(node, args.idle, sync), trace)):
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
