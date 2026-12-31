"""Audit the recorded easy detour trial on the common admission grid."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from analyze_bag import messages
from route_guard import Route


def audit(folder):
    stream = (folder/'contacts.jsonl').read_text().splitlines()
    rows = [json.loads(line) for line in stream[1:]]
    counts = Counter(row['kind'] for row in rows)
    print('Contact headers', dict(counts), 'steps', len({r['step'] for r in rows}),
          'last', rows[-1]['step'])
    grid = np.load(folder/'gate.npy')
    plans = []
    topics = {'/plan': 'nav_msgs/msg/Path', '/imu/odometry': 'nav_msgs/msg/Odometry',
              '/cmd_vel': 'geometry_msgs/msg/Twist'}
    for topic, msg, _ in messages(folder/'bag', topics):
        if topic == '/plan':
            plans.append(msg.poses)
        elif topic == '/cmd_vel':
            cmd = msg
        else:
            odom = msg
    for poses in plans:
        route = Route(poses)
        costs = grid[route.mask]
        print('plan', round(route.length, 3), 'blocked', int((costs == 254).sum()),
              'unknown ahead', int((costs[route.forward] == 255).sum()))
    with (folder/'monitor.csv').open() as stream:
        samples = list(csv.DictReader(stream))
    xy = np.array([[float(r[k]) for k in ('x', 'y')] for r in samples])
    for poses in plans[-2:]:
        route = Route(poses)
        print('progress, error', route.project(xy[-1]))
    print('net displacement', np.linalg.norm(xy[-1]-xy[0]))
    print('last cmd, odom vx', cmd.linear.x, odom.twist.twist.linear.x)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    audit(parser.parse_args().folder)
