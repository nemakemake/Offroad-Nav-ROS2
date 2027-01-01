"""Audit the recorded easy detour trial on the common admission grid."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from analyze_bag import messages, ns
from route_guard import Route


def audit(folder):
    stream = (folder/'contacts.jsonl').read_text().splitlines()
    rows = [json.loads(line) for line in stream[1:]]
    counts = Counter(row['kind'] for row in rows)
    print('Contact headers', dict(counts), 'steps', len({r['step'] for r in rows}),
          'last', rows[-1]['step'])
    grid = np.load(folder/'gate.npy')
    plans = []
    positions, commands = [], []
    topics = {'/plan': 'nav_msgs/msg/Path', '/imu/odometry': 'nav_msgs/msg/Odometry',
              '/cmd_vel': 'geometry_msgs/msg/Twist'}
    for topic, msg, _ in messages(folder/'bag', topics):
        if topic == '/plan':
            plans.append(msg.poses)
        elif topic == '/cmd_vel':
            cmd = msg
            commands.append(cmd.linear.x)
        else:
            odom = msg
            p = odom.pose.pose.position
            positions.append((ns(odom.header.stamp)/1e9, p.x, p.y))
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
    # Compare against the actual MoveBase plan, excluding stationary preflight.
    accepted = [float(line.split()[1]) for line in (folder/'drive.log').read_text().splitlines()
                if line.startswith('accepted ')]
    if len(accepted) != 1:
        raise ValueError('Expected exactly one accepted drive')
    track = np.array([row for row in positions if row[0] >= accepted[0]])
    if len(track) < 2 or np.any(np.diff(track[:, 0]) < 0):
        raise ValueError('Missing odometry or clock reset')
    if len(plans) != 5:
        raise ValueError('Expected four candidate plans and a single MoveBase plan')
    print('odom duration, length, max error', track[-1, 0]-accepted[0],
          np.linalg.norm(np.diff(track[:, 1:], axis=0), axis=1).sum(),
          max(route.project(point)[1] for point in track[:, 1:]))
    print('goal distance', np.linalg.norm(track[-1, 1:]-route.starts[-1]-
                                         route.axes[-1]*route.lengths[-1]))
    print('negative, total commands', sum(v < 0 for v in commands), len(commands))
    print('last cmd, odom vx', cmd.linear.x, odom.twist.twist.linear.x)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    audit(parser.parse_args().folder)
