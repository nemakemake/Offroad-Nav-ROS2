"""Offline check of the short easy trial with identity goal orientation."""
import argparse
import csv
import json
import math
from pathlib import Path

from analyze_bag import messages, ns


def check(folder):
    move = json.loads((folder/'move.json').read_text())
    target = json.loads((folder/'path.json').read_text())['request']['target_pose']
    goal = target['pose']['position']
    if target['pose']['orientation'] != dict(x=0., y=0., z=0., w=1.):
        raise ValueError('Expected zero goal yaw')
    with (folder/'monitor.csv').open() as stream:
        end = float(list(csv.DictReader(stream))[-1]['clock'])
    topics = {'/imu/odometry': 'nav_msgs/msg/Odometry', '/cmd_vel': 'geometry_msgs/msg/Twist'}
    states = []
    cmd = None
    for topic, msg, _ in messages(folder/'bag', topics):
        if topic == '/cmd_vel':
            cmd = msg
            continue
        if msg.header.frame_id != target['header']['frame_id']:
            raise ValueError('Goal and odometry frames differ')
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        v = msg.twist.twist
        stamp = ns(msg.header.stamp)*1e-9
        if states and stamp < states[-1][0]:
            raise ValueError('Clock reset')
        yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y + q.z*q.z))
        states.append((stamp, math.hypot(p.x-goal['x'], p.y-goal['y']), abs(yaw),
                       abs(v.linear.x), abs(v.linear.y), abs(v.angular.z)))
    stamp, distance, yaw, *_ = states[-1]
    tail = [s for s in states if stamp-s[0] <= 1.]
    stopped = (stamp-tail[0][0] >= .95 and
               all(b[0]-a[0] < .1 for a, b in zip(tail, tail[1:])) and
               all(x <= .1 for s in tail for x in s[3:]))
    zero = cmd is not None and cmd.linear.x == cmd.linear.y == cmd.angular.z == 0
    passed = (move['status'] == 4 and move['result']['outcome'] == 0 and
              distance < 1 and yaw < 1 and stopped and zero and stamp-end >= 2)
    return dict(trial=folder.name, passed=passed, distance_m=distance, yaw_rad=yaw,
                post_s=stamp-end, stopped=stopped, zero_command=zero)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='+')
    results = [check(path) for path in parser.parse_args().folder]
    print(json.dumps(results, indent=2))
    raise SystemExit(0 if all(r['passed'] for r in results) else 1)
