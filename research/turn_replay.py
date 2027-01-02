"""Offline q123 sensitivity study, fixed measured states, no motion commands."""
import argparse
import io
import json
from pathlib import Path
import subprocess

import numpy as np
from analyze_bag import messages, TOPICS, ODOM
from route_guard import Route


def pose(p):
    q = p.orientation
    return (p.position.x, p.position.y, q.x, q.y, q.z, q.w)


def capture(folder, *, match_xy=False):
    history = []
    topics = {k: 'nav_msgs/msg/Path' for k in ('/plan', '/teb_trajectory')}
    topics[ODOM] = TOPICS[ODOM]
    latest = plan = None
    samples, recorded = [], []
    for topic, msg, t in messages(folder/'bag', topics):
        if msg.header.frame_id != 'odom':
            raise ValueError('Expected odom')
        if topic == ODOM:
            latest = t, msg.twist.twist
            if match_xy:
                history.append((t, pose(msg.pose.pose)[:2], latest[1]))
                history = history[-16:]
        elif topic == '/plan':
            if samples:
                raise ValueError('Expected one active plan')
            plan = msg.poses
        elif msg.poses:
            if not latest or not plan or not 0 <= t-latest[0] <= 100_000_000:
                raise ValueError('Missing plan or fresh odometry')
            v = latest[1]
            if match_xy:
                # A/B diagnostic only. Never search by agreement with recorded commands.
                xy = pose(msg.poses[0].pose)[:2]
                candidates = (item for item in reversed(history) if 0 <= t-item[0] <= 100_000_000)
                v = min(candidates, key=lambda item: np.linalg.norm(np.subtract(item[1], xy)))[2]
            samples.append((*pose(msg.poses[0].pose), v.linear.x, v.linear.y, v.angular.z))
            recorded.append(np.array([pose(p.pose)[:2] for p in msg.poses]))
    meta = json.loads((folder/'path.json').read_text())['mbf_local_costmap']['metadata']
    grid = np.load(folder/'mbf_local_costmap.npy')
    if not samples or grid.shape != (meta['size_y'], meta['size_x']):
        raise ValueError('Missing trajectory or inconsistent grid')
    origin = meta['origin']['position']
    stream = io.StringIO()
    print(len(plan), meta['size_x'], meta['size_y'], meta['resolution'],
          origin['x'], origin['y'], len(samples), file=stream)
    np.savetxt(stream, grid, fmt='%d')
    np.savetxt(stream, [pose(p.pose) for p in plan])
    np.savetxt(stream, samples)
    return Route(plan), recorded, stream.getvalue()


def report(route, paths, reference):
    deviations = [[route.project(p)[1] for p in path] for path in paths]
    second = np.array([a[1] for a in deviations])
    peaks = np.array([max(a) for a in deviations])
    diff = [np.linalg.norm(a[1]-b[1]) for a, b in zip(paths, reference, strict=True)]
    return len(paths), sum(second > .19), sum(peaks > .19), max(second), max(peaks), np.median(diff)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('binary', type=Path)
    parser.add_argument('weights', nargs='+', type=float)
    parser.add_argument('--lookahead', type=float, default=2., help="max_global_plan_lookahead_dist")
    parser.add_argument('--dt', type=float, default=0., help='Ideal drive control period, seconds')
    parser.add_argument("--sep", type=float, default=.1, help="global_plan_viapoint_sep")
    args = parser.parse_args()
    route, recorded, data = capture(args.folder)
    if args.dt:
        print('weight frames max_actual final_goal_distance reverse')
    else:
        print('weight frames next_out any_out max_next max_any median_next_shift reverse')
        print('recorded', *report(route, recorded, recorded), '-')
    for weight in args.weights:
        result = subprocess.run([args.binary, str(weight), str(args.dt), str(args.lookahead), str(args.sep)], text=True, input=data,
                                stdout=subprocess.PIPE, check=True)
        rows = [np.fromstring(line, sep=' ') for line in result.stdout.splitlines()]
        paths = [row[2:].reshape(-1, 2) for row in rows]
        reverse = sum(row[0] < 0 for row in rows)
        if args.dt:
            end = route.starts[-1]+route.axes[-1]*route.lengths[-1]
            print(weight, len(paths), max(route.project(p[0])[1] for p in paths),
                  np.linalg.norm(paths[-1][0]-end), reverse, flush=True)
        else:
            print(weight, *report(route, paths, recorded), reverse, flush=True)
