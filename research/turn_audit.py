"""Compare the active MBF plan, TEB predictions and odometry, in odom."""
import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from analyze_bag import messages, TOPICS, ODOM, ns
from route_guard import Route


def xy(pose):
    p = pose.pose.position
    return [p.x, p.y]


def audit(bag, out):
    topics = {k: 'nav_msgs/msg/Path' for k in ('/plan', '/teb_trajectory')}
    topics[ODOM] = TOPICS[ODOM]
    latest = plan = None
    samples, track = [], []
    for topic, msg, t in messages(bag, topics):
        if msg.header.frame_id != 'odom':
            raise ValueError('Expected odom frame')
        if topic == ODOM:
            latest = (t, ns(msg.header.stamp), xy(msg.pose))
            if samples:
                track.append(latest[2])
        elif topic == '/plan':
            plan = Route(msg.poses)
            points = np.array([xy(p) for p in msg.poses])
        elif msg.poses and latest and plan is not None:
            poses = np.array([xy(p) for p in msg.poses])
            if len(poses) < 2 or not 0 <= t-latest[0] <= 100_000_000:
                raise ValueError('Missing pose or stale odometry')
            errors = [plan.project(p)[1] for p in poses]
            samples.append([latest[1], ns(msg.header.stamp), (t-latest[0])/1e6,
                            np.linalg.norm(poses[0]-latest[2]), plan.project(latest[2])[1],
                            errors[0], errors[1], max(errors)])
    if not samples or not track:
        raise ValueError('No paired samples')
    out.mkdir(exist_ok=True, parents=True)
    with (out/'turn.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow('odom_ns teb_ns receive_delta_ms start_offset_m odom_error_m teb0_m teb1_m max_teb_m'.split())
        writer.writerows(samples)
    a = np.array(samples)
    print('pairs, zero stamps, next beyond .19, max beyond .19', len(a),
          sum(a[:, 1] == 0), sum(a[:, 6] > .19), sum(a[:, 7] > .19))
    print('last', a[-1], 'endpoint', plan.project(track[-1]))
    print('p50/p95 receive delta and offset', np.percentile(a[:, 2:4], [50, 95], axis=0))
    fig = Figure(figsize=(10, 4), layout='constrained')
    left, right = fig.subplots(1, 2)
    left.plot(*points.T, label='A*')
    left.plot(*poses.T, 'o--', label='Последний TEB')
    left.plot(*np.array(track).T, label='Одометрия')
    left.set(xlim=(-.2, 2.5), ylim=(-.2, 2.2), xlabel='x, м', ylabel='y, м', aspect='equal')
    right.plot(a[:, 0]*1e-9, a[:, 4]*100, label='Одометрия')
    right.plot(a[:, 0]*1e-9, a[:, 6]*100, label='Следующая поза TEB')
    right.axhline(19, color='firebrick', linestyle='--', label='Порог для робота')
    right.set(xlabel='Время одометрии, с', ylabel='Расстояние до пути A*, см')
    for axis in (left, right):
        axis.grid(alpha=.2)
        axis.legend()
    fig.savefig(out/'turn.png', dpi=150)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    audit(args.bag, args.out)
