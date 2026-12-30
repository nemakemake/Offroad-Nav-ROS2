"""Paired replay at recorded global map stamps, without ROS publishers."""
import argparse
import csv
from pathlib import Path

import numpy as np
from replay_csf import HALF, SIZE, STEP, connected, make_map, messages, ns, observations


def replay(bag, output):
    stamps = {ns(msg.metadata.update_time) for _, msg, _ in messages(
        bag, {'/mbf_global_costmap': 'nav2_msgs/msg/Costmap'})}
    if not stamps:
        raise ValueError('No global maps')
    models = {k: make_map('easy', 3, adaptive=True, clear_boundary=enabled)
              for k, enabled in [('control3', False), ('supported3', True)]}
    y, x = np.ogrid[:SIZE, :SIZE]
    x, y = (x+.5)*STEP-HALF, (y+.5)*STEP-HALF
    corridor = (x > -.99) & (x < 3.54) & (abs(y+.037) < .77)
    stats = dict(missing_tf=0, repeated_or_zero=0)
    matched = 0
    with output.open('x') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['stamp', 'mode', 'steps', 'reason', 'post', 'connected'])
        for stamp, raw, world, _, base in observations(bag, stats):
            if stamp not in stamps:
                continue
            matched += 1
            t, q = base.translation, base.rotation
            origin = np.array([t.x, t.y, t.z])
            yaw = np.arctan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
            for mode, mapper in models.items():
                mapper.update(world, raw, origin, stamp)
                grid, _ = mapper.mbf_layers(mapper.inflated)
                stop = mapper.stop
                writer.writerow([stamp, mode, stop.steps if stop else 0,
                                 stop.reason if stop else 'skipped',
                                 int((grid[corridor] == 254).sum()),
                                 int(connected(grid, origin[:2], yaw, (2.475002089, -.074998012)))])
    if not matched:
        raise ValueError('No matching scan timestamps')
    return dict(stats, matched=matched, maps=len(stamps))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(replay(args.bag, args.output))
