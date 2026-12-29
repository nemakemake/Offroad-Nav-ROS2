"""Offline GetPath comparison for the compact 95930c5 archive. No motion goals."""
import argparse
import csv
import io
import json
import math
import zipfile

import numpy as np
from geometry_msgs.msg import Pose
from rosidl_runtime_py.set_message import set_message_fields

from check_easy_plan import planner, request
from csf import inflate, mbf_costs
from replay_csf import HALF, SIZE, STEP

ROOT = 'offroad_diagnostics_95930c5/'


def swept(poses):
    """Sample padded footprint against cell squares on four separating axes."""
    points = []
    for pose in poses:
        p, q = pose.pose.position, pose.pose.orientation
        yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y + q.z*q.z))
        points.append(np.array([p.x, p.y, yaw]))
    mask = np.zeros((SIZE, SIZE), bool)
    for a, b in zip(points, points[1:] + points[-1:]):
        delta = b-a
        delta[2] = math.remainder(delta[2], 2*math.pi)
        n = max(1, math.ceil(max(math.hypot(*delta[:2])/.02, abs(delta[2])/.01745)))
        for x, y, yaw in a + np.arange(n)[:, None]*delta/n:
            c, s = math.cos(yaw), math.sin(yaw)
            i, j = int((x+HALF)/STEP), int((y+HALF)/STEP)
            yy, xx = np.ogrid[max(j-10, 0):min(j+11, SIZE), max(i-10, 0):min(i+11, SIZE)]
            u, v = (xx+.5)*STEP-HALF-x, (yy+.5)*STEP-HALF-y
            pad = STEP/2*(abs(c)+abs(s))
            mask[yy, xx] |= ((abs(u*c+v*s) <= .96+pad) & (abs(v*c-u*s) <= .61+pad)
                             & (abs(u) <= .96*abs(c)+.61*abs(s)+STEP/2)
                             & (abs(v) <= .96*abs(s)+.61*abs(c)+STEP/2))
    return mask


def layers(data, passes):
    meta = json.loads(str(data['meta']))
    raw = data['residual'] + meta['offset']
    return mbf_costs(inflate(raw, dict(meta['options'], iterations=passes)), meta['thresholds'])


def audit(z, server):
    files = {r['run']: r['response_files'] for r in json.loads(z.read(ROOT+'manifest.json'))['runs']}
    for ref in csv.DictReader(io.StringIO(z.read(ROOT+'benchmarks/comparison.csv').decode())):
        run, it = ref['run'], ref['iterations']
        key = f'{run}-{it}'
        with np.load(io.BytesIO(z.read(ROOT+'maps/'+key+'.npz'))) as data:
            raw = data['pre']
            target = json.loads(str(data['meta']))['goal']
            start = Pose()
            req = json.loads(z.read(ROOT+files[run][it]))['request']
            set_message_fields(start, req['start_pose']['pose'])
            for passes in (5, 1):
                grid = layers(data, passes)
                if passes == 5:
                    np.testing.assert_array_equal(grid, data['post'])
                result = request(*server, grid, start=start, target=target)
                row = dict(run=run, iterations=it, passes=passes, outcome=result.outcome,
                           blocked=int((grid == 254).sum()), poses=len(result.path.poses),
                           raw_hits=None, expanded_hits=None, unknown=None)
                if result.path.poses:
                    mask = swept(result.path.poses)
                    row.update(raw_hits=int((raw[mask] == 254).sum()),
                               expanded_hits=int((grid[mask] == 254).sum()),
                               unknown=int((raw[mask] == 255).sum()))
                if passes == 5 and (result.outcome != int(ref['GetPath']) or
                                    (result.path.poses and row['expanded_hits'] != int(ref['global_hits']))):
                    raise ValueError(f'Baseline differs for {key}: {row}')
                yield row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('output')
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as z, planner() as server, open(args.output, 'w') as f:
        for index, row in enumerate(audit(z, server)):
            if not index:
                writer = csv.DictWriter(f, fieldnames=row, lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()
