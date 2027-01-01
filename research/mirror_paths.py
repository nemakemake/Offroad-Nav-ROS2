"""Measure reflection error of two accepted GetPath results in odom."""
import argparse
import json
from pathlib import Path

import numpy as np


def path(folder):
    result = json.loads((folder/'path.json').read_text())['response']['result']
    if result['outcome'] != 0 or result['path']['header']['frame_id'] != 'odom':
        raise ValueError('Expected successful odom plan')
    return np.array([[pose['pose']['position'][k] for k in ('x', 'y')]
                     for pose in result['path']['poses']])


def resample(points):
    arc = np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    if not np.isfinite(arc).all() or arc[-1] <= 0:
        raise ValueError('Invalid plan')
    return np.column_stack([np.interp(np.linspace(0, arc[-1], 501), arc, col)
                            for col in points.T])


def compare(left, right):
    error = resample(left) - resample(right)*[1., -1.]
    return np.linalg.norm(error, axis=1)


def stop_cells(folder):
    """List cells rejected by Route.clearance using recorded costmap snapshots."""
    from geometry_msgs.msg import PoseStamped
    from rosidl_runtime_py.set_message import set_message_fields
    from route_guard import Route
    from replay_csf import HALF, STEP
    result = json.loads((folder/'path.json').read_text())['response']['result']
    poses = []
    for value in result['path']['poses']:
        pose = PoseStamped()
        set_message_fields(pose, value)
        poses.append(pose)
    route = Route(poses)
    for name in ('global', 'local'):
        prefix = folder/f'stop_mbf_{name}_costmap'
        meta = json.loads(prefix.with_suffix('.json').read_text())
        grid = np.load(prefix.with_suffix('.npy'))
        origin = meta['origin']['position']
        offset = (np.array([origin['x'], origin['y']])+HALF)/STEP
        if not np.allclose(offset, np.rint(offset), atol=1e-4) or abs(meta['resolution']-STEP)>1e-6:
            raise ValueError('Grid alignment')
        x, y = np.rint(offset).astype(int)
        rows, cols = route.rows-y, route.cols-x
        if rows.min()<0 or cols.min()<0 or rows.max()>=grid.shape[0] or cols.max()>=grid.shape[1]:
            raise ValueError('Route outside grid')
        values = grid[rows, cols]
        rejected = values[(values == 254) | ((values != 0) & route.forward)]
        print(name, meta['update_time'], len(rejected), 'range',
              (rejected.min(), rejected.max()) if len(rejected) else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    args = parser.parse_args()
    a, b = path(args.left), path(args.right)
    print('start/end', a[[0,-1]], b[[0,-1]])
    print('reflection error m p50/max', np.percentile(compare(a, b), [50, 100]))
    for folder in (args.left, args.right):
        if (folder/'stop_mbf_global_costmap.npy').exists():
            print(folder.name)
            stop_cells(folder)
