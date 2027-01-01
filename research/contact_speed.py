"""Estimate tangential speed relative to static terrain at loaded PhysX contacts."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from wheel_probe import WHEELS


def tangent(prev, now, dt, point, normal):
    # Reconstruct the previous location of the same material point.
    rotation = Rotation.from_quat(prev[3:]) * Rotation.from_quat(now[3:]).inv()
    old = prev[:3] + rotation.apply(point - now[:3])
    velocity = (point - old) / dt
    unit = normal / np.linalg.norm(normal)
    return velocity - unit * (velocity @ unit)


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def analyze(folder, steps=None):
    samples = {r['frame']+1: r for r in rows(folder/'wheels.jsonl')}
    names = [name.replace('_joint', '_link') for name in WHEELS]
    if not samples or list(samples) != list(range(1, len(samples)+1)):
        raise ValueError('Missing wheel frames')
    if any(r['joints'] != WHEELS for r in samples.values()):
        raise ValueError('Wheel order changed')
    command = np.array([r['command'] for r in samples.values()])
    target = np.array([r['target'] for r in samples.values()])
    print('max command-target error rad/s', np.max(abs(command-target)))
    window = None
    if steps is not None:
        moving = np.flatnonzero(command.any(axis=1))
        if steps < 1 or not moving.size or moving[0]+steps > len(command):
            raise ValueError('Insufficient frames for matched window')
        window = range(int(moving[0])+1, int(moving[0])+1+steps)
        print('matched steps', window.start, window.stop-1, 'median angular input',
              np.median([samples[k]['angular_after_gain'] for k in window]))
    speeds = {}
    collisions = 0
    for hit in rows(folder/'contacts.jsonl'):
        k = hit['step']
        if hit.get('kind') == 'collision':
            collisions += 1
        if window is not None and k not in window:
            continue
        if hit.get('kind') != 'support' or k not in samples or k-1 not in samples:
            continue
        i = names.index(next(a.split('/')[-1] for a in hit['actors'] if a.endswith('_wheel_link')))
        a, b = samples[k-1], samples[k]
        dt = b['time'] - a['time']
        if dt <= 0:
            raise ValueError('Clock reset')
        for p, n, impulse in hit['points']:
            weight = abs(np.dot(impulse, n))
            if weight > 0:
                v = tangent(np.array(a['poses'][i]), np.array(b['poses'][i]), dt,
                            np.array(p), np.array(n))
                speeds.setdefault((k, i), []).append((np.linalg.norm(v), weight))
    print(folder.name, 'frames', len(samples), 'collision events', collisions)
    for i, name in enumerate(names):
        groups = [[], []]
        for (k, j), values in speeds.items():
            if i == j:
                v, w = np.array(values).T
                groups[int(any(samples[k]['command']))].append(np.average(v, weights=w))
        for mode, group in zip(('zero', 'command'), groups):
            if group:
                print(name, mode, len(group), 'p50/p95 m/s', np.percentile(group, [50, 95]))
    if not speeds:
        raise ValueError('No loaded contacts')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--steps', type=int, help='Frames starting with first nonzero wheel command')
    args = parser.parse_args()
    analyze(args.folder, args.steps)
