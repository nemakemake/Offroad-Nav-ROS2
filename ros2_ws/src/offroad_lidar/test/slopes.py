"""Measure CSF residuals on a noisy ramp with a blind spot and a separate wall."""
import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csf import ClothMap

CONFIG = (Path(__file__).resolve().parents[4] /
          'nav_stack/src/Barakuda/barakuda_bringup/config/lidarsimtuned')


def scan(grade, wall=False, seed=42):
    x, y = np.meshgrid(np.arange(-4., 4., .1), np.arange(-4., 4., .1))
    seen = (x - 1.)**2 + y**2 > .7**2
    x, y = x[seen], y[seen]
    points = np.column_stack((x, y, -.49 + grade*x + np.random.default_rng(seed).normal(0., .01, len(x))))
    if wall:
        ys = np.arange(-.65, .66, .05)
        ridge = np.column_stack((np.full_like(ys, 2.), ys, np.full_like(ys, .01 + grade*2)))
        points = np.vstack((points, ridge))
    return points


def evaluate(scene, steps, grade, wall, width=0., seed=42, passes=0):
    mapper = ClothMap(CONFIG / f'emc_plugin_config_{scene}.yaml', 668, .15, iterations=steps, local_passes=passes)
    mapper.enable_window(CONFIG / 'emc_core_param.yaml')
    mapper.use_global_radius(CONFIG / 'costmap_global.yaml')
    points = scan(grade, wall, seed)
    if width:
        mask = (np.abs(points[:, 0] - 2.) < width / 2) & (np.abs(points[:, 1]) < .66)
        points[mask, 2] += .5
    start = time.perf_counter()
    _, valid = mapper.update(points, points, np.zeros(3))
    expanded, local = mapper.mbf_layers(mapper.inflated)
    elapsed = time.perf_counter() - start
    assert valid and expanded[334, 340] == 255
    return (np.count_nonzero(local < 255), np.count_nonzero(local == 254),
            np.count_nonzero(expanded == 254), local[100, 113], expanded[334, 347], round(elapsed * 1000, 3))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--widths', action='store_true')
    parser.add_argument('--mbf-local-passes', type=int, default=0, choices=(0, 1, 2))
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    if args.widths:
        writer.writerow(['scene', 'override', 'grade_percent', 'width_m', 'seed', 'observed',
                         'local_lethal', 'global_lethal', 'local_center', 'global_center', 'ms'])
        for scene, steps in [('easy', 0), ('easy', 500), ('medium', 500), ('hard', 0)]:
            for grade in (0, 10, -10):
                for width in (.15, .45, .9, 1.8):
                    for seed in (42, 43, 44):
                        writer.writerow([scene, steps, grade, width, seed,
                                         *evaluate(scene, steps, grade / 100., False, width, seed, args.mbf_local_passes)])
        sys.exit(0)
    writer.writerow(['scene', 'override', 'grade_percent', 'wall', 'observed', 'local_lethal',
                     'global_lethal', 'wall_center_cost', 'global_center', 'ms'])
    for scene in ('easy', 'medium', 'hard'):
        for steps in (0, 150, 200, 250, 500):
            for grade in (0, 5, -5, 10, -10, 15, -15):
                for wall in (False, True):
                    writer.writerow([scene, steps, grade, int(wall),
                                     *evaluate(scene, steps, grade / 100., wall, passes=args.mbf_local_passes)])
