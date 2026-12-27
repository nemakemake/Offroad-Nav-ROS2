"""Paired CPU benchmark. Run from the checkout with Jazzy overlay sourced."""
import csv
from itertools import product
from pathlib import Path
import sys
import numpy as np

src = Path(__file__).resolve().parents[1] / 'ros2_ws/src/offroad_lidar'
sys.path[:0] = [str(src), str(src / 'test')]
from slopes import CONFIG, ClothMap, scan

variants = {
    'yaml': {},
    'batch': dict(batch_sparse=True),
    'sparse_control': dict(iterations=500, fill_gaps=True),
    'tuned': dict(iterations=500, fill_gaps=True, gap_iterations=1, batch_sparse=True,
                  inflate_unknown=True, local_passes=2, thresholds=(.10, .14, .15),
                  inflation_threshold=.15),
}


def run():
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('scene grade seed packet height variant valid local global lethal'.split())
    for scene, grade, seed in product(('easy', 'medium', 'hard'), (-.1, 0., .1), range(42, 47)):
        ground = np.random.default_rng(seed).permutation(scan(grade, seed=seed))
        for count, height in product((50, 99, 100, 600, 3000), (0., .1, .15, .2, .5)):
            wall = np.array([[2., y, -.49 + grade*2 + height] for y in np.arange(-.6, .61, .1)])
            packets = 2 if count < 100 else 1
            cloud = np.vstack((ground[:count*packets-len(wall)], wall))
            for name, opts in variants.items():
                mapper = ClothMap(CONFIG / f'emc_plugin_config_{scene}.yaml', 200, .15, **opts)
                mapper.use_global_radius(CONFIG / 'costmap_global.yaml')
                for i in range(packets):
                    p = cloud[i::packets]
                    _, valid = mapper.update(p, p - [0., 0., 1.], np.zeros(3), i*100_000_000)
                expanded, local = mapper.mbf_layers(mapper.inflated)
                writer.writerow([scene, grade, seed, count, height, name, int(valid),
                                 local[100, 113], expanded[100, 113], (local == 254).sum()])


if __name__ == '__main__':
    run()
