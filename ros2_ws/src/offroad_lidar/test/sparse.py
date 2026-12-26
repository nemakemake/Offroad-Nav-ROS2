"""Measure CSF packet admission, ground false positives and low wall costs."""
import csv
from pathlib import Path
import sys
import numpy as np

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slopes import CONFIG, ClothMap, scan


def measure(scene, grade, count, height, tuned):
    options = dict(gap_iterations=1, batch_sparse=True, inflate_unknown=True, local_passes=2, thresholds=(.10, .14, .15),
                   inflation_threshold=.15) if tuned else {}
    mapper = ClothMap(CONFIG / f'emc_plugin_config_{scene}.yaml', 200, .15,
                      iterations=500, fill_gaps=True, **options)
    mapper.use_global_radius(CONFIG / "costmap_global.yaml")
    ground = np.random.default_rng(42).permutation(scan(grade))
    wall = np.array([[2., y, -.49 + grade*2 + height] for y in np.arange(-.6, .61, .1)])
    packets = 2 if count < 100 else 1
    cloud = np.vstack((ground[:count*packets-len(wall)], wall))
    for k in range(packets):
        points = cloud[k::packets]
        _, valid = mapper.update(points, points - [0., 0., 1.], np.zeros(3), k*100_000_000)
    expanded, local = mapper.mbf_layers(mapper.inflated)
    return int(valid), int(local[100, 113]), int(expanded[100, 113]), int((local == 254).sum())


if __name__ == '__main__':
    writer = csv.writer(sys.stdout)
    writer.writerow(['scene','grade','packet_size','height','tuned','valid','local','global','lethal'])
    for scene in ('easy', 'medium', 'hard'):
        for grade in (0., .1, -.1):
            for count in (50, 99, 100, 600, 3000):
                for height in (0., .20, .50):
                    for tuned in (False, True):
                        writer.writerow([scene, grade, count, height, int(tuned),
                                         *measure(scene, grade, count, height, tuned)])
