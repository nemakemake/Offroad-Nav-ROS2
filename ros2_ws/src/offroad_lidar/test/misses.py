"""Count lethal cells inside known targets before any inflation."""
import csv
import sys
from pathlib import Path
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from slopes import CONFIG, ClothMap


def measure(scene, case, grade=0., fill_gaps=False):
    m = ClothMap(CONFIG / f'emc_plugin_config_{scene}.yaml', 200, .15,
                 fill_gaps=fill_gaps, iterations=0 if scene == 'hard' else 500)
    x, y = np.meshgrid(np.arange(-3.94, 4., .1), np.arange(-3.94, 4., .1))
    ground = np.column_stack((x.ravel(), y.ravel(), -.49 + grade*x.ravel()))
    if case == 'axis':
        xy = np.array([[2., 0.]])
    else:
        xy = np.column_stack((np.full(13, 2.), np.arange(13)*.1-.61))
    if case == 'isolated':
        ground = ground[(abs(ground[:, 0]-2.) > .5) | (abs(ground[:, 1]) > 1.)]
    z = -.49 + grade*xy[:, 0] + (.2 if case == 'low' else .5)
    if case == 'level':
        z[:] = 1.
    if case == 'zero_surface':
        ground[:, 2] = 0.
        z[:] = .5
    target = np.column_stack((xy, z))
    points = np.vstack((ground, target))
    raw = points - [0., 0., 1.]
    m.update(points, raw, np.zeros(3))
    _, local = m.mbf_layers()
    col, row = np.unique(np.floor(xy/.15 + 100).astype(int), axis=0).T
    values = local[row, col]
    return len(values), sum(values == 254), sum(values == 255), sum(local.ravel() == 254)


if __name__ == '__main__':
    writer = csv.writer(sys.stdout)
    writer.writerow(['scene','grade','case','cells','lethal','unknown','all_lethal'])
    for scene in ('easy','medium','hard'):
        for grade in (0., .1, -.1):
            for case in ('wall','axis','level','zero_surface','isolated','low'):
                writer.writerow([scene,grade,case,*measure(scene, case, grade, '--fill-gaps' in sys.argv)])
