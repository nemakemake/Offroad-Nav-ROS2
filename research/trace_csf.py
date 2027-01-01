"""Measure the original easy CSF input extrema and map residuals in saved GPU traces."""
import argparse
from pathlib import Path
import numpy as np


def crop(raw, r, offset):
    valid = np.all(raw != 0, axis=1)
    points = (r.astype(np.float32) @ (raw[valid]-offset.astype(np.float32)).T).T
    return points[(np.abs(points) < [60., 60., 1.7]).all(axis=1)]


def summarize(path):
    with np.load(path) as a:
        p = crop(a['raw'], a['r'], a['t'][3:])
        low = p[p[:, 2].argmin()]
        base, cloth, diff = (a[k] for k in ('csf_new', 'csf_only_gpu', 'csf_gpu'))
        mask = (base > -60) & np.isfinite(cloth) & (cloth > -60)
        residual = base[mask]-cloth[mask]
        return [int(path.stem), len(p), *low, np.percentile(p[:, 2], .1),
                np.median(p[:, 2]), np.median(base[mask]), np.median(cloth[mask]),
                np.median(residual), np.count_nonzero(diff[mask] > .15),
                np.count_nonzero(abs(residual-diff[mask]) > 1e-5)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    folder = parser.parse_args().trace
    print('ns n x_low y_low z_low z_p0.1 z_p50 base50 cloth50 delta50 above_free mismatch')
    for f in sorted(folder.glob('*.npz'), key=lambda p: int(p.stem)):
        print(*(round(v, 5) for v in summarize(f)))
