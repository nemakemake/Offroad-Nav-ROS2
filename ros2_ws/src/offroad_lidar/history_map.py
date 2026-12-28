"""Fixed odom storage for uninflated CSF observations."""
import os
from pathlib import Path
import tempfile

import numpy as np


class HistoryMap:
    def __init__(self, size, resolution, confirmations, profile):
        if type(confirmations) is not int or not 1 <= confirmations <= 255:
            raise ValueError('clear_observations must be in [1, 255]')
        self.confirmations = confirmations
        self.resolution = resolution
        self.profile = profile
        self.residual = np.full((size, size), np.nan, np.float32)
        self.seen = np.full((size, size), -1, np.int64)
        self.session_seen = np.zeros((size, size), bool)
        self.free_count = np.zeros((size, size), np.uint8)

    def clear(self):
        self.residual.fill(np.nan)
        self.seen.fill(-1)
        self.session_seen.fill(False)
        self.free_count.fill(0)

    def overlap(self, center, width):
        offset = center[::-1] + (len(self.residual) - width) // 2
        lo = np.maximum(0, offset)
        hi = np.minimum(len(self.residual), offset + width)
        if np.any(hi <= lo):
            return None
        return (tuple(map(slice, lo, hi)), tuple(map(slice, lo - offset, hi - offset)))

    def restore(self, center, memory):
        pair = self.overlap(center, len(memory))
        if pair:
            dest, src = pair
            memory[src] = self.residual[dest]

    def observe(self, center, costs, stamp, offset, thresholds):
        if stamp is None or stamp < 0:
            raise ValueError('Accumulation requires a sensor timestamp')
        pair = self.overlap(center, len(costs))
        if not pair:
            return
        dest, src = pair
        old, seen, count = self.residual[dest], self.seen[dest], self.free_count[dest]
        new = costs[src]
        observed = np.isfinite(new)
        active = self.session_seen[dest]
        fresh = observed & (~active | (stamp > seen))
        active[fresh] = True
        blocked = old + offset >= thresholds[2]
        free = new + offset <= thresholds[0]
        count[fresh & ~free] = 0
        count[fresh & blocked & free] += 1
        hold = blocked & (count < self.confirmations) & (self.confirmations > 1)
        replace = fresh & (~hold | (new >= old))
        old[replace] = new[replace]
        count[replace] = 0
        seen[fresh] = stamp
        new[observed] = old[observed]

    def arrays(self, surface):
        return dict(residual=self.residual, seen_ns=self.seen, free_count=self.free_count,
                    height=surface.height, variance=surface.variance, height_time=surface.seen)

    def save(self, path, surface):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            output = Path(tmp) / 'map.npz'
            np.savez_compressed(output, frame='odom', profile=self.profile,
                                resolution=self.resolution, confirmations=self.confirmations,
                                **self.arrays(surface))
            os.replace(output, path)

    def load(self, path, surface):
        arrays = self.arrays(surface)
        with np.load(path, allow_pickle=False) as data:
            if (data['frame'] != 'odom' or data['profile'] != self.profile or
                    data['resolution'] != self.resolution or data['confirmations'] != self.confirmations):
                raise ValueError('Map configuration mismatch')
            values = {key: data[key] for key in arrays}
        for key, target in arrays.items():
            if values[key].shape != target.shape or values[key].dtype != target.dtype:
                raise ValueError(f'Invalid map layer {key}')
        for key, target in arrays.items():
            target[:] = values[key]
        # A new session may start at t=0. Do not mix clock epochs.
        self.free_count.fill(0)
        self.session_seen.fill(False)
        surface.seen.fill(-np.inf)
