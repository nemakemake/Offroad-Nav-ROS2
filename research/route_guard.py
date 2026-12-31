"""Geometry checks for short easy trials in the 668-cell odom grid."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from audit_inflation import swept
from replay_csf import HALF, SIZE, STEP


class Route:
    def __init__(self, poses):
        points = np.array([(p.pose.position.x, p.pose.position.y) for p in poses])
        if len(points) < 2 or not np.isfinite(points).all() or np.abs(points).max() > HALF-2:
            raise ValueError('Invalid route')
        delta = np.diff(points, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        keep = lengths > 1e-8
        self.lengths = lengths[keep]
        if not len(self.lengths):
            raise ValueError('Empty route')
        self.starts = points[:-1][keep]
        self.axes = delta[keep] / self.lengths[:, None]
        self.offset = np.r_[0., self.lengths.cumsum()[:-1]]
        self.length = self.lengths.sum()
        self.mask = swept(poses)
        self.distance = distance_transform_edt(~self.mask)*STEP
        self.rows, self.cols = np.nonzero(self.mask)
        self.forward = (self.cols+.5)*STEP-HALF > .93

    def project(self, point):
        relative = point-self.starts
        along = (relative*self.axes).sum(axis=1)
        clipped = np.clip(along, 0, self.lengths)
        errors = np.linalg.norm(relative-self.axes*clipped[:, None], axis=1)
        k = errors.argmin()
        s = self.offset[k]+clipped[k]
        if k == 0 and along[k] < 0:
            s = along[k]
        elif k == len(errors)-1 and along[k] > self.lengths[k]:
            s = self.offset[k]+along[k]
        return float(s), float(errors[k])

    def clearance(self, message):
        u = message.metadata
        o = u.origin.position
        origin = (np.array([o.x, o.y])+HALF)/STEP
        if abs(u.resolution-STEP) > 1e-6 or not np.allclose(origin, np.rint(origin), atol=1e-4):
            return -1.
        x, y = np.rint(origin).astype(int)
        grid = np.asarray(message.data).reshape(u.size_y, u.size_x)
        r, c = self.rows-y, self.cols-x
        if r.min()<0 or c.min()<0 or r.max()>=u.size_y or c.max()>=u.size_x:
            return -1.
        values = grid[r, c]
        if (values == 254).any() or (values[self.forward] != 0).any():
            return -1.
        i, j = np.nonzero(grid == 254)
        if not len(i):
            return 100.
        if (i+y).min()<0 or (j+x).min()<0 or (i+y).max()>=SIZE or (j+x).max()>=SIZE:
            return -1.
        # Subtract half a cell diagonal from the distance to the nearest
        # swept cell centre for a conservative obstacle-centre clearance.
        return float(self.distance[i+y, j+x].min()-STEP/np.sqrt(2))
