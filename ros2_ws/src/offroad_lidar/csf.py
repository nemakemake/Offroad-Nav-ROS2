"""CPU path for lidarsimtuned. See fusion/csf_gpu.py and plugins/csf_from_pcl.py."""
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, maximum_filter, minimum_filter
import yaml

from offroad_cloth import simulate, raster


def inflate(layer, options, *, inflate_unknown=False):
    # plugins/inflation.py consumes these keys and ignores the metric aliases.
    width = options.get('kernel_size', 5)
    seeds = layer > options.get('threshold', .31)
    if not seeds.any():
        return layer.copy()
    passes = options.get('iterations', 1)
    result = layer.copy()
    if seeds.ndim == 2 and width % 2 and passes > 0:
        # Repeated odd square dilations equal a single larger square. No
        # cell outside the padded seed bounds can change, even across NaNs.
        radius = (width // 2) * passes
        rows = np.flatnonzero(seeds.any(axis=1))
        cols = np.flatnonzero(seeds.any(axis=0))
        region = np.s_[max(0, rows[0]-radius):rows[-1]+radius+1,
                       max(0, cols[0]-radius):cols[-1]+radius+1]
        mask = maximum_filter(seeds[region], 2*radius+1, mode='constant', cval=0)
        view = result[region]
    else:
        mask = binary_dilation(seeds, np.ones((width, width), bool), iterations=passes)
        view = result
    maximum = np.fmax if inflate_unknown else np.maximum
    view[mask] = maximum(view[mask], options.get('inflation_cost', 1.))
    return result


DEFAULT_COSTS = (.15, .29, .30)


def mbf_costs(layer, thresholds=DEFAULT_COSTS):
    """MoveBaseGridMapLayer::toCostmap, preserving all 256 cost values."""
    result = np.full(layer.shape, 255, np.uint8)
    valid = np.isfinite(layer) & (layer != -1)
    free, inscribed, lethal = thresholds
    scaled = np.clip((layer[valid] - free) / (inscribed - free), 0, 1)
    result[valid] = np.floor(253 * scaled + .5)
    result[layer >= lethal] = 254
    return result


def occupancy(layer, thresholds=DEFAULT_COSTS):
    # Quantize MoveBaseGridMapLayer::toCostmap to OccupancyGrid's 0..100 range.
    result = np.full(layer.shape, -1, np.int8)
    valid = np.isfinite(layer) & (layer != -1)
    free, inscribed, lethal = thresholds
    result[valid] = np.rint(99 * np.clip((layer[valid] - free) / (inscribed - free), 0, 1))
    result[layer >= lethal] = 100
    return result


class Stability:
    """Experimental stop rule on projected cells before temporal fusion."""

    def __init__(self, rows, cols, top, offset, lethal, seed):
        self.rows, self.cols, self.top = rows, cols, top
        self.offset, self.lethal, self.seed = offset, lethal, seed
        self.previous = None
        self.streak = self.steps = 0
        self.reason = 'limit'

    def __call__(self, steps, surface):
        delta = (self.top - surface[self.rows, self.cols]) + self.offset
        if self.previous is not None and steps - self.steps == 20 and delta.size:
            old = self.previous
            stable = (100 * np.count_nonzero(np.abs(delta-old) > .01) <= delta.size
                      and np.isfinite(delta).all() and np.isfinite(old).all()
                      and np.array_equal(delta >= self.lethal, old >= self.lethal)
                      and np.array_equal(delta > self.seed, old > self.seed))
            self.streak = self.streak + 1 if stable else 0
        self.previous, self.steps = delta, steps
        if self.streak >= 2:
            self.reason = 'stable'
            return True
        return False


def in_box(points, extent, height):
    x, y, z = points.T
    return (np.abs(x) < float(extent)) & (np.abs(y) < float(extent)) & (np.abs(z.astype(float)) < height)


class ClothMap:
    def __init__(self, path, size, resolution, *, iterations=0, adaptive=False, local_passes=0, fill_gaps=False,
                 thresholds=DEFAULT_COSTS, inflation_threshold=None, batch_sparse=False, inflate_unknown=False, gap_iterations=0):
        profile = yaml.safe_load(Path(path).read_text())
        self.gap_filter = profile['min_filter']['extra_params'] if fill_gaps else None
        if gap_iterations:
            if not self.gap_filter or not 1 <= gap_iterations <= self.gap_filter['iteration_n']:
                raise ValueError('Gap iteration limit requires MinFilter and must fit the profile')
            self.gap_filter['iteration_n'] = gap_iterations
        self.params = profile['csf_segmentation_gpu']
        if type(iterations) is not int or not 0 <= iterations <= 1000:
            raise ValueError('csf_iterations must be an integer from 0 to 1000')
        self.adaptive = adaptive
        self.stop = None
        if adaptive:
            if self.params['csf_bSloopSmooth'] or (iterations and iterations < 140):
                raise ValueError('Adaptive CSF requires unsmoothed cloth and a cap of at least 140')
            iterations = iterations or 1000  # Integrator clamps to the original fall limit.
        if iterations:
            # Original parameter spelling in pointcloud_csf_segmentation_gpu.py.
            self.params['csf_interations'] = iterations
        self.options = profile['csf_inflated']['extra_params']
        if type(local_passes) is not int or local_passes not in (0, 1, 2):
            raise ValueError('Expected 0, 1 or 2 local CSF inflation passes')
        self.local_passes = local_passes
        free, inscribed, lethal = thresholds
        if not 0 <= free < inscribed <= lethal < math.inf:
            raise ValueError('Require 0 <= free < inscribed <= lethal')
        self.thresholds = thresholds
        if inflation_threshold is not None:
            if not 0 <= inflation_threshold < math.inf:
                raise ValueError('Invalid CSF inflation threshold')
            self.options['threshold'] = inflation_threshold
        self.inflate_unknown = inflate_unknown
        self.batch_sparse = batch_sparse
        self.min_distance = 0.0
        self.history = None
        self.fragments = []
        self.offset = profile['csf_from_pcl2']['extra_params']['safe_all']
        self.resolution = resolution
        if self.params['csf_cloth_resolution'] != resolution:
            raise ValueError('This port requires equal cloth and map resolution')
        self.size = size
        self.memory = np.full((size, size), np.nan, np.float32)

    def enable_window(self, path):
        config = yaml.safe_load(Path(path).read_text())
        if config['resolution'] != self.resolution:
            raise ValueError('EMC resolution differs from CSF')
        self.min_distance = float(config.get('min_valid_distance', 0))
        if not 0 <= self.min_distance < math.inf:
            raise ValueError('Invalid minimum sensor distance')
        self.global_size = self.size
        self.size = round(config['map_length'] / self.resolution)
        self.center = np.zeros(2, dtype=int)
        self.memory = np.full((self.size, self.size), np.nan, np.float32)

    def valid_returns(self, raw):
        # Range is measured from the sensor, before transforming into odom.
        x, y, z = raw.T
        valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & ((x != 0) | (y != 0) | (z != 0))
        if self.min_distance:
            valid &= np.linalg.norm(raw, axis=1) >= self.min_distance
        return valid

    def accumulate(self, confirmations=1, profile='', *, clear_boundary=False):
        from history_map import HistoryMap
        if clear_boundary and confirmations < 3:
            raise ValueError('Boundary clearing requires at least three observations')
        self.clear_boundary = clear_boundary
        self.history = HistoryMap(self.global_size, self.resolution, confirmations,
                                  profile + (':boundary' if clear_boundary else ''))

    def global_cost(self):
        data = self.history.residual if self.history else self.memory
        return inflate(data + self.offset, self.options, inflate_unknown=self.inflate_unknown)

    def reset(self):
        self.stop = None
        self.memory.fill(np.nan)
        self.fragments.clear()
        if self.history:
            self.history.clear()

    def move_to(self, xy):
        # elevation_mapping.py move_to/shift_map_xy, arrays here use row=y.
        delta = np.rint((xy - self.center * self.resolution) / self.resolution).astype(int)
        self.center += delta
        if not delta.any():
            return
        if self.history:
            self.memory.fill(np.nan)
            self.history.restore(self.center, self.memory)
            return
        self.memory = np.roll(self.memory, -delta[::-1], axis=(0, 1))
        for axis, shift in enumerate(delta[::-1]):
            if shift:
                exposed = slice(-shift, None) if shift > 0 else slice(None, -shift)
                self.memory.swapaxes(axis, 0)[exposed] = np.nan

    def project_global(self, local, unknown):
        if not hasattr(self, 'center') or local.shape == (self.global_size, self.global_size):
            return local
        out = np.full((self.global_size, self.global_size), unknown, local.dtype)
        offset = self.center[::-1] + (self.global_size - self.size) // 2
        lo = np.maximum(0, offset)
        hi = np.minimum(self.global_size, offset + self.size)
        if np.all(hi > lo):
            dest = tuple(map(slice, lo, hi))
            source = tuple(map(slice, lo - offset, hi - offset))
            out[dest] = local[source]
        return out

    def use_global_radius(self, path):
        """Apply costmap_global.yaml through the original square CSF dilation."""
        config = yaml.safe_load(Path(path).read_text())
        if config['resolution'] != self.resolution:
            raise ValueError('Global costmap and CSF resolutions must match')
        radius = config['inflation_radius']
        width = self.options.get('kernel_size', 5)
        if not math.isfinite(radius) or radius <= 0 or width < 3 or width % 2 == 0:
            raise ValueError('Expected positive inflation radius and odd CSF kernel')
        step = (width // 2) * self.resolution
        self.options['iterations'] = math.ceil(radius / step)

    def mbf_layers(self, inflated=None):
        local = self.memory + self.offset
        if inflated is None:
            inflated = self.global_cost()
        if self.local_passes:
            local = inflate(local, dict(self.options, iterations=self.local_passes))
        return self.project_global(mbf_costs(inflated, self.thresholds), 255), mbf_costs(local, self.thresholds)

    def local_grid(self):
        return occupancy(self.memory + self.offset, self.thresholds)

    def update(self, xyz, raw, base, stamp_ns=None, *, valid_raw=None):
        # The fusion kernels work in odometry axes relative to base_link.
        if hasattr(self, 'center'):
            self.move_to(base[:2])
        self.stop = None
        center = getattr(self, 'center', 0)
        local = (xyz - base).astype(np.float32)
        extent = self.params['lenght_view']
        # pointcloud_csf_base_layer.py kernel uses OR: only (0,0,0)
        # is a placeholder. Apply the same validity mask to both layers.
        valid = self.valid_returns(raw) if valid_raw is None else valid_raw
        cloth_mask = valid & in_box(local, extent, 1.7)
        if self.batch_sparse:
            if stamp_ns is None:
                raise ValueError('Short scans require sensor timestamps')
            # Each scan has already been transformed with its own TF into odom.
            # Keep disjoint batches and never let a dense scan replay old hits.
            if cloth_mask.sum() >= 100:
                self.fragments.clear()
            else:
                self.fragments = [(t, pts) for t, pts in self.fragments
                                  if 0 < stamp_ns - t < 1_000_000_000]
                if cloth_mask.any():
                    self.fragments.append((stamp_ns, xyz[cloth_mask].copy()))
                    if sum(len(pts) for _, pts in self.fragments) >= 100:
                        xyz = np.vstack([pts for _, pts in self.fragments])
                        self.fragments.clear()
                        local = (xyz - base).astype(np.float32)
                        valid = cloth_mask = in_box(local, extent, 1.7)
        points = local[cloth_mask]
        if len(points) < 100:
            self.inflated = self.global_cost()
            return self.project_global(occupancy(self.inflated, self.thresholds), -1), False
        origin = np.array([points[:, 0].min(), points[:, 1].min()])
        cells = (points[:, :2] - origin) / np.float32(self.resolution)
        width, height = np.ceil([cells[:, 0].max(), cells[:, 1].max()]).astype(int) + 1
        x, y = cells.astype(int).T
        # The original kernel takes the minimum after inverting Z.
        highest = raster(height, width, y, x, -points[:, 2], False)
        occupied = np.isfinite(highest)
        highest[occupied] *= -1
        if self.gap_filter:
            # Port plugins/min_filter.py on the simulation grid only. Keep the
            # original measured cell mask for output and use snapshot passes.
            radius = self.gap_filter['dilation_size']
            for _ in range(self.gap_filter['iteration_n']):
                if np.isfinite(highest).all():
                    break
                low = minimum_filter(highest, 2 * radius + 1, mode='constant', cval=np.inf)
                highest[~occupied] = low[~occupied]
        # pointcloud_csf_base_layer.py takes the highest return in a 20 m square.
        mask = valid & in_box(local, 10., 2.)
        bins = np.floor(xyz[mask, :2] / self.resolution + self.size / 2).astype(int) - center
        x, y = bins.T
        inside = (x >= 0) & (y >= 0) & (x < self.size) & (y < self.size)
        bx, by = bins[inside].T
        top = raster(self.size, self.size, by, bx, local[mask, 2][inside], True)

        # Project the scan-aligned cloth into the fixed ROS grid.
        start = np.floor((origin + base[:2]) / self.resolution + self.size / 2).astype(int) - center
        ox, oy = start
        rows, cols = np.nonzero(np.isfinite(top))
        overlap = ((rows >= oy) & (rows < oy + height) &
                   (cols >= ox) & (cols < ox + width))
        rows, cols = rows[overlap], cols[overlap]
        local_cost = np.full_like(self.memory, np.nan)
        args = (highest, points[:, 2].min(), self.params['csf_time_step'],
                self.params['csf_rigidness'], self.params['csf_interations'],
                self.params['csf_bSloopSmooth'])
        if self.adaptive:
            self.stop = Stability(rows - oy, cols - ox, top[rows, cols], self.offset,
                                  self.thresholds[2], self.options.get('threshold', .31))
            cloth = simulate(*args, self.stop)
        else:
            cloth = simulate(*args)
        surface = cloth[rows - oy, cols - ox]
        local_cost[rows, cols] = top[rows, cols] - surface
        known = np.isfinite(local_cost)
        boundary = known & binary_dilation(~known)
        if self.history and self.clear_boundary:
            # Feed measured free evidence to HistoryMap before the boundary
            # maximum can erase it. MinFilter-filled cloth nodes do not count.
            supported = np.zeros_like(known)
            supported[rows, cols] = occupied[rows - oy, cols - ox]
            boundary &= ~(supported & (local_cost + self.offset <= self.thresholds[0])
                          & (self.memory + self.offset >= self.thresholds[2]))
        local_cost[boundary] = np.fmax(local_cost[boundary], self.memory[boundary])
        if self.history:
            self.history.observe(self.center, local_cost, stamp_ns, self.offset, self.thresholds)
        self.memory[known] = local_cost[known]
        self.inflated = self.global_cost()
        grid = occupancy(self.inflated, self.thresholds)
        observed = self.project_global(known, False) if self.history else known
        return self.project_global(grid, -1), bool((grid[observed] == 0).any())
