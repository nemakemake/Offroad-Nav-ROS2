"""CPU path for lidarsimtuned. See fusion/csf_gpu.py and plugins/csf_from_pcl.py."""
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation
import yaml

from offroad_cloth import simulate


def inflate(layer, options):
    # plugins/inflation.py consumes these keys and ignores the metric aliases.
    width = options.get('kernel_size', 5)
    seeds = layer > options.get('threshold', .31)
    if not seeds.any():
        return layer.copy()
    mask = binary_dilation(seeds, np.ones((width, width), bool),
                           iterations=options.get('iterations', 1))
    result = layer.copy()
    result[mask] = np.maximum(result[mask], options.get('inflation_cost', 1.))
    return result


def mbf_costs(layer):
    """MoveBaseGridMapLayer::toCostmap, preserving all 256 cost values."""
    result = np.full(layer.shape, 255, np.uint8)
    valid = np.isfinite(layer) & (layer != -1)
    scaled = np.clip((layer[valid] - .15) / (.29 - .15), 0, 1)
    result[valid] = np.floor(253 * scaled + .5)
    result[layer >= .30] = 254
    return result


def occupancy(layer):
    # Quantize MoveBaseGridMapLayer::toCostmap to OccupancyGrid's 0..100 range.
    result = np.full(layer.shape, -1, np.int8)
    valid = np.isfinite(layer) & (layer != -1)
    result[valid] = np.rint(99 * np.clip((layer[valid] - .15) / (.29 - .15), 0, 1))
    result[layer >= .30] = 100
    return result


class ClothMap:
    def __init__(self, path, size, resolution):
        profile = yaml.safe_load(Path(path).read_text())
        self.params = profile['csf_segmentation_gpu']
        self.options = profile['csf_inflated']['extra_params']
        self.offset = profile['csf_from_pcl2']['extra_params']['safe_all']
        self.resolution = resolution
        if self.params['csf_cloth_resolution'] != resolution:
            raise ValueError('This port requires equal cloth and map resolution')
        self.size = size
        self.memory = np.full((size, size), np.nan, np.float32)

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
            inflated = inflate(local, self.options)
        return mbf_costs(inflated), mbf_costs(local)

    def local_grid(self):
        return occupancy(self.memory + self.offset)

    def update(self, xyz, raw, base):
        # The fusion kernels work in odometry axes relative to base_link.
        local = (xyz - base).astype(np.float32)
        extent = self.params['lenght_view']
        valid = np.isfinite(local).all(axis=1)
        cloth_mask = valid & (np.abs(local) < [extent, extent, 1.7]).all(axis=1)
        points = local[cloth_mask]
        if len(points) < 100:
            self.inflated = inflate(self.memory + self.offset, self.options)
            return occupancy(self.inflated), False
        origin = points[:, :2].min(axis=0)
        cells = (points[:, :2] - origin) / np.float32(self.resolution)
        width, height = np.ceil(cells.max(axis=0)).astype(int) + 1
        highest = np.full((height, width), np.inf, np.float32)
        x, y = cells.astype(int).T
        # The original kernel takes the minimum after inverting Z.
        np.minimum.at(highest, (y, x), -points[:, 2])
        occupied = np.isfinite(highest)
        highest[occupied] *= -1
        cloth = simulate(highest, points[:, 2].min(), self.params['csf_time_step'],
                         self.params['csf_rigidness'], self.params['csf_interations'],
                         self.params['csf_bSloopSmooth'])

        # pointcloud_csf_base_layer.py takes the highest return in a 20 m square.
        mask = valid & (raw != 0).all(axis=1) & (np.abs(local) < [10., 10., 2.]).all(axis=1)
        bins = np.floor(xyz[mask, :2] / self.resolution + self.size / 2).astype(int)
        inside = ((bins >= 0) & (bins < self.size)).all(axis=1)
        bx, by = bins[inside].T
        top = np.full_like(self.memory, -np.inf)
        np.maximum.at(top, (by, bx), local[mask, 2][inside])

        # Project the scan-aligned cloth into the fixed ROS grid.
        start = np.floor((origin + base[:2]) / self.resolution + self.size / 2).astype(int)
        ox, oy = start
        rows, cols = np.nonzero(np.isfinite(top))
        overlap = ((rows >= oy) & (rows < oy + height) &
                   (cols >= ox) & (cols < ox + width))
        rows, cols = rows[overlap], cols[overlap]
        local_cost = np.full_like(self.memory, np.nan)
        surface = cloth[rows - oy, cols - ox]
        local_cost[rows, cols] = np.where(surface == 0, np.nan, top[rows, cols] - surface)
        known = np.isfinite(local_cost)
        boundary = known & binary_dilation(~known)
        local_cost[boundary] = np.fmax(local_cost[boundary], self.memory[boundary])
        self.memory[known] = local_cost[known]
        self.inflated = inflate(self.memory + self.offset, self.options)
        grid = occupancy(self.inflated)
        return grid, bool((grid[known] == 0).any())
