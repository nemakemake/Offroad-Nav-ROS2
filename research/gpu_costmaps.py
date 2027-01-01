"""Original easy GridMap layers to ROS 2 Nav2 costmaps in odom."""
from array import array

import numpy as np
from nav2_msgs.msg import Costmap
from rclpy.time import Time

from csf import mbf_costs

STEP = .15


def convert(stamp, center, maps):
    # GridMap indices decrease with x,y. Costmap2D is row-major [y,x].
    xy = np.asarray(center[:2], dtype=float)
    cells = np.rint(xy / STEP)
    if not np.allclose(cells * STEP, xy, atol=1e-5, rtol=0) or not np.isfinite(xy).all():
        raise ValueError('Unaligned GPU center')
    result = []
    for layer in ('csf_inflated', 'csf_gpu'):
        data = maps[layer]
        if data.shape != (200, 200) or not np.isfinite(data).any():
            raise ValueError(layer)
        local = mbf_costs(data[::-1, ::-1].T)
        origin = xy - 100 * STEP
        if layer == 'csf_inflated':
            grid = np.full((668, 668), 255, np.uint8)
            offset = cells[::-1].astype(int) + 234
            lo, hi = np.maximum(0, offset), np.minimum(668, offset + 200)
            if np.any(hi <= lo):
                raise ValueError('Outside global grid')
            grid[tuple(map(slice, lo, hi))] = local[tuple(map(slice, lo-offset, hi-offset))]
            origin = np.full(2, -334 * STEP)
        else:
            grid = local
        msg = Costmap()
        msg.header.frame_id = 'odom'
        meta = msg.metadata
        msg.header.stamp = meta.update_time = Time(nanoseconds=int(stamp)).to_msg()
        meta.resolution = STEP
        meta.origin.orientation.w = 1.
        meta.origin.position.x, meta.origin.position.y = map(float, origin)
        meta.size_x = meta.size_y = grid.shape[0]
        msg.data = array('B', grid.tobytes())
        result.append(msg)
    return result
