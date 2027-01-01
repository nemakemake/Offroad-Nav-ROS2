from types import SimpleNamespace as Obj

import numpy as np
import pytest
from rclpy.time import Time

from gpu_costmaps import convert
from terrain import Terrain


def pair(stamp=1_000_000_000):
    a = np.zeros((200, 200), np.float32)
    a[99, 97] = .30
    b = a.copy()
    b[99, 96] = .29
    return convert(stamp, [.3, -.15, 0.], dict(csf_gpu=a, csf_inflated=b))


def test_orientation_and_costs():
    g, l = pair()
    assert g.metadata.origin.position.x == pytest.approx(-50.1)
    assert l.metadata.origin.position.x == pytest.approx(-14.7)
    assert l.metadata.origin.position.y == pytest.approx(-15.15)
    global_grid = np.asarray(g.data).reshape(668, 668)
    local = np.asarray(l.data).reshape(200, 200)
    assert global_grid[335, 336] == local[102, 100] == 254
    assert global_grid[336, 336] == 253 and local[103, 100] == 0
    assert (global_grid == 255).sum() == 668**2 - 200**2


def test_gpu_pair_freshness():
    sent = []
    clock = Obj(now=lambda: Time.from_msg(pair()[0].header.stamp))
    node = Obj(get_clock=lambda: clock, steady=clock, last_map=None,
               gpu_pair={}, costmaps=[Obj(publish=sent.append)]*2)
    g, l = [Terrain.gpu_callback(node, name) for name in ('global', 'local')]
    g(pair(550_000_000)[0])
    assert not node.gpu_pair
    g(pair()[0])
    l(pair(900_000_000)[1])
    assert not sent
    l(pair()[1])
    assert len(sent) == 2
    g(pair()[0])
    l(pair()[1])
    assert len(sent) == 2


def test_mirrored_paths_with_different_sampling():
    from mirror_paths import compare
    left = np.array([[0., 0.], [1., 1.], [2., 1.]])
    right = np.array([[0., 0.], [.5, -.5], [1., -1.], [2., -1.]])
    np.testing.assert_allclose(compare(left, right), 0., atol=1e-12)
    assert compare(left, left).max() == 2.
