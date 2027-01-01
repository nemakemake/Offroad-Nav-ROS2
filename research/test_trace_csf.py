import numpy as np
from scipy.spatial.transform import Rotation

from ablate_csf import limit_far_z
from live_gpu import Trace
from trace_csf import crop


def test_far_intervention_keeps_window_and_xy():
    r = Rotation.from_euler('y', .3).as_matrix()
    offset = np.array([.1, .2, .3])
    xyz = np.array([[1., 2., -.4], [19., 2., -.7], [1., 20., -.3], [61., 2., -1.]])
    raw = xyz @ r + offset
    changed = limit_far_z(raw, r, offset)
    assert np.array_equal(changed[[0, 2, 3]], raw[[0, 2, 3]])
    result = (changed-offset) @ r.T
    np.testing.assert_allclose(result[:, :2], xyz[:, :2])
    np.testing.assert_allclose(result[:, 2], [-.4, -.4, -.3, -1.])


def test_crop_matches_easy_bounds():
    raw = np.array([[1, 2, -.4], [0, 2, -.3], [60, 2, .1], [1, 2, -2]], np.float32)
    np.testing.assert_array_equal(crop(raw, np.eye(3), np.zeros(3)), raw[:1])


def test_trace_retained_frames(tmp_path):
    trace = Trace(tmp_path/'trace', 2)
    for stamp in range(3):
        trace(stamp, np.ones((1, 3)), np.zeros(3), np.eye(3), np.eye(3),
              np.zeros(6), np.zeros(3), {'csf_gpu': np.array([stamp])})
    assert sorted(p.name for p in trace.path.iterdir()) == ['1.npz', '2.npz']
    with np.load(trace.path/'2.npz') as data:
        assert data['csf_gpu'][0] == 2
