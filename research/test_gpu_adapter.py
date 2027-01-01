from pathlib import Path
from types import SimpleNamespace as Obj

import numpy as np
import pytest
import yaml

from replay_gpu import config, inputs
from wheel_probe import WHEELS, ordered


def test_sensor_inverse_translation():
    def tf(x, y, yaw):
        return Obj(translation=Obj(x=x, y=y, z=0.),
                   rotation=Obj(x=0., y=0., z=np.sin(yaw/2), w=np.cos(yaw/2)))
    b, rb, r, t = inputs(tf(4, 3, np.pi/2), tf(4, 1, -np.pi/2))
    np.testing.assert_allclose(t, [4, 3, 0, -2, 0, 0], atol=1e-12)
    np.testing.assert_allclose(r @ t[3:] + t[:3], b)
    np.testing.assert_allclose(rb, r)


def test_easy_profile():
    cfg, layers = config()
    assert cfg['use_chainer'] is False
    assert Path(cfg['weight_file']).stat().st_size > 0
    plugins = yaml.safe_load(Path(cfg['plugin_config_file']).read_text())
    assert plugins['csf_segmentation_gpu']['csf_interations'] == 100
    assert cfg['pointcloud_channel_fusions']['obli3'] == 'csf_segmentation_gpu'
    assert layers == ['csf_gpu', 'csf_new', 'csf_only_gpu', 'csf_inflated']


def test_joint_reordering():
    assert ordered(WHEELS[::-1], [4, 3, 2, 1]) == [1, 2, 3, 4]
    with pytest.raises(ValueError):
        ordered(WHEELS[:-1], [1, 2, 3])


def test_motion_graph():
    pytest.importorskip('pxr.Usd')
    from audit_drive import drive
    assets = Path(__file__).resolve().parents[1] / 'assets'
    original = drive(assets / 'easy.usd')
    assert original == drive(assets / 'easy_jazzy.usd')
    assert original['joints'] == WHEELS
    assert original['gain'] == 3
    assert original['links']['multiply.inputs:a'] == ['constant_float.inputs:value']
    assert original['links']['differential_controller.inputs:linearVelocity'] == [
        'break_3_vector_01.outputs:x']


def test_wheel_rotation_crossing_pi_and_quaternion_sign():
    from scipy.spatial.transform import Rotation
    from wheel_tf import steps
    q = Rotation.from_euler('y', [179., 181., 178.], degrees=True).as_quat()
    q[1] *= -1
    np.testing.assert_allclose(np.rad2deg(steps(q)[:, 1]), [2, -3], atol=1e-10)


def test_contact_speed_normal_and_slide():
    from contact_speed import tangent
    start = np.array([0., 0., 0., 0., 0., 0., 1.])
    end = start.copy()
    end[:3] = [.02, .03, -.01]
    np.testing.assert_allclose(tangent(start, end, .1, np.zeros(3), np.array([0., 0., 1.])),
                               [.2, .3, 0.])


def test_pure_rolling_contact():
    from contact_speed import tangent
    from scipy.spatial.transform import Rotation
    angle = .01
    start = np.array([0., 0., .3, 0., 0., 0., 1.])
    end = np.r_[angle*.3, 0., .3, Rotation.from_euler('y', angle).as_quat()]
    speed = tangent(start, end, .01, np.array([angle*.3, 0., 0.]), np.array([0., 0., 1.]))
    assert np.linalg.norm(speed) < 1e-5
