"""Offline easy XYZ replay through the vendored ElevationMap, without ROS 1."""
import argparse
from itertools import islice
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

BARAKUDA = Path(__file__).resolve().parents[1] / 'nav_stack/src/Barakuda'
CONFIG = BARAKUDA / 'barakuda_bringup/config/lidarsimtuned'


def pose(tf):
    p, q = tf.translation, tf.rotation
    return np.array([p.x, p.y, p.z]), Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()


def inputs(sensor, base):
    # elevation_mapping_ros.cpp: lookupTransform(sensorFrameId, baseFrameId_)
    s, r = pose(sensor)
    b, rb = pose(base)
    return b, rb.T, r, np.r_[s, r.T @ (b - s)]


def config():
    core, setup = [yaml.safe_load((CONFIG / name).read_text())
                   for name in ('emc_core_param.yaml', 'emc_setup.yaml')]
    core.update({k: setup[k] for k in ('pointcloud_channel_fusions', 'image_channel_fusions',
                                      'channels_should_add_to_pcl_for_exec_fusion')})
    core.update(subscriber_cfg=setup['subscribers'], weight_file=str(CONFIG / 'emc_weights.dat'),
                plugin_config_file=str(CONFIG / 'emc_plugin_config_easy.yaml'))
    return core, setup['publishers']['elevation_map_raw_gpu']['layers']


def build_mapper():
    sys.path.insert(0, str(BARAKUDA / 'elevation_mapping_cupy/elevation_mapping_cupy/script'))
    # Original plugins use the legacy NumPy dtype alias removed in 1.24.
    if "bool" not in vars(np):
        np.bool = np.bool_
    from elevation_mapping_cupy import Parameter, ElevationMap
    import cupy as cp

    core, layers = config()
    params = Parameter()
    for name, value in core.items():
        if name in params.get_names():
            params.set_value(name, value)
    params.update()
    return ElevationMap(params), params.true_cell_n, layers


def read_layers(mapper, size, layers):
    import cupy as cp
    maps = {}
    for name in layers:
        if not mapper.exists_layer(name):
            raise ValueError(name)
        grid = np.full((size, size), np.nan, np.float32)
        mapper.get_map_with_name_ref(name, grid)
        cp.cuda.runtime.deviceSynchronize()
        maps[name] = grid
    return maps


def generate(scans, trace=None):
    mapper, size, layers = build_mapper()
    import cupy as cp
    offset = None
    for stamp, raw, _, sensor, base in scans:
        b, rb, r, t = inputs(sensor, base)
        if offset is None:
            offset = t[3:].copy()  # static transform cached by ROS 1
        t[3:] = offset
        mapper.move_to(b, rb)
        mapper.input_pointcloud(raw, ['x', 'y', 'z'], r, t, 0., 0.)
        maps = read_layers(mapper, size, layers)
        if not np.isfinite(maps['csf_gpu']).any():
            raise ValueError(f'No finite csf_gpu at {stamp}')
        center = cp.asnumpy(mapper.center)
        if trace is not None:
            trace(stamp, raw, b, rb, r, t, center, maps)
        yield stamp, center, maps


def replay(bag, out, count):
    from replay_csf import observations
    stats = dict(missing_tf=0, repeated_or_zero=0)
    out.mkdir(parents=True, exist_ok=False)
    scans = observations(bag, stats, full_sensor=True)
    saved = 0
    for stamp, center, maps in generate(islice(scans, count)):
        np.savez_compressed(out / f'{stamp}.npz', center=center, **maps)
        saved += 1
    print(saved, stats)
    if saved != count:
        raise ValueError('Insufficient scans')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--count', type=int, default=3)
    args = parser.parse_args()
    if args.count < 1:
        parser.error('Positive count required')
    replay(args.bag, args.out, args.count)
