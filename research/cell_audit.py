"""Assignment 106: fixed odom cell and area, offline RTX movement excerpt."""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from geometry_msgs.msg import Transform
from rosidl_runtime_py.set_message import set_message_fields

from replay_csf import SIZE, STEP, cell, make_map, mbf_costs
from terrain import ElevationMap, transform_points


def reference(x, y):
    from easy_rays import ASSETS, Usd, UsdGeom, EmbreeScene, TriangleMesh, triangles
    stage = Usd.Stage.Open(str(ASSETS/'easy.usd'))
    mesh = stage.GetPrimAtPath('/map/GeneratedForest/Terrain_Parent/mesh')
    frame = stage.GetPrimAtPath('/map/odom')
    cache = UsdGeom.XformCache()
    matrix = np.array(cache.GetLocalToWorldTransform(mesh) *
                      cache.GetLocalToWorldTransform(frame).GetInverse())
    scene = EmbreeScene()
    geometry = TriangleMesh(scene, (triangles(mesh) @ matrix[:3, :3] + matrix[3, :3]).astype('f'))
    starts = np.column_stack((x, y, np.full(x.size, 50.))).astype('f')
    directions = np.zeros_like(starts)
    directions[:, 2] = -1
    distance = scene.run(starts, directions, query='DISTANCE')
    return np.where((distance >= 0) & (distance < 100), 50-distance, np.nan)


def scans(archive):
    for name in sorted(archive.namelist()):
        if '/clouds/movement-' not in name or not name.endswith('.npz'):
            continue
        with np.load(io.BytesIO(archive.read(name))) as data:
            info = json.loads(str(data['metadata']))
            raw = data['xyz'].reshape(-1, 3)
        tf = Transform()
        set_message_fields(tf, info['tf']['odom<-os_sensor']['transform'])
        pos = info['tf']['odom<-base_link']['transform']['translation']
        t = tf.translation
        yield info['stamp_ns'], raw, transform_points(raw, tf), (t.x, t.y, t.z), np.array([pos[k] for k in 'xyz'])


def audit(samples, index, roi):
    models = [make_map('easy', n, adaptive=True, clear_boundary=False) for n in (1, 3)]
    surface = ElevationMap(SIZE, STEP, .22)
    rows = []
    for stamp, raw, world, sensor, base in samples:
        if rows and stamp <= rows[-1]['stamp_ns']:
            raise ValueError('Expected consecutive increasing scan stamps')
        valid = models[0].valid_returns(raw)
        surface.update(world[valid], stamp/1e9, sensor, height_only=True)
        for model in models:
            model.update(world, raw, base, stamp)
        history = models[1].history
        layers = [mbf_costs(m.history.residual+m.offset, m.thresholds) for m in models]
        rows.append(dict(stamp_ns=stamp, x=base[0], height_m=surface.height[index]
                         if np.isfinite(surface.seen[index]) else np.nan,
                         measured=int(surface.seen[index] == stamp/1e9),
                         observed=int(history.seen[index] == stamp),
                         residual=history.residual[index], cost1=layers[0][index],
                         cost3=layers[1][index], confirmations=history.free_count[index],
                         changed=int(np.count_nonzero((layers[0] != layers[1]) & roi)),
                         held=int(np.count_nonzero((layers[0] == 0) & (layers[1] == 254) & roi)),
                         known=int(np.count_nonzero(history.session_seen & roi))))
    if not rows:
        raise ValueError('Missing movement scans')
    return rows, surface, models[1].history.session_seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    axis = (np.arange(SIZE)+.5-SIZE/2)*STEP
    x, y = np.meshgrid(axis, axis)
    roi = (abs(x)<10) & (abs(y)<10)
    index = cell((4.125, .075))
    with ZipFile(args.archive) as z:
        rows, surface, known = audit(scans(z), index, roi)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out/'cell.csv').open('w') as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    mask = roi & known & np.isfinite(surface.seen)
    ref = reference(x[mask], y[mask])
    errors = surface.height[mask]-ref
    finite = errors[np.isfinite(errors)]
    if not finite.size:
        raise ValueError('No matched terrain')
    print('ROI, matched, RMSE, MAE, signed mean', roi.sum(), finite.size,
          np.sqrt(np.mean(finite**2)), np.mean(abs(finite)), finite.mean())
    np.savez_compressed(args.out/'height.npz', x=x[mask], y=y[mask],
                        estimate=surface.height[mask], terrain=ref)


if __name__ == '__main__':
    main()
