"""Offline-only single-scan interventions on the original GPU mapper, no ROS publishers."""
import argparse
import json
from pathlib import Path
import numpy as np
from replay_gpu import build_mapper, read_layers
from trace_csf import crop


def corridor(folder):
    from geometry_msgs.msg import PoseStamped
    from rosidl_runtime_py.set_message import set_message_fields
    from route_guard import Route
    poses = []
    for value in json.loads((folder/'path.json').read_text())['response']['result']['path']['poses']:
        p = PoseStamped()
        set_message_fields(p, value)
        poses.append(p)
    route = Route(poses)
    return route.rows, route.cols, route.forward


def limit_far_z(raw, r, offset):
    """Diagnostic intervention: leave every in-window return and all XY unchanged."""
    xyz = (r @ (raw-offset).T).T
    valid = np.all(raw != 0, axis=1) & (np.abs(xyz) < [60., 60., 1.7]).all(axis=1)
    inside = (np.abs(xyz[:, :2]) < 15).all(axis=1)
    floor = xyz[valid & inside, 2].min()
    change = valid & ~inside & (xyz[:, 2] < floor)
    out = raw.copy()
    out[change] += (floor-xyz[change, 2:3]) * r[2]
    return out


def replay(folder, case):
    from gpu_costmaps import convert
    rows, cols, forward = corridor(folder)
    meta = json.loads((folder/'stop_mbf_global_costmap.json').read_text())
    t = meta['update_time']
    stamp = t['sec']*10**9+t['nanosec']
    paths = sorted((p for p in (folder/'gpu/trace').glob('*.npz') if int(p.stem)<=stamp),
                   key=lambda p: int(p.stem))
    if len(paths)<2 or int(paths[-1].stem)!=stamp:
        raise ValueError('Missing stop scan or predecessor')
    if case == 'verify':
        for path in paths[-2:]:
            with np.load(path) as a:
                g, l = convert(int(path.stem), a['center'], a)
                err = np.linalg.norm(a['r']@a['t'][3:]+a['t'][:3]-a['b'])
                print(folder.name, path.stem, 'TF residual', err)
                for key, msg in zip(('global', 'local'), (g, l)):
                    z = np.asarray(msg.data).reshape(msg.metadata.size_y, -1)
                    if path == paths[-1]:
                        stop = np.load(folder/f'stop_mbf_{key}_costmap.npy')
                        if not np.array_equal(z, stop):
                            raise ValueError(f'{key} conversion mismatch')
                        print(key, z.size, 'identical')
                values = np.asarray(g.data).reshape(668,668)[rows,cols]
                print('rejected', ((values==254)|((values!=0)&forward)).sum(), 'max', values.max())
                x,y = np.rint(a['center'][:2]/.15).astype(int)
                ix = (433+x-cols[forward], 433+y-rows[forward])
                if any(np.any((v<0)|(v>=200)) for v in ix):
                    raise ValueError('Corridor outside local grid')
                delta = a['csf_new'][ix]-a['csf_only_gpu'][ix]
                mask = np.isfinite(delta) & (a['csf_new'][ix]>-60)
                print('front', mask.sum(), 'matches',
                      np.isclose(delta[mask], a['csf_gpu'][ix][mask], atol=1e-5).sum())
        return
    if case == 'frame_start':
        from rtx_pose import history_for, vertical, native
        history = history_for(folder)
        stamps = sorted(history)
        records = [json.loads(line) for line in (folder/'rtx.jsonl').read_text().splitlines()]
    mapper, size, layers = build_mapper()
    import cupy as cp
    for path in paths:
        with np.load(path) as a:
            raw, r, t = a['raw'], a['r'], a['t']
            b, rb = a['b'], a['rb']
            if case == 'frame_start':
                # Diagnostic only. Require a verified, non-accumulated native snapshot.
                stamp_ns = int(path.stem)
                row = min(records, key=lambda x: abs(x['sim_ns']-stamp_ns))
                total = np.linalg.norm(raw.astype(float), axis=1).sum()
                if (len(raw)!=row['n'] or abs(total-row['sum_range'])>=.05 or
                        abs(row['sim_ns']-stamp_ns)>2 or row['offsets']!=[0,0]):
                    raise ValueError('Not a single synchronized frame')
                i = stamps.index(stamp_ns)
                if i < 1:
                    raise ValueError('No previous TF')
                b, prev = history[stamps[i-1]]
                r = prev @ rb @ r
                rb = prev.T
                t[:3] = b-r@t[3:]
                axis, z = vertical(t[:3],r)
                up, h = native(row['start'])
                if max(np.linalg.norm(axis-up), abs(h-z))>1e-5:
                    raise ValueError('Previous TF is not native frame start')
            if path == paths[-1]:
                plugins = mapper.semantic_map.fusion_manager.plugins
                plugin = next(p for p in plugins if p.name=='pointcloud_csf_segmentation_gpu')
                params = plugin.csf.params
                if params.interations != 100:
                    raise ValueError('Expected original easy profile')
                if case == 'previous_R':
                    r = previous
                elif case == 'previous_cloud':
                    raw = previous_raw
                elif case == 'far_z':
                    raw = limit_far_z(raw, r, t[3:])
                    print('Changed far heights', np.any(raw != a['raw'], axis=1).sum())
                elif case == 'window':
                    xyz = (r @ (raw-t[3:]).T).T
                    raw = raw[(abs(xyz[:, :2]) < 15).all(axis=1)]
                elif case not in ('original','frame_start'):
                    params.interations = int(case)
            mapper.move_to(b, rb)
            mapper.input_pointcloud(raw, ['x','y','z'], r, t, 0., 0.)
            maps = read_layers(mapper, size, layers)
            previous, previous_raw = r, raw
    center = cp.asnumpy(mapper.center)
    def grid(data):
        return np.asarray(convert(stamp, center, data)[0].data).reshape(668,668)
    stop = np.load(folder/'stop_mbf_global_costmap.npy')
    with np.load(paths[-1]) as recorded:
        if not np.array_equal(np.asarray(convert(stamp, recorded['center'], recorded)[0].data), stop.ravel()):
            raise ValueError('Recorded GPU to MBF conversion mismatch')
    costs = grid(maps)
    values = costs[rows, cols]
    p = crop(raw, r, t[3:])
    print('RESULT', folder.name, case, 'frames', len(paths), 'zmin', p[:,2].min(),
          'cloth', np.nanmedian(maps['csf_only_gpu']), 'different_cells', (costs!=stop).sum(),
          'corridor_diff', (values!=stop[rows,cols]).sum(),
          'rejected', ((values==254)|((values!=0)&forward)).sum(),
          'lethal_total', (costs==254).sum(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('case', choices=['verify','original','frame_start','previous_R','previous_cloud','far_z','window','150','500'])
    args = parser.parse_args()
    replay(args.folder, args.case)
