"""Offline CSF replay with the same odom transforms for both map modes."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from matplotlib.figure import Figure
from scipy.ndimage import label, binary_dilation
from rclpy.duration import Duration
from rclpy.time import Time
from tf2_py import BufferCore, TransformException

from analyze_bag import CLOUD, TOPICS, cloud_xyz, messages, ns
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ros2_ws/src/offroad_lidar'))
from csf import ClothMap, mbf_costs
from terrain import ElevationMap, transform_points

CONFIG = ROOT / 'nav_stack/src/Barakuda/barakuda_bringup/config/lidarsimtuned'
SIZE, STEP = 668, .15
HALF = SIZE * STEP / 2


def make_map(scene, count, *, adaptive=False, iterations=0, clear_boundary=False):
    mapper = ClothMap(CONFIG / f'emc_plugin_config_{scene}.yaml', SIZE, STEP,
                      adaptive=adaptive, iterations=iterations)
    mapper.enable_window(CONFIG / 'emc_core_param.yaml')
    mapper.use_global_radius(CONFIG / 'costmap_global.yaml')
    if count:
        mapper.accumulate(count, scene, clear_boundary=clear_boundary)
    return mapper


def observations(path, stats, *, full_sensor=False):
    tf = BufferCore(Duration(seconds=2**31))
    last = -1
    for topic, msg, _ in messages(path, {t: TOPICS[t] for t in ('/tf', '/tf_static', '/clock')}):
        if topic == '/clock':
            if ns(msg.clock) < last:
                raise ValueError('Split bag at clock reset')
            last = ns(msg.clock)
            continue
        for tr in msg.transforms:
            if topic == '/tf':
                tf.set_transform(tr, 'bag')
            else:
                tf.set_transform_static(tr, 'bag')
    last = 0
    for _, msg, _ in messages(path, {CLOUD: TOPICS[CLOUD]}):
        stamp = ns(msg.header.stamp)
        if stamp < last:
            raise ValueError('Non-monotonic scan time')
        if stamp == last:
            stats['repeated_or_zero'] += 1
            continue
        last = stamp
        try:
            t = Time(nanoseconds=stamp)
            sensor = tf.lookup_transform_core('odom', msg.header.frame_id, t).transform
            base = tf.lookup_transform_core('odom', 'base_link', t).transform
        except TransformException:
            stats['missing_tf'] += 1
            continue
        raw = cloud_xyz(msg).astype(np.float32)
        raw = raw[np.isfinite(raw).all(axis=1)]
        yield stamp, raw, transform_points(raw, sensor), (sensor if full_sensor else sensor.translation), base


def cell(xy):
    # nav2_msgs/CostmapMetaData carries a float32 resolution.
    return tuple(np.floor((np.asarray(xy, dtype=float)[::-1] + HALF) / float(np.float32(STEP))).astype(int))


def connected(cost, position, yaw, goal):
    # Approximate MBF padded footprint with cell centers and a one-cell margin.
    start, end = cell(position), cell(goal)
    if any(v < 0 or v >= SIZE for v in (*start, *end)):
        return None
    mask = cost != 254
    y, x = np.ogrid[:SIZE, :SIZE]
    x = (x + .5 - SIZE/2)*STEP - position[0]
    y = (y + .5 - SIZE/2)*STEP - position[1]
    c, s = np.cos(yaw), np.sin(yaw)
    robot = (abs(c*x+s*y) <= .96) & (abs(c*y-s*x) <= .61)
    mask |= binary_dilation(robot, np.ones((3, 3)))
    mask[start] = True
    mask[[0, -1], :] = mask[:, [0, -1]] = False
    regions, _ = label(mask)
    return bool(regions[start] and regions[start] == regions[end])


def run(samples, out, scene, count, goal=None, roi=(-10., -10., 10., 10.), reference=None,
        *, adaptive=False, iterations=0, clear_boundary=False):
    out.mkdir(parents=True, exist_ok=False)
    xmin, ymin, xmax, ymax = roi
    axis = (np.arange(SIZE) + .5 - SIZE/2)*STEP
    region = np.outer((axis >= ymin) & (axis < ymax), (axis >= xmin) & (axis < xmax))
    if not region.any() or min(xmin, ymin) < -HALF or max(xmax, ymax) > HALF:
        raise ValueError('Invalid odom ROI')
    if reference is not None and reference.shape != region.shape:
        raise ValueError('Reference must match odom raster')
    maps = {mode: make_map(scene, confirmations, adaptive=adaptive, iterations=iterations,
                           clear_boundary=clear_boundary and mode == "accumulated")
            for mode, confirmations in [('rolling', 0), ('accumulated', count)]}
    surface = ElevationMap(SIZE, STEP, .22)
    rows = []
    previous = {}
    for i, (stamp, raw, world, sensor, base) in enumerate(samples):
        t, q = base.translation, base.rotation
        origin = np.array([t.x, t.y, t.z])
        yaw = np.arctan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        valid = maps['rolling'].valid_returns(raw)
        short = np.isfinite(raw).all(axis=1) & (raw != 0).any(axis=1) & ~valid
        surface.update(world[valid], stamp/1e9, (sensor.x, sensor.y, sensor.z), height_only=True)
        for mode, mapper in maps.items():
            _, usable = mapper.update(world, raw, origin, stamp)
            values = mapper.history.residual if mapper.history else mapper.project_global(mapper.memory, np.nan)
            before = mbf_costs(values + mapper.offset, mapper.thresholds)
            after, _ = mapper.mbf_layers(mapper.inflated)
            known = np.isfinite(values)
            row = dict(stamp_ns=stamp, short_returns=int(short.sum()), mode=mode, usable=int(usable), known=int(known.sum()),
                       coverage=float(known[region].mean()), lethal_before=int((before == 254).sum()),
                       lethal_after=int((after == 254).sum()))
            if adaptive:
                row['csf_steps'] = mapper.stop.steps if mapper.stop else 0
                row['csf_reason'] = mapper.stop.reason if mapper.stop else 'skipped'
            if goal is not None:
                end = cell(goal)
                inside = all(0 <= v < SIZE for v in end)
                row['goal_cost_before'] = int(before[end]) if inside else None
                row['goal_cost_after'] = int(after[end]) if inside else None
                row['connected_before'] = connected(before, origin[:2], yaw, goal)
                row['connected_after'] = connected(after, origin[:2], yaw, goal)
            if reference is not None:
                mask = known & region & np.isfinite(reference) & np.isfinite(surface.seen)
                row['reference_cells'] = int(mask.sum())
                row['rmse_m'] = float(np.sqrt(np.mean((surface.height[mask]-reference[mask])**2))) if mask.any() else None
            rows.append(row)
            if i == 0:
                np.savez_compressed(out / f'{mode}_first.npz', before=before, after=after)
            previous[mode] = (before, after)
    if not rows:
        raise ValueError('No scans with usable TF')
    with (out / 'coverage.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    maps['accumulated'].history.save(out / 'history.npz', surface)
    fig = Figure(figsize=(10, 8), constrained_layout=True)
    axes = fig.subplots(2, 2)
    fig.suptitle('Стоимость в odom    /    серый — нет данных, жёлтый — свободно, красный — запрет')
    for pair, (mode, layers) in zip(axes, previous.items()):
        np.savez_compressed(out / f'{mode}_last.npz', before=layers[0], after=layers[1])
        for ax, data, title in zip(pair, layers, ('до расширения', 'после расширения')):
            ax.set_facecolor('#ced4de')
            ax.imshow(np.ma.masked_equal(data, 255), vmin=0, vmax=254, cmap='YlOrRd',
                      origin='lower', extent=(-HALF, HALF, -HALF, HALF), interpolation='nearest')
            ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), title=f'{mode} · {title}', xlabel='X, м', ylabel='Y, м')
    fig.savefig(out / 'maps.png', dpi=140)
    trends = Figure(figsize=(9, 5), constrained_layout=True)
    cover, blocked = trends.subplots(2, 1, sharex=True)
    for mode in maps:
        series = [r for r in rows if r['mode'] == mode]
        time = [(r['stamp_ns'] - rows[0]['stamp_ns'])/1e9 for r in series]
        cover.plot(time, [100*r['coverage'] for r in series], marker='.', label=mode)
        blocked.plot(time, [r['lethal_after'] for r in series], label=mode)
    cover.set_ylabel('Обследовано в области, %')
    cover.legend()
    blocked.set(xlabel='Время сканов, с', ylabel='Запреты на всей карте')
    trends.savefig(out / 'coverage.png', dpi=140)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--scene', choices=['easy','medium','hard'], default='easy')
    parser.add_argument('--csf-clear-boundary', action='store_true')
    parser.add_argument('--csf-adaptive', action='store_true')
    parser.add_argument('--csf-iterations', type=int, default=0)
    parser.add_argument('--clear', type=int, default=3, choices=range(1, 256), metavar='N')
    parser.add_argument('--goal', nargs=2, type=float)
    parser.add_argument('--roi', nargs=4, type=float, default=(-10., -10., 10., 10.))
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    stats = dict(missing_tf=0, repeated_or_zero=0)
    rows = run(observations(args.bag, stats), args.output, args.scene, args.clear, args.goal,
               args.roi, np.load(args.reference) if args.reference else None,
               adaptive=args.csf_adaptive, iterations=args.csf_iterations, clear_boundary=args.csf_clear_boundary)
    stats.update(scene=args.scene, clear_boundary=args.csf_clear_boundary, adaptive=args.csf_adaptive, iterations=args.csf_iterations,
                 clear=args.clear, goal=args.goal, roi=args.roi, scans=len(rows)//2)
    (args.output / 'run.json').write_text(json.dumps(stats, indent=2))
    print(stats)
