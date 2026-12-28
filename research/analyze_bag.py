"""Read a Jazzy rosbag2 offline. No ROS node, replay or command publishing."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np
import rosbag2_py as bag
from rclpy.duration import Duration
from rclpy.serialization import deserialize_message
from rclpy.time import Time
from rosidl_runtime_py.utilities import get_message
from sensor_msgs_py.point_cloud2 import dtype_from_fields
from tf2_py import BufferCore

CLOUD = '/ouster/points'
ODOM = '/imu/odometry'
TOPICS = {CLOUD: 'sensor_msgs/msg/PointCloud2', ODOM: 'nav_msgs/msg/Odometry',
          '/ouster/imu': 'sensor_msgs/msg/Imu', '/clock': 'rosgraph_msgs/msg/Clock',
          '/cmd_vel': 'geometry_msgs/msg/Twist', '/tf': 'tf2_msgs/msg/TFMessage',
          '/tf_static': 'tf2_msgs/msg/TFMessage'}


def ns(t):
    return t.sec * 10**9 + t.nanosec


def timing(times):
    gaps = np.diff(np.asarray(times, dtype=np.int64))
    resets = int((gaps < 0).sum())
    span = (times[-1] - times[0]) / 1e9 if times and not resets else None
    return dict(count=len(times), span_s=span, hz=len(gaps)/span if span else None,
                repeats=int((gaps == 0).sum()), backwards=resets,
                median_ms=float(np.median(gaps)/1e6) if gaps.size and not resets else None)


def cloud_xyz(msg):
    n = msg.width * msg.height
    xyz = np.empty((0, 3))
    if n:
        if msg.row_step < msg.point_step * msg.width or len(msg.data) < msg.row_step * msg.height:
            raise ValueError('Truncated PointCloud2 or invalid row_step')
        dtype = dtype_from_fields(msg.fields, point_step=msg.point_step)
        grid = np.ndarray((msg.height, msg.width), dtype=dtype.newbyteorder('>' if msg.is_bigendian else '<'),
                          buffer=msg.data, strides=(msg.row_step, msg.point_step))
        xyz = np.stack([grid[k] for k in 'xyz'], axis=-1).reshape(-1, 3).astype(float)
    return xyz


def cloud_stats(msg):
    xyz = cloud_xyz(msg)
    n = len(xyz)
    finite = np.isfinite(xyz).all(axis=1)
    zero = (xyz == 0).all(axis=1)
    good = xyz[finite & ~zero]
    ranges = np.linalg.norm(good, axis=1)
    unique = len(np.unique(good, axis=0))
    return dict(points=n, nonfinite=int((~finite).sum()), zero=int(zero.sum()),
                valid=len(good), unique=unique, duplicates=len(good)-unique,
                min_m=float(ranges.min()) if len(good) else None,
                max_m=float(ranges.max()) if len(good) else None)


def messages(path, topics):
    reader = bag.SequentialReader()
    storage = {'.mcap': 'mcap', '.db3': 'sqlite3'}.get(path.suffix, '') if path.is_file() else ''
    reader.open(bag.StorageOptions(uri=str(path), storage_id=storage), bag.ConverterOptions('', ''))
    types = {}
    for meta in reader.get_all_topics_and_types():
        if meta.name in topics:
            if meta.type != topics[meta.name] or meta.serialization_format != 'cdr':
                raise ValueError(f'Unexpected type or serialization on {meta.name}: {meta.type}')
            types[meta.name] = get_message(meta.type)
    if not types:
        raise ValueError('No Offroad topics')
    reader.set_filter(bag.StorageFilter(topics=list(types)))
    while reader.has_next():
        topic, data, stamp = reader.read_next()
        yield topic, deserialize_message(data, types[topic]), stamp


def analyze(path, motion=None):
    tf = BufferCore(Duration(seconds=2**31))
    counts = Counter()
    clocks, received, scans, odom_times = [], [], [], []
    distance = 0.
    previous = None
    commands = 0
    frames = Counter()
    for topic, msg, stamp in messages(path, TOPICS):
        counts[topic] += 1
        if topic == '/clock':
            clocks.append(ns(msg.clock))
            received.append(stamp)
        elif topic in ('/tf', '/tf_static'):
            for transform in msg.transforms:
                if topic == '/tf':
                    tf.set_transform(transform, 'bag')
                else:
                    tf.set_transform_static(transform, 'bag')
        elif topic == CLOUD:
            scans.append(dict(record_ns=stamp, stamp_ns=ns(msg.header.stamp),
                              frame=msg.header.frame_id, **cloud_stats(msg)))
        elif topic == ODOM:
            p = msg.pose.pose.position
            xy = (p.x, p.y)
            if not all(map(math.isfinite, xy)):
                raise ValueError('Nonfinite odometry')
            odom_times.append(ns(msg.header.stamp))
            frames[(msg.header.frame_id, msg.child_frame_id)] += 1
            if previous is not None:
                distance += math.dist(xy, previous)
            previous = xy
            if motion is not None:
                motion.append((stamp, topic, odom_times[-1], *xy, msg.twist.twist.linear.x,
                               msg.twist.twist.angular.z))
        elif topic == '/cmd_vel':
            if motion is not None:
                motion.append((stamp, topic, '', '', '', msg.linear.x, msg.angular.z))
            commands += int(bool(msg.linear.x or msg.angular.z))
    sim, rec = timing(clocks), timing(received)
    header = timing([s['stamp_ns'] for s in scans])
    reset = bool(sim['backwards'] or header['backwards'])
    for scan in scans:
        stamp = Time(nanoseconds=scan['stamp_ns'])
        for frame in ('os_sensor', 'base_link'):
            scan['tf_' + frame] = None if reset or not stamp.nanoseconds else bool(
                tf.can_transform_core('odom', frame, stamp)[0])
    totals = {key: sum(s[key] for s in scans)
              for key in ('points', 'valid', 'nonfinite', 'zero', 'duplicates', 'unique')}
    report = dict(messages={key: counts[key] for key in TOPICS},
                  missing=[k for k in TOPICS if not counts[k]], clock=sim, clock_record=rec,
                  sim_per_record=sim['span_s']/rec['span_s'] if rec['span_s'] and sim['span_s'] else None,
                  scan_header=header, scan_record=timing([s['record_ns'] for s in scans]),
                  scan_frames=dict(Counter(s['frame'] for s in scans)), totals=totals,
                  zero_stamps=sum(not s['stamp_ns'] for s in scans),
                  tf_checked=sum(s['tf_os_sensor'] is not None for s in scans),
                  tf_both=sum(bool(s['tf_os_sensor'] and s['tf_base_link']) for s in scans),
                  nonzero_commands=commands, odom_header=timing(odom_times))
    report['odom_xy_m'] = distance if (len(odom_times) > 1 and not sim['backwards']
        and not report['odom_header']['backwards'] and set(frames) == {('odom','base_link')}) else None
    return report, scans


def plot(output, scans, motion, report):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(11, 7), constrained_layout=True)
    (time_ax, xyz_ax), (path_ax, speed_ax) = fig.subplots(2, 2)
    for k, label in [('stamp_ns', 'Скан'), ('record_ns', 'Запись')]:
        time_ax.plot(np.diff([s[k] for s in scans])/1e6, label=label)
    time_ax.axhline(100, ls=':', c='black', label='10 Гц')
    time_ax.set(xlabel='Номер интервала', ylabel='Интервал, мс')
    time_ax.legend()
    for k, label in [('points', 'Всего'), ('valid', 'Валидные'), ('unique', 'Уникальные XYZ')]:
        xyz_ax.plot([s[k] for s in scans], label=label)
    xyz_ax.set(xlabel='Номер сообщения', ylabel='Число точек')
    xyz_ax.legend()
    if report['odom_xy_m'] is not None:
        path_ax.plot(*zip(*[r[3:5] for r in motion if r[1] == ODOM]))
        path_ax.set_aspect('equal', adjustable='datalim')
    path_ax.set(xlabel='X odom, м', ylabel='Y odom, м')
    for topic in (ODOM, '/cmd_vel'):
        rows = [r for r in motion if r[1] == topic]
        if rows:
            speed_ax.plot([(r[0]-motion[0][0])/1e9 for r in rows], [r[5] for r in rows],
                          label=topic, marker='.' if len(rows) == 1 else None)
    if motion:
        speed_ax.legend()
    speed_ax.set(xlabel='Время записи от первого сообщения движения, с', ylabel='Скорость X, м/с')
    fig.savefig(output / 'diagnostics.png', dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plot', action='store_true', help='Save diagnostics.png with matplotlib')
    parser.add_argument('bag', type=Path)
    parser.add_argument('output', type=Path, help='New results directory')
    args = parser.parse_args()
    motion = []
    report, scans = analyze(args.bag, motion)
    args.output.mkdir(parents=True, exist_ok=False)
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.output / 'summary.json').write_text(text + '\n')
    with (args.output / 'scans.csv').open('w', newline='') as stream:
        if scans:
            writer = csv.DictWriter(stream, fieldnames=list(scans[0]))
            writer.writeheader()
            writer.writerows(scans)
    with (args.output / 'motion.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['record_ns', 'topic', 'stamp_ns', 'x_m', 'y_m', 'vx_m_s', 'wz_rad_s'])
        writer.writerows(motion)
    if args.plot and scans:
        plot(args.output, scans, motion, report)
    print(text)
    if not scans or not report['totals']['valid']:
        raise SystemExit('No usable XYZ points')


if __name__ == '__main__':
    main()
