"""Integration tests with real rosbag2 storage and synthetic ROS messages."""
import json
import struct
import subprocess
import sys

import pytest
import rosbag2_py as bag
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.serialization import serialize_message
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, PointCloud2, PointField
from tf2_msgs.msg import TFMessage

import analyze_bag as lab


def cloud():
    msg = PointCloud2(height=2, width=3, point_step=12, row_step=40, is_bigendian=True)
    msg.fields = [PointField(name=k, offset=i*4, datatype=PointField.FLOAT32, count=1)
                  for i, k in enumerate('xyz')]
    msg.data = struct.pack('>9f4x9f4x', 3, 4, 0, 3, 4, 0, 0, 0, 0,
                           float('nan'), 1, 0, 0, 0, float('inf'), 1, 0, 0)
    msg.header.frame_id = 'os_sensor'
    return msg


def record(path, storage, reset=False):
    writer = bag.SequentialWriter()
    writer.open(bag.StorageOptions(uri=str(path), storage_id=storage), bag.ConverterOptions('', ''))
    for i, (name, kind) in enumerate(lab.TOPICS.items()):
        writer.create_topic(bag.TopicMetadata(id=i+1, name=name, type=kind, serialization_format='cdr'))

    def emit(name, msg):
        writer.write(name, serialize_message(msg), received)

    for i in range(17):
        received = 10**10 + i*62500000
        stamp = Time(nanoseconds=10**9 + (i % 10 if reset else i)*100000000).to_msg()
        emit('/clock', Clock(clock=stamp))
        msg = cloud()
        msg.header.stamp = stamp
        emit(lab.CLOUD, msg)
        emit('/ouster/imu', Imu())
        odom = Odometry(child_frame_id='base_link')
        odom.header.frame_id = 'odom'
        odom.header.stamp = stamp
        odom.pose.pose.position.x = i/2
        emit(lab.ODOM, odom)
        t = TransformStamped(header=odom.header, child_frame_id='base_link')
        t.transform.rotation.w = 1.
        emit('/tf', TFMessage(transforms=[t]))
        if i == 0:
            t.header.frame_id = 'base_link'
            t.child_frame_id = 'os_sensor'
            emit('/tf_static', TFMessage(transforms=[t]))
            cmd = Twist()
            cmd.linear.x = .5
            emit('/cmd_vel', cmd)
    writer.close()


@pytest.mark.parametrize('storage', ['mcap', 'sqlite3'])
def test_record(tmp_path, storage):
    path = tmp_path / 'bag'
    record(path, storage)
    out = tmp_path / 'analysis'
    subprocess.run([sys.executable, lab.__file__, path, out, '--plot'], check=True)
    r = json.loads((out / 'summary.json').read_text())
    assert (out / 'diagnostics.png').stat().st_size > 10000
    assert len((out / 'motion.csv').read_text().splitlines()) == 19
    assert not r['missing']
    assert r['scan_header']['hz'] == 10 and r['scan_record']['hz'] == 16
    assert r['sim_per_record'] == 1.6
    assert r['tf_both'] == r['tf_checked'] == 17
    assert r['odom_xy_m'] == 8 and r['nonzero_commands'] == 1
    assert len((out / 'scans.csv').read_text().splitlines()) == 18
    assert lab.analyze(next(path.glob('*.' + ('db3' if storage == 'sqlite3' else 'mcap'))))[0] == r


def test_reset(tmp_path):
    record(tmp_path / 'bag', 'mcap', reset=True)
    r, _ = lab.analyze(tmp_path / 'bag')
    assert r['tf_checked'] == 0 and r['odom_xy_m'] is None
    assert r['scan_header']['hz'] is None and r['clock']['backwards'] == 1


def test_layout():
    msg = cloud()
    assert lab.cloud_stats(msg) == dict(points=6, valid=3, duplicates=1, unique=2, nonfinite=2,
                                        zero=1, min_m=1., max_m=5.)
    msg.row_step = 30
    with pytest.raises(ValueError):
        lab.cloud_stats(msg)


def test_timing():
    assert lab.timing([])['hz'] is None
    assert lab.timing([1, 1])['repeats'] == 1
    assert lab.timing([2, 1])['hz'] is None


def test_full_size():
    import numpy as np
    from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
    from std_msgs.msg import Header
    points = np.zeros((131072, 3), dtype=np.float32)
    points[:, 0] = np.arange(1, 131073)
    stats = lab.cloud_stats(create_cloud_xyz32(Header(), points))
    assert stats['valid'] == stats['unique'] == 131072


def test_partial(tmp_path):
    writer = bag.SequentialWriter()
    path = tmp_path / 'partial'
    writer.open(bag.StorageOptions(uri=str(path), storage_id='mcap'), bag.ConverterOptions('', ''))
    writer.create_topic(bag.TopicMetadata(id=1, name=lab.CLOUD, type=lab.TOPICS[lab.CLOUD],
                                          serialization_format='cdr'))
    writer.write(lab.CLOUD, serialize_message(cloud()), 1)
    writer.close()
    r, scans = lab.analyze(path)
    assert len(r['missing']) == 6 and r['zero_stamps'] == 1
    assert scans[0]['tf_os_sensor'] is None and r['sim_per_record'] is None


@pytest.mark.parametrize('fault', ['none', 'gap', 'moving', 'command', 'cancel'])
def test_arrival(tmp_path, monkeypatch, fault):
    import check_arrival
    (tmp_path/'move.json').write_text(json.dumps({
        'status': 5 if fault == 'cancel' else 4, 'result': {'outcome': 0}}))
    pose = dict(position=dict(x=0, y=0), orientation=dict(x=0, y=0, z=0, w=1))
    (tmp_path/'path.json').write_text(json.dumps(dict(request=dict(
        target_pose=dict(header=dict(frame_id='odom'), pose=pose)))))
    (tmp_path/'monitor.csv').write_text('clock\n1.0\n')

    def stream(*args):
        cmd = Twist()
        if fault == 'command':
            cmd.linear.x = .1
        yield '/cmd_vel', cmd, 0
        for i in range(61):
            if fault == 'gap' and 43 < i < 50:
                continue
            msg = Odometry()
            msg.header.frame_id = 'odom'
            msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(i*50000000, 10**9)
            msg.pose.pose.orientation.w = 1.
            if fault == 'moving':
                msg.twist.twist.linear.x = .2
            yield '/imu/odometry', msg, i

    monkeypatch.setattr(check_arrival, 'messages', stream)
    assert check_arrival.check(tmp_path)['passed'] == (fault == 'none')
