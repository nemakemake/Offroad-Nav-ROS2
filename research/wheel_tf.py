"""Compare integrated Twist, relative wheel rotations and base motion in ROS 2 bags."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from wheel_probe import WHEELS


def steps(q):
    r = Rotation.from_quat(q)
    return (r[1:] * r[:-1].inv()).as_rotvec()


def measure(folder, drive):
    from analyze_bag import messages, TOPICS, ns
    wheels = [name.replace('_joint', '_link') for name in WHEELS]
    tracks = {name: [] for name in wheels + ['base_link']}
    commands = []
    clock = None
    topics = {k: TOPICS[k] for k in ('/tf', '/clock', '/cmd_vel')}
    for topic, msg, _ in messages(folder/'bag', topics):
        if topic == '/clock':
            clock = ns(msg.clock)
        elif topic == '/cmd_vel':
            if clock is None:
                raise ValueError('No ROS clock')
            commands.append((clock, msg.linear.x, msg.angular.z))
        else:
            for t in msg.transforms:
                name = t.child_frame_id
                if name not in tracks:
                    continue
                parent = 'odom' if name == 'base_link' else name.replace('wheel', 'suspension')
                if t.header.frame_id != parent:
                    raise ValueError(parent)
                p, q = t.transform.translation, t.transform.rotation
                tracks[name].append((ns(t.header.stamp), p.x, p.y, p.z, q.x, q.y, q.z, q.w))
    base = np.asarray(tracks['base_link'])
    times = base[:, 0]
    if np.any(np.diff(times) <= 0):
        raise ValueError('TF clock reset')
    angles = []
    for name in wheels:
        a = np.asarray(tracks[name])
        if not np.array_equal(a[:, 0], times):
            raise ValueError('Unsynchronized wheel TF')
        delta = steps(a[:, 4:])
        if np.max(abs(delta[:, [0, 2]])) > .001 or np.max(abs(delta[:, 1])) >= np.pi/2:
            raise ValueError('Check axis or sampling')
        angles.append(delta[:, 1].sum())
    cmd = np.asarray(commands)
    if np.any(np.diff(cmd[:, 0]) < 0):
        raise ValueError('Command clock reset')
    dt = np.diff(np.clip(np.r_[cmd[:, 0], times[-1]], times[0], times[-1]))/1e9
    v, w = dt @ cmd[:, 1:]
    turn = drive['gain'] * drive['wheelDistance'] * w / 2
    ideal = np.array([v-turn, v+turn]) / drive['wheelRadius']
    left, right = np.mean(np.reshape(angles, (2, 2)), axis=0)
    radius = drive['front_left_radius']
    r = Rotation.from_quat(base[:, 4:])
    forward = r[:-1].inv().apply(np.diff(base[:, 1:4], axis=0))[:, 0].sum()
    yaw = np.diff(np.unwrap(r.as_euler('ZYX')[:, 0])).sum()
    print(folder.name, len(times), np.round([v, w, *ideal, left, right,
          radius*(left+right)/2, forward, radius*(right-left)/drive['front_track'], yaw], 4))


if __name__ == '__main__':
    from audit_drive import drive
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    model = drive(Path(__file__).resolve().parents[1]/'assets/easy_jazzy.usd')
    print('run frames cmd_m cmd_rad ideal_L_rad ideal_R_rad TF_L_rad TF_R_rad roll_m base_m roll_rad yaw_rad')
    for folder in parser.parse_args().folders:
        measure(folder, model)
