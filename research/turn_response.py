"""Offline Barakuda turn diagnostics using logged plans, wheels and synchronized odometry."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation
from analyze_bag import messages, ns, TOPICS, ODOM
from audit_drive import drive
from route_guard import Route
from turn_replay import capture, report
from wheel_probe import WHEELS


def rolling(wheels, radius, track):
    """No-slip differential-drive reference for measured FL, FR, RL, RR rates."""
    left, right = np.asarray(wheels).reshape(-1, 2, 2).mean(axis=1).T
    return np.column_stack((radius*(left+right)/2, radius*(right-left)/track))


def body_motion(states, times):
    if np.any(np.diff(states[:, 0]) <= 0) or np.any(np.diff(times) <= 0):
        raise ValueError('Non-monotonic clock')
    if times[0] < states[0, 0] or times[-1] > states[-1, 0]:
        raise ValueError('Wheel interval outside odometry')
    x, y, yaw = [np.interp(times, states[:, 0], v)
                 for v in (states[:, 1], states[:, 2], np.unwrap(states[:, 3]))]
    mid = (yaw[:-1]+yaw[1:])/2
    forward = np.diff(x)*np.cos(mid)+np.diff(y)*np.sin(mid)
    lateral = -np.diff(x)*np.sin(mid)+np.diff(y)*np.cos(mid)
    return forward.sum(), lateral.sum(), yaw[-1]-yaw[0]


def split_error(route, states):
    """Signed distance to the final straight section, positive toward the final offset."""
    progress = np.array([route.project(p)[0] for p in states[:, 1:3]])
    idx = np.searchsorted(route.offset, progress[-1], side='right')-1
    if idx < 0:
        raise ValueError('Before start')
    axis = route.axes[idx]
    while idx and np.allclose(route.axes[idx-1], axis):
        idx -= 1
    first = np.flatnonzero(progress >= route.offset[idx])[0]
    xy = states[first:, 1:3]
    yaw = np.unwrap(states[first:, 3])
    heading = np.arctan2(axis[1], axis[0])
    normal = np.array([-axis[1], axis[0]])
    normal *= np.sign((xy[-1]-route.starts[idx]) @ normal) or 1
    initial = (xy[0]-route.starts[idx]) @ normal
    mid = (yaw[:-1]+yaw[1:])/2
    unit = np.column_stack((np.cos(mid), np.sin(mid)))
    delta = np.diff(xy, axis=0)
    longitudinal = unit * (delta*unit).sum(axis=1, keepdims=True)
    along = longitudinal.sum(axis=0) @ normal
    across = (delta-longitudinal).sum(axis=0) @ normal
    if abs(initial+along+across-route.project(xy[-1])[1])>1e-6:
        raise ValueError('Projection outside final section')
    return dict(angle_deg=np.degrees(heading), final_yaw_deg=np.degrees(yaw[-1]),
                entry_m=initial, from_forward_m=along, from_side_m=across)


def response(folder, model):
    plans, states, predictions = [], [], []
    topics = {k: 'nav_msgs/msg/Path' for k in ('/plan', '/teb_trajectory')}
    topics[ODOM] = TOPICS[ODOM]
    for topic, msg, _ in messages(folder/'bag', topics):
        if msg.header.frame_id != 'odom':
            raise ValueError('Expected odom')
        if topic == ODOM:
            p = msg.pose.pose
            q = p.orientation
            yaw = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_euler('ZYX')[0]
            states.append([ns(msg.header.stamp)*1e-9, p.position.x, p.position.y, yaw])
        elif topic == '/plan':
            plans.append(msg.poses)
        elif len(msg.poses) >= 2:
            predictions.append((states[-1][0], msg.poses[1].pose.position))
    def xy(plan):
        return [(p.pose.position.x, p.pose.position.y) for p in plan]
    if len(plans) != 2 or xy(plans[0]) != xy(plans[1]):
        raise ValueError('GetPath and active plan must match')
    route = Route(plans[1])
    event, = [json.loads(line.split(' ', 1)[1]) for line in
              (folder/'drive.log').read_text().splitlines() if line.startswith('guard_trip ')]
    with (folder/'wheels.jsonl').open() as stream:
        samples = [json.loads(line) for line in stream]
    if any(s['joints'] != WHEELS for s in samples):
        raise ValueError('Unexpected wheel order')
    time = np.array([s['time'] for s in samples])
    target = np.array([s['target'] for s in samples])
    output = np.array([s['command'] for s in samples])
    actual = np.array([s['actual'] for s in samples])
    states = np.array(states)
    start = time[np.flatnonzero(output.any(axis=1))[0]]
    end = min(time[-1], event['clock'], states[-1, 0])
    # Zero-order hold over the same physics interval for both wheel signals.
    dt = np.diff(np.clip(time, start, end))
    if dt.sum() <= 0 or np.any(dt < 0):
        raise ValueError('Invalid drive interval')
    stamps = np.r_[start, states[(states[:, 0]>start)&(states[:, 0]<end), 0], end]
    forward, lateral, yaw = body_motion(states, stamps)
    roll = lambda rates: dt @ rolling(rates[:-1], model['front_left_radius'], model['front_track'])
    wanted, measured = roll(target), roll(actual)
    errors = [(t, route.project([p.x, p.y])[1]) for t,p in predictions if t<=end+1e-6]
    crossings = [t for t, error in errors if error>.19]
    section = states[(states[:, 0]>=start)&(states[:, 0]<=end+1e-6)]
    if np.linalg.norm(section[-1, 1:3]-[event['x'],event['y']])>1e-5:
        raise ValueError('Guard pose mismatch')
    return dict(trial=folder.name, duration=end-start, points=len(plans[1]),
                **split_error(route, section),
                max_command_target_error=np.max(abs(output-target)),
                target_m=wanted[0], wheel_m=measured[0], forward_m=forward, lateral_m=lateral,
                target_rad=wanted[1], wheel_rad=measured[1], yaw_rad=yaw,
                stop_error_m=route.project([event['x'],event['y']])[1],
                next_over=len(crossings), max_next_m=max(e for _,e in errors),
                first_over_lead_s=end-crossings[0] if crossings else None)


def ideal(folder, binary):
    route, recorded, data = capture(folder)
    for weight in (1, 5):
        for dt in (0., .05, .0625, 1/15, 1/12):
            proc = subprocess.run([binary, str(weight), str(dt)], text=True,
                                  input=data, capture_output=True, check=True)
            rows = [np.fromstring(line, sep=' ') for line in proc.stdout.splitlines()]
            paths = [row[2:].reshape(-1, 2) for row in rows]
            errors = [route.project(p[0 if dt else 1])[1] for p in paths]
            yield dict(trial=folder.name, weight=weight, dt_s=dt, samples=len(rows),
                       max_error_m=max(errors), over=sum(e>.19 for e in errors),
                       reverse=sum(row[0]<0 for row in rows),
                       median_next_diff_m=None if dt else report(route, paths, recorded)[-1])


def write(path, records):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('folders', type=Path, nargs='+')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    model = drive(Path(__file__).resolve().parents[1]/'assets/easy_jazzy.usd')
    write(args.output/'drive.csv', [response(f, model) for f in args.folders])
    write(args.output/'sweep.csv', [row for f in args.folders for row in ideal(f, args.binary)])
