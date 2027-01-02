"""Cross-check instrumented Controller::compute against ROS 1 in the common odom frame."""
import csv
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from analyze_bag import messages, ns, TOPICS
from turn_replay import capture


def reference(path, robot, radius):
    # teb_local_planner_ros.cpp: pruneGlobalPlan, transformGlobalPlan
    delta = path[:, :2] - robot[:2]
    sq = (delta**2).sum(axis=1)
    first = next((i for i, d in enumerate(sq) if d < 1.), 0)
    path, sq = path[first:], sq[first:]
    best, start = 1e10, 0
    for j, d in enumerate(sq):
        if best < .05 and d > best:
            break
        if d < best:
            best, start = d, j
    length, goal = 0., start-1
    while goal+1 < len(path) and best <= radius**2 and length <= 2.:
        goal += 1
        best = sq[goal]
        if goal:
            length += math.dist(path[goal-1, :2], path[goal, :2])
    if goal < start:
        start = goal = len(path)-1
    local = path[start:goal+1].copy()
    via, prev = [], local[0, :2]
    for point in local[1:, :2]:
        if math.dist(point, prev) >= .1:
            prev = point.copy()
            via.append(prev)
    terminal = goal > len(path)-5
    if terminal:
        local[-1, 2] = path[-1, 2]
    else:
        dx, dy = np.diff(path[goal:goal+4, :2], axis=0).T
        a = np.arctan2(dy, dx)
        local[-1, 2] = np.arctan2(np.sin(a).sum(), np.cos(a).sum())
    return path, np.vstack((robot, local[1:] if len(local)>1 else local)), via, terminal


def poses(lines):
    a = np.loadtxt(lines, ndmin=2)
    x, y, qx, qy, qz, qw = a[:, :6].T
    return np.column_stack((x, y, np.arctan2(2*(qw*qz+qx*qy), qw**2+qx**2-qy**2-qz**2)))


def commands(folder):
    key = '/mbf_simple_server/cmd_vel'
    clock = None
    for topic, msg, _ in messages(folder/'bag', {key: 'geometry_msgs/msg/TwistStamped',
                                                 '/clock': TOPICS['/clock']}):
        if topic == '/clock':
            clock = ns(msg.clock)*1e-9
        else:
            yield clock, msg.twist.linear.x, msg.twist.angular.z


def audit(folder, stock, probe):
    route, recorded, data = capture(folder)
    lines = data.splitlines()
    n, w, h, resolution = map(float, lines[0].split()[:4])
    pos = 1+int(h)
    path = poses(lines[pos:pos+int(n)])
    robots = poses(lines[pos+int(n):])
    baseline = subprocess.check_output([stock, '1'], input=data, text=True)
    replay = subprocess.run([probe, '1'], input=data, capture_output=True, text=True, check=True)
    if baseline != replay.stdout:
        raise ValueError('Instrumented output differs')
    traces = [np.fromstring(line[6:], sep=' ') for line in replay.stderr.splitlines()
              if line.startswith('INPUT ')]
    cmd = np.array(list(commands(folder)))
    if len(cmd) != len(robots)+1 or np.any(cmd[-1, 1:]):
        raise ValueError('Expected one final stop')
    _, _, aligned = capture(folder, match_xy=True)
    alternative = subprocess.check_output([stock, '1'], input=aligned, text=True)
    alt_cmd = np.array([np.fromstring(line, sep=' ')[:2] for line in alternative.splitlines()])
    alt_err = np.abs(alt_cmd-cmd[:-1, 1:])
    changed = sum(a != b for a,b in zip(lines, aligned.splitlines(), strict=True))
    records = []
    for robot, trace, line, actual in zip(robots, traces, baseline.splitlines(), cmd[:-1], strict=True):
        path, local, via, terminal = reference(path, robot, .85*max(w,h)*resolution/2)
        np.testing.assert_allclose(trace[:6], [len(path), len(local), len(via), .3, .1, 1])
        stop = 6+local.size+2*len(via)
        np.testing.assert_allclose(trace[6:stop], np.r_[local.ravel(), np.ravel(via)], atol=1e-9, rtol=0)
        dt = trace[stop:]
        row = np.fromstring(line, sep=' ')
        if len(dt)*2+4 != len(row) or not np.all(np.isfinite(dt) & (dt>0)):
            raise ValueError('Bad band timing')
        records.append([len(path), len(local), len(via), terminal, local[-1,2], dt[0],
                        *abs(actual[1:]-row[:2])])
    left, window, via, terminal, yaw, dt, dv, dw = np.array(records).T
    periods = np.diff(cmd[:-1, 0])
    over = np.array([route.project(band[1])[1] > .19 for band in recorded])
    different = (dv>1e-5)|(dw>1e-5)
    return [folder.name, len(records), int(n-left[-1]), int(min(window)), int(max(window)),
            int(min(via)), int(max(via)), int(sum(terminal)), *np.degrees([min(yaw), max(yaw)]),
            *np.percentile(dt, [0,50,100]), *np.percentile(periods, [50,95]), max(dv), max(dw),
            sum(different), changed, sum(np.any(alt_err>1e-5, axis=1)), sum(over),
            sum(over & different), np.median(dt[over]), np.median(dt[~over])]


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('trial samples pruned min_local max_local min_via max_via terminal min_deg max_deg dt_min dt_median dt_max clock_median clock_p95 max_dv max_dw cmd_changed replaced_velocity alt_changed over over_changed dt_over dt_inside'.split())
    for name in sys.argv[3:]:
        writer.writerow(audit(Path(name), *sys.argv[1:3]))
