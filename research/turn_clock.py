"""Paired offline TEB replays. Only the recovery clock and first measured yaw rate vary."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from teb_inputs import commands
from turn_replay import capture


def trace(binary, data, period, stamps=None, mode="base", detector=False):
    args = [binary, '1', str(period), '2', '0.1']
    if stamps is not None:
        args.append('--detector' if detector else '--timed')
        lines = data.splitlines()
        for i, t in enumerate(stamps, -len(stamps)):
            lines[i] += f' {t}'
        data = '\n'.join(lines)+'\n'
    p = subprocess.run(args, text=True, input=data, capture_output=True,
                       env=dict(os.environ, TEB_GRAPH_PROBE=mode))
    if p.returncode and not (period and p.stderr.endswith('Goal not reached within sample budget\n')):
        raise RuntimeError(p.stderr[-500:])
    rows = [np.fromstring(line, sep=' ') for line in p.stdout.splitlines()]
    states = [line.split()[1:] for line in p.stderr.splitlines() if line.startswith('preferred ')]
    if stamps is not None and len(states) != len(rows):
        raise ValueError('Missing preference trace')
    return rows, states, p.returncode


def replay(binary, data, period, stamps=None, mode="base"):
    rows, states, status = trace(binary, data, period, stamps, mode)
    turns = [state[0] for state in states]
    if stamps is not None and len(set(turns)) != 1:
        raise ValueError('Missing or changing preference')
    return rows, turns[0] if turns else 'none', status


def identical(a, b):
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def experiment(binary, folder, probe):
    route, recorded, original = capture(folder)
    times = np.rint(np.array([t for t, _, _ in commands(folder)][:-1])*1e9).astype(np.int64)
    if len(times) != len(recorded) or np.any(np.diff(times) < 0):
        raise ValueError('Command clock mismatch')
    threshold = 10_000_000_000
    for period in (0., .0625):
        elapsed = (np.arange(len(times))*62_500_000 if period else times-times[0])
        for rate in ('measured', '0', '-0.000001', '0.000001'):
            lines = original.splitlines()
            first = lines[-len(times)].split()
            if rate != 'measured':
                first[-1] = rate
                lines[-len(times)] = ' '.join(first)
            data = '\n'.join(lines)+'\n'
            earlier, direction, status = replay(binary, data, period, elapsed+threshold-1)
            if direction != 'none':
                raise ValueError('Premature preference')
            if rate == 'measured':
                base = replay(binary, data, period)
                if base[2] != status or not identical(base[0], earlier):
                    raise ValueError('Unstamped control differs')
            for offset in (-1, 0):
                rows, turn, code = ((earlier, direction, status) if offset < 0 else
                                    replay(binary, data, period, elapsed+threshold))
                expected = 'left' if float(first[-1]) > 0 else 'right'
                if offset == 0 and turn != expected:
                    raise ValueError('Unexpected direction')
                if not period and len(rows) != len(times):
                    raise ValueError('Incomplete replay')
                control = ''
                if probe and offset == 0:
                    # Same start, same velocity, same branch. Omit only the preference edges.
                    for mode, target, result in [('base', rows, code), ('no_preference', earlier, status)]:
                        check, selected, rc = replay(probe, data, period, elapsed+threshold, mode)
                        if selected != turn or rc != result or not identical(check, target):
                            raise ValueError(f'Graph control failed: {folder} {period} {rate} {mode}')
                    control = 'match'
                xy = 2 if period else 4
                errors = [route.project(row[xy:xy+2])[1] for row in rows]
                delta = np.array([abs(a[:2]-b[:2]) for a,b in zip(rows, earlier)])
                if np.any(delta[0]):
                    raise ValueError('Preference applied before first successful plan')
                yield [folder.name, period, rate, first[-1], threshold+offset, turn, len(rows),
                       sum(e>.19 for e in errors), max(errors), sum(row[0]<0 for row in rows),
                       int(not code) if period else '', '' if period else sum((delta>1e-5).any(axis=1)),
                       '' if period else max(delta[:,1]), control]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary')
    parser.add_argument('folders', nargs='+', type=Path)
    parser.add_argument('--probe')
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('trial dt_s rate first_w start_ns preference samples over max_m reverse reached changed max_dw graph_control'.split())
    for folder in args.folders:
        writer.writerows(experiment(args.binary, folder, args.probe))
