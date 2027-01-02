"""One-factor-at-a-time TEB graph experiments with a mandatory unmodified control."""
import csv
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from turn_replay import capture


def run(binary, data, mode, period):
    result = subprocess.run([binary, '1', str(period)], input=data, text=True,
                            env=dict(os.environ, TEB_GRAPH_PROBE=mode), capture_output=True)
    if result.returncode and not (period and result.stderr.rstrip().endswith(
            'Goal not reached within sample budget')):
        raise RuntimeError(result.stderr[-500:])
    return result.stdout.splitlines(), result.returncode


def experiment(stock, probe, folder):
    route, recorded, data = capture(folder)
    for period in (0., .0625):
        original = run(stock, data, 'base', period)
        for mode in ('base', 'cold', 'no_time', 'no_length', 'no_via'):
            lines, status = run(probe, data, mode, period)
            if mode == 'base' and (lines, status) != original:
                raise ValueError('Control differs from stock replay')
            if mode != 'base' and lines == original[0]:
                raise ValueError(f'No change from stock for {mode}')
            if not period and len(lines) != len(recorded):
                raise ValueError('Incomplete replay')
            rows = [np.fromstring(line, sep=' ') for line in lines]
            index = 2 if period else 4
            errors = [route.project(row[index:index+2])[1] for row in rows]
            yield [folder.name, period, mode, len(rows), sum(e > .19 for e in errors),
                   max(errors), sum(row[0] < 0 for row in rows), 1-status if period else '']


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('trial dt_s mode samples over max_m reverse reached'.split())
    for name in sys.argv[3:]:
        writer.writerows(experiment(*sys.argv[1:3], Path(name)))
