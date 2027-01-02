"""Compare the Barakuda forced flag with FailureDetector on paired offline inputs."""
import csv
from pathlib import Path
import sys

import numpy as np
from teb_inputs import commands
from turn_clock import capture, identical, trace


def experiment(binary, folder):
    route, recorded, original = capture(folder)
    times = np.rint(np.array([t for t, _, _ in commands(folder)][:-1])*1e9).astype(np.int64)
    if len(times) != len(recorded) or np.any(np.diff(times) < 0):
        raise ValueError('Command clock mismatch')
    for period in (0., .0625):
        elapsed = np.arange(len(times))*62_500_000 if period else times-times[0]
        for rate in ('measured', '0', '-0.000001', '0.000001'):
            lines = original.splitlines()
            if rate != 'measured':
                lines[-len(times)] = lines[-len(times)].rsplit(' ', 1)[0]+' '+rate
            data = '\n'.join(lines)+'\n'
            for start in (times[0], 9_999_999_999, 10_000_000_000):
                for detector in (False, True):
                    rows, states, status = trace(binary, data, period, start+elapsed, detector=detector)
                    if not period and len(rows) != len(recorded):
                        raise ValueError('Incomplete replay')
                    detected = [i+1 for i, (_, flag) in enumerate(states) if int(flag)]
                    if detected and detected[0] < 60:
                        raise ValueError('Trigger before half window')
                    preferences = [direction for direction, _ in states]
                    if not detector:
                        reference = rows
                    xy = 2 if period else 4
                    errors = [route.project(row[xy:xy+2])[1] for row in rows]
                    yield [folder.name, period, rate, start, 'detector' if detector else 'forced',
                           len(rows), len(detected), detected[0] if detected else '',
                           preferences.count('left'), preferences.count('right'),
                           sum(e > .19 for e in errors), max(errors), sum(row[0]<0 for row in rows),
                           1-status if period else '', int(identical(reference, rows))]


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('trial dt_s rate start_ns mode samples detected first_detection left right over max_m reverse reached same_as_forced'.split())
    for name in sys.argv[2:]:
        writer.writerows(experiment(sys.argv[1], Path(name)))
