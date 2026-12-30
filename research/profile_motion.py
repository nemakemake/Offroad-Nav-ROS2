"""Profile adaptive mapping in recorded order. Compare digests across builds."""
import argparse
import cProfile
import csv
import hashlib
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from replay_csf import make_map, observations


def run(bag, output):
    model = make_map('easy', 3, adaptive=True, clear_boundary=True)
    stats = dict(missing_tf=0, repeated_or_zero=0)
    profile = cProfile.Profile()
    with output.open('x') as stream:
        writer = csv.writer(stream)
        writer.writerow(['stamp', 'x', 'steps', 'ms', 'digest'])
        for stamp, raw, world, _, base in observations(bag, stats):
            t = base.translation
            origin = np.array([t.x, t.y, t.z])
            profile.enable()
            start = perf_counter_ns()
            grid, clear = model.update(world, raw, origin, stamp)
            elapsed = perf_counter_ns() - start
            profile.disable()
            check = hashlib.sha256(bytes([clear]))
            for a in (model.memory, grid, *model.mbf_layers(model.inflated)):
                check.update(a.tobytes())
            writer.writerow([stamp, t.x, model.stop.steps if model.stop else 0,
                             elapsed / 1e6, check.hexdigest()])
    print(stats)
    profile.dump_stats(str(output)+'.prof')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.bag, args.output)
