"""Verify square dilation and time only the inflation stage on saved residuals."""
from io import BytesIO
import json
import sys
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import binary_dilation
from csf import inflate


def reference(layer, options):
    seeds = layer > options.get('threshold', .31)
    width = options.get('kernel_size', 5)
    result = layer.copy()
    if seeds.any():
        mask = binary_dilation(seeds, np.ones((width, width), bool), iterations=options['iterations'])
        result[mask] = np.maximum(result[mask], options['inflation_cost'])
    return result


def compare(archive):
    samples = []
    with ZipFile(archive) as z:
        for path in sorted(z.namelist()):
            if '/maps/' not in path or not path.endswith('.npz') or path.endswith('-recorded.npz'):
                continue
            with np.load(BytesIO(z.read(path))) as frame:
                meta = json.loads(str(frame['meta']))
                layer = frame['residual'] + meta['offset']
            for passes in (1, 5):
                opts = dict(meta['options'], iterations=passes)
                np.testing.assert_array_equal(reference(layer, opts), inflate(layer, opts))
                times = []
                for i in range(5):
                    pair = []
                    for fn in ((reference, inflate) if i % 2 else (inflate, reference)):
                        start = perf_counter_ns()
                        fn(layer, opts)
                        pair.append((perf_counter_ns()-start)/1e6)
                    times.append(pair if i % 2 else pair[::-1])
                samples.append((passes, *np.median(times, axis=0)))
    if len(samples) != 42:
        raise ValueError('Expected 21 maps and two inflation settings')
    for n in (1, 5):
        _, old, new = np.median([s for s in samples if s[0] == n], axis=0)
        print(f'{n} passes: median reference={old:.3f} ms optimized={new:.3f} ms')


if __name__ == '__main__':
    compare(sys.argv[1])
