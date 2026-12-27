"""Validate the paired design and summarize point-wise costs."""
import csv
from collections import Counter
from itertools import product
from pathlib import Path

with Path(__file__).with_name('results.csv').open() as stream:
    rows = list(csv.DictReader(stream))
keys = 'scene grade seed packet height variant'.split()
variants = ['yaml', 'batch', 'sparse_control', 'tuned']
expected = product(('easy','medium','hard'), ('-0.1','0.0','0.1'), map(str, range(42,47)),
                   ('50','99','100','600','3000'), ('0.0','0.1','0.15','0.2','0.5'), variants)
assert Counter(tuple(r[k] for k in keys) for r in rows) == Counter(expected)
print("variant height n valid local254 local255 global254 global255 any_local254")
for name in variants:
    for height in ('0.0','0.1','0.15','0.2','0.5'):
        group = [r for r in rows if r['variant']==name and r['height']==height]
        print(name, height, len(group), sum(int(r['valid']) for r in group),
              *(sum(r[key]==code for r in group) for key in ('local','global') for code in ('254','255')),
              sum(int(r['lethal'])>0 for r in group))
