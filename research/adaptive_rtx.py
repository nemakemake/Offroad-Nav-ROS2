"""One independent update per RTX scan. No history or motion commands."""
import argparse
import csv
import io
import json
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
from geometry_msgs.msg import Transform
from rosidl_runtime_py.set_message import set_message_fields

from csf import ClothMap
from replay_csf import CONFIG, SIZE, STEP
from terrain import transform_points


def mapper(steps, adaptive=False):
    model = ClothMap(CONFIG/'emc_plugin_config_easy.yaml', SIZE, STEP,
                     iterations=steps, adaptive=adaptive)
    model.enable_window(CONFIG/'emc_core_param.yaml')
    model.use_global_radius(CONFIG/'costmap_global.yaml')
    return model


def compare(z, cap=0):
    models = [mapper(100), mapper(500), mapper(cap, True), mapper(741)]
    for name in sorted(z.namelist()):
        if '/clouds/' not in name or not name.endswith('.npz'):
            continue
        with np.load(io.BytesIO(z.read(name))) as data:
            info = json.loads(str(data['metadata']))
            raw = data['xyz'].reshape(-1, 3)
        tf = Transform()
        set_message_fields(tf, info['tf']['odom<-os_sensor']['transform'])
        pos = info['tf']['odom<-base_link']['transform']['translation']
        args = transform_points(raw, tf), raw, np.array([pos[k] for k in 'xyz']), info['stamp_ns']
        row = dict(scan=info['id'])
        maps, local = [], []
        for label, model in zip(('fixed100', 'fixed500', 'adaptive', 'fixed741'), models):
            model.reset()
            start = perf_counter_ns()
            model.update(*args)
            row[label+'_ms'] = round((perf_counter_ns()-start)/1e6, 3)
            global_layer, local_layer = model.mbf_layers(model.inflated)
            maps.append(global_layer)
            local.append(local_layer)
        stop = models[2].stop
        row.update(steps=stop.steps, reason=stop.reason)
        for label, grid in zip(('fixed100', 'adaptive'), (maps[0], maps[2])):
            row[label+'_lost254'] = int(((maps[1] == 254) & (grid != 254)).sum())
            row[label+'_added254'] = int(((maps[1] != 254) & (grid == 254)).sum())
            row[label+'_different'] = int((maps[1] != grid).sum())
        for label, grid in zip(('fixed500', 'adaptive'), (maps[1], maps[2])):
            row[label+'_lost254_vs741'] = int(((maps[3] == 254) & (grid != 254)).sum())
            row[label+'_added254_vs741'] = int(((maps[3] != 254) & (grid == 254)).sum())
        row['adaptive_local_lost254_vs741'] = int(((local[3] == 254) & (local[2] != 254)).sum())
        row['adaptive_local_added254_vs741'] = int(((local[3] != 254) & (local[2] == 254)).sum())
        fixed = mapper(stop.steps)
        fixed.update(*args)
        np.testing.assert_array_equal(fixed.memory, models[2].memory)
        np.testing.assert_array_equal(fixed.mbf_layers()[0], maps[2])
        yield row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('csv')
    parser.add_argument('--cap', type=int, default=0)
    args = parser.parse_args()
    with ZipFile(args.archive) as z, open(args.csv, 'w') as stream:
        for i, row in enumerate(compare(z, args.cap)):
            if not i:
                writer = csv.DictWriter(stream, row.keys(), lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
