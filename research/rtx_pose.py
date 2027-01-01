"""Offline check of easy ground residuals against TF and native RTX frame poses."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from analyze_bag import messages, ns, TOPICS
from replay_gpu import pose

# World Z row and translation of the initial base_link in assets/easy.usd.
UP = np.array([-.0007645332185276306, -.004133660948413213, .9999911641290244])
Z0 = .48874


def vertical(xyz, rot):
    return UP @ rot, UP @ xyz + Z0


def native(frame):
    return Rotation.from_quat(frame['orientation']).as_matrix()[2], frame['posM'][2]


def height(raw, params):
    axis, z = params
    return raw @ axis + z


def history_for(directory):
    history = {}
    for _, msg, _ in messages(directory/'bag', {'/tf': TOPICS['/tf']}):
        for tf in msg.transforms:
            if tf.child_frame_id == 'base_link' and tf.header.frame_id == 'odom':
                history[ns(tf.header.stamp)] = pose(tf.transform)
    return history


def check(directory):
    history = history_for(directory)
    stamps = sorted(history)
    records = [json.loads(line) for line in (directory/'rtx.jsonl').read_text().splitlines()]
    stop = json.loads((directory/'stop_mbf_global_costmap.json').read_text())['update_time']
    stop = stop['sec']*10**9 + stop['nanosec']
    print('ns points fingerprint err_end err_prev_start dt_ms far_n p50_abs_now p50_abs_prev min_now min_prev min_start min_end stop')
    for f in sorted((directory/'gpu/trace').glob('*.npz'), key=lambda p:int(p.stem)):
        stamp = int(f.stem)
        i = np.searchsorted(stamps, stamp)
        if i == 0 or i == len(stamps) or stamps[i]!=stamp:
            continue
        with np.load(f) as a:
            raw = a['raw'].astype(float)
            current = vertical(a['t'][:3], a['r'])
            b, rb = history[stamps[i-1]]
            prev_r = rb @ a['rb'] @ a['r']
            previous = vertical(b-prev_r@a['t'][3:], prev_r)
        row = min(records, key=lambda x: abs(x['sim_ns']-stamp))
        if abs(row['sim_ns']-stamp)>2:
            continue
        ranges = np.linalg.norm(raw, axis=1)
        matched = len(raw)==row['n'] and abs(ranges.sum()-row['sum_range']) < .05
        start, end = native(row['start']), native(row['end'])
        def error(a, b):
            return max(np.linalg.norm(a[0]-b[0]), abs(a[1]-b[1]))
        z, old = height(raw, current), height(raw, previous)
        far = ranges > 10
        print(stamp, len(raw), int(matched), '%.3g'%error(current,end), '%.3g'%error(previous,start),
              round((stamp-stamps[i-1])/1e6,4), far.sum(),
              *(round(v,5) for v in (np.median(abs(z[far])),np.median(abs(old[far])),
                                     z.min(),old.min(),height(raw,start).min(),height(raw,end).min())),
              int(stamp==stop))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    check(parser.parse_args().directory)
