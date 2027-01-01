"""Find complete native ray sequences inside the ROS PointCloud2 on easy."""
import argparse
import json
from pathlib import Path
import numpy as np
from rtx_pose import native, height, vertical


def match(ranges, rays, tol=3e-5):
    """Require an ordered, complete and unique match, not only a similar sum."""
    if len(rays) == 0 or len(rays) > len(ranges):
        return None
    candidates = np.flatnonzero(abs(ranges[:len(ranges)-len(rays)+1]-rays[0]) <= tol)
    hits = [i for i in candidates if np.max(abs(ranges[i:i+len(rays)]-rays)) <= tol]
    return hits[0] if len(hits)==1 else None


def inspect(folder):
    gmo = [json.loads(line) for line in (folder/'rtx.jsonl').read_text().splitlines()]
    meta = json.loads((folder/'stop_mbf_global_costmap.json').read_text())
    t = meta['update_time']
    stop = t['sec']*10**9+t['nanosec']
    print('ros_ns frame sim_ns start_index n min_ros min_native_start min_native_end stop')
    for f in sorted((folder/'gpu/trace').glob('*.npz'),key=lambda p:int(p.stem)):
        stamp = int(f.stem)
        with np.load(f) as a:
            raw = a['raw'].astype(float)
            ranges = np.linalg.norm(raw, axis=1)
            current = vertical(a['t'][:3], a['r'])
        seen = set()
        for row in gmo:
            if abs(row['sim_ns']-stamp)>150_000_000 or row['frame'] in seen:
                continue
            p = folder/'ranges'/f"{row['sim_ns']}.npy"
            if not p.exists():
                continue
            rays = np.load(p).ravel()
            index = match(ranges, rays)
            if index is None:
                continue
            seen.add(row['frame'])
            x = raw[index:index+len(rays)]
            poses = [current, native(row['start']), native(row['end'])]
            print(stamp, row['frame'], row['sim_ns'], index, len(x),
                  *(round(height(x, pose).min(), 6) for pose in poses), int(stamp==stop))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    inspect(parser.parse_args().folder)
