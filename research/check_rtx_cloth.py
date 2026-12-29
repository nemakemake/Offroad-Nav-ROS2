"""Recompute single-scan CSF, independent of the missing full map history."""
import io
import json
import sys
import zipfile
from unittest.mock import patch

import numpy as np
from geometry_msgs.msg import Transform
from rosidl_runtime_py.set_message import set_message_fields

import csf
from replay_csf import make_map
from terrain import transform_points


def check(archive):
    root = 'offroad_diagnostics_95930c5/'
    with zipfile.ZipFile(archive) as z:
        def load(path):
            with np.load(io.BytesIO(z.read(root+path))) as data:
                return dict(data)

        for run in json.loads(z.read(root+'manifest.json'))['runs']:
            for snap in run['maps']:
                cloud = load('clouds/'+snap['source']+'.npz')
                info = json.loads(str(cloud['metadata']))
                if info['stamp_ns'] != snap['stamp_ns']:
                    raise ValueError('Scan timestamp mismatch')
                tf = Transform()
                set_message_fields(tf, info['tf']['odom<-os_sensor']['transform'])
                base = info['tf']['odom<-base_link']['transform']['translation']
                origin = np.array([base[k] for k in 'xyz'])
                raw = cloud['xyz'].reshape(-1, 3)
                xyz = transform_points(raw, tf)
                mapper = make_map('easy', 0)
                changes = []
                previous = None
                for n, path in sorted(snap['reconstructed'].items(), key=lambda item: int(item[0])):
                    data = load(path)
                    mapper.params['csf_interations'] = int(n)
                    with patch.object(csf, 'simulate', wraps=csf.simulate) as simulate:
                        mapper.reset()
                        mapper.update(xyz, raw, origin, info['stamp_ns'])
                        args = simulate.call_args.args
                    np.testing.assert_array_equal(args[0], data['highest'])
                    cloth = csf.simulate(*args)
                    np.testing.assert_allclose(cloth, data['cloth'], rtol=0, atol=1e-6)
                    if previous is not None:
                        valid = np.isfinite(data["highest"]) & np.isfinite(cloth) & np.isfinite(previous)
                        changes.append((n, int(valid.sum()), int((abs(cloth[valid]-previous[valid]) > .01).sum())))
                    previous = cloth
                print(snap['source'], 'matched', len(snap['reconstructed']), 'iteration, observed, changed >1cm', changes)


if __name__ == '__main__':
    check(sys.argv[1])
