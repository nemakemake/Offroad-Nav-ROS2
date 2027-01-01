import json
from types import SimpleNamespace as Obj

import numpy as np
from geometry_msgs.msg import Transform
from scipy.spatial.transform import Rotation
from rtx_ranges import match
from rtx_sync import NativeSync, WORLD, ORIGIN


def test_ordered_match():
    assert match(np.array([1.,2.,3.]), np.array([2.,3.])) == 1
    assert match(np.array([1.,2.,3.]), np.array([3.,2.])) is None
    assert match(np.array([1.,1.]), np.array([1.])) is None


def test_require_native_pose_and_ranges(tmp_path):
    tf = Transform()
    tf.rotation.w = 1.
    frame = dict(posM=ORIGIN.tolist(), orientation=Rotation.from_matrix(WORLD).as_quat().tolist())
    row = dict(n=1, sim_ns=1000000000, offsets=[0,0], stamp=1200000000,
               compensation='MotionCompensationState.NONCOMPENSATED',
               start=dict(frame, timestampNs=1200000000), end=dict(frame, timestampNs=1216666667))
    log = tmp_path/'rtx.jsonl'
    (tmp_path/'ranges').mkdir()
    np.save(tmp_path/'ranges/1000000000.npy', [5.])
    log.write_text(json.dumps(row)+'\n')
    sync = NativeSync(log)
    def lookup(raw):
        return sync.lookup(Obj(lookup_transform=lambda *args: Obj(transform=tf)),
                           row['sim_ns'], 'os_sensor', np.array([raw]), tf)
    assert lookup([3.,4.,0.])[0] == 983333333
    assert lookup([3.,4.,1.]) is None
    tf.translation.x = .001
    assert lookup([3.,4.,0.]) is None
