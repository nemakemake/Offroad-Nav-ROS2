"""Experimental, easy-only exact native frame verification. No guessed TF fallback."""
import json
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation
from rclpy.time import Time
from tf2_ros import TransformException
from replay_gpu import pose

# Initial world transform of base_link in easy.usd; other scenes are unsupported.
WORLD = np.array([[.02865413643, .999580755, .00415387167],
                  [-.99958909355, .028657059, -.0006457662],
                  [-.0007645332185, -.0041336609484, .999991164129]])
ORIGIN = np.array([10.5942255853, 47.5076953239, .48874])


def agrees(tf, frame):
    t, r = pose(tf)
    return (np.linalg.norm(WORLD @ t + ORIGIN - frame['posM']) < 1e-4 and
            np.linalg.norm(WORLD @ r - Rotation.from_quat(frame['orientation']).as_matrix()) < 1e-5)


class NativeSync:
    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.frames = deque(maxlen=32)

    def lookup(self, buffer, stamp, frame, raw, sensor):
        if not self.path.exists():
            return None
        with self.path.open() as stream:
            stream.seek(self.offset)
            while line := stream.readline():
                if not line.endswith('\n'):
                    break
                self.frames.append(json.loads(line))
                self.offset = stream.tell()
        for row in reversed(self.frames):
            if abs(row['sim_ns']-stamp)>2 or row['n']!=len(raw):
                continue
            if (row['offsets'] != [0,0] or row['compensation']!='MotionCompensationState.NONCOMPENSATED'
                    or not agrees(sensor, row['end'])):
                continue
            dt = row['end']['timestampNs']-row['start']['timestampNs']
            if not 0 < dt < stamp or row['stamp']!=row['start']['timestampNs']:
                continue
            ranges = np.load(self.path.parent/'ranges'/f"{row['sim_ns']}.npy").ravel()
            if len(ranges)!=len(raw) or not np.allclose(
                    ranges, np.linalg.norm(raw.astype(float),axis=1), atol=3e-5, rtol=0):
                continue
            t = Time(nanoseconds=stamp-dt)
            try:
                first = buffer.lookup_transform('odom', frame, t).transform
                base = buffer.lookup_transform('odom', 'base_link', t).transform
            except TransformException:
                continue
            if agrees(first, row['start']):
                return stamp-dt, first, base
        return None
