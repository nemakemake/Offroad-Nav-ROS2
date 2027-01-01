"""Kit diagnostic for the existing Barakuda render product (no additional sensor)."""
import json
from collections import deque
from pathlib import Path
import numpy as np

GRAPH = '/map/odom/odom/barakuda/SensorGraph/'


def select_writer(full):
    import omni.usd
    from pxr import Usd
    stage = omni.usd.get_context().get_stage()
    attr = stage.GetAttributeAtPath(GRAPH+'ros1_rtx_lidar_helper.inputs:fullScan')
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        attr.Set(full)
    print('fullScan', attr.Get(), flush=True)


class ClockProbe:
    def __init__(self, path):
        self.log = open(path, 'x', buffering=1)
        self.reader = None
        self.directory = Path(path).parent/'ranges'
        self.directory.mkdir()
        self.recent = deque(maxlen=144)

    def sample(self, time):
        from isaacsim.sensors.rtx import get_gmo_data
        if self.reader is None:
            import omni.graph.core as og
            import omni.replicator.core as rep
            path = og.Controller.get(og.Controller.attribute(
                GRAPH+'ros1_rtx_lidar_helper.inputs:renderProductPath'))
            if not path:
                return
            self.reader = rep.AnnotatorRegistry.get_annotator('GenericModelOutput')
            self.reader.attach([str(path)])
            return
        data = self.reader.get_data()
        if not isinstance(data, np.ndarray) or data.size < 28:
            return
        g = get_gmo_data(data)
        if g.magicNumber != 0x4E474D4F or not g.numElements:
            return
        offsets = np.asarray(g.timeOffSetNs)
        def frame(value):
            return {k: (int(v) if k == 'timestampNs' else list(map(float, v)))
                    for k in ('timestampNs', 'orientation', 'posM')
                    if (v := getattr(value, k, None)) is not None}
        ranges = np.asarray(g.z)
        row = dict(sim_ns=round(time*1e9), stamp=int(g.timestampNs), frame=int(g.frameId),
                   n=int(g.numElements), compensation=str(g.motionCompensationState),
                   start=frame(g.frameStart), end=frame(g.frameEnd),
                   sum_range=float(ranges.sum(dtype=np.float64)), valid=int((ranges>0).sum()),
                   offsets=[int(offsets.min()), int(offsets.max())], coords=str(g.elementsCoordsType))
        dest = self.directory / f"{row['sim_ns']}.npy"
        np.save(dest, ranges)
        if len(self.recent) == self.recent.maxlen:
            self.recent.popleft().unlink()
        self.recent.append(dest)
        print(json.dumps(row), file=self.log)
