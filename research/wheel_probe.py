"""Read-only Isaac Sim wheel telemetry. Instantiate after play, sample after step."""
import json

ROOT = '/map/odom/odom/barakuda'
GRAPH = ROOT + '/MotionGraph/'
WHEELS = [end + '_' + side + '_wheel_joint'
          for end in ('front', 'rear') for side in ('left', 'right')]


def ordered(names, values):
    return [float(values[names.index(name)]) for name in WHEELS]


class WheelProbe:
    def __init__(self, path):
        import omni.physics.tensors as tensors
        import omni.graph.core as og
        self.scene = tensors.create_simulation_view('numpy')
        self.robot = self.scene.create_articulation_view(ROOT + '/base_link')
        if self.robot.count != 1:
            raise RuntimeError('Expected one Barakuda')
        self.names = list(self.robot.shared_metatype.dof_names)
        links = list(self.robot.shared_metatype.link_names)
        self.ids = [links.index(w.replace("_joint", "_link")) for w in WHEELS]
        self.controller = og.Controller
        self.output = open(path, 'x', buffering=1)

    def sample(self, frame, sim_time):
        def read(attr):
            return self.controller.get(self.controller.attribute(GRAPH + attr))
        v = float(read('differential_controller.inputs:linearVelocity'))
        w = float(read('differential_controller.inputs:angularVelocity'))
        cmd = list(map(float, read('append_array.outputs:array')))
        if len(cmd) != 4:
            raise ValueError('Missing wheel command')
        row = dict(frame=frame, time=float(sim_time), linear=v, angular_after_gain=w,
                   poses=self.robot.get_link_transforms()[0, self.ids].tolist(),
                   command=cmd, joints=WHEELS,
                   target=ordered(self.names, self.robot.get_dof_velocity_targets()[0]),
                   actual=ordered(self.names, self.robot.get_dof_velocities()[0]),
                   root_world=list(map(float, self.robot.get_root_velocities()[0])))
        print(json.dumps(row, allow_nan=False), file=self.output)

    def close(self):
        self.output.close()
