"""Opt-in PhysX reports. The session layer never edits the scene on disk."""
import json


TERRAIN = '/map/GeneratedForest/Terrain_Parent/mesh'


def classify(actors, bodies):
    robot = [a for a in actors if a in bodies]
    if len(robot) == 2:
        return 'self'
    if len(robot) == 1 and TERRAIN in actors and robot[0].endswith('_wheel_link'):
        return 'support'
    return 'collision'


class ContactLog:
    def __init__(self, path, root='/map/odom/odom/barakuda'):
        import omni.usd
        from omni.physx import get_physx_simulation_interface
        from pxr import UsdPhysics, PhysxSchema, PhysicsSchemaTools, Usd
        stage = omni.usd.get_context().get_stage()
        self.decode = PhysicsSchemaTools.intToSdfPath
        self.step = 0
        self.bodies = set()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.)
                    self.bodies.add(str(prim.GetPath()))
        if not self.bodies:
            raise RuntimeError('No robot rigid bodies')
        self.stream = open(path, 'x', buffering=1)
        self.write(bodies=sorted(self.bodies))
        self.sub = get_physx_simulation_interface().subscribe_contact_report_events(self.event)

    def write(self, **row):
        print(json.dumps(dict(step=self.step, **row)), file=self.stream)

    def event(self, headers, data):
        for h in headers:
            actors = [str(self.decode(i)) for i in (h.actor0, h.actor1)]
            if self.bodies.isdisjoint(actors):
                continue
            colliders = [str(self.decode(i)) for i in (h.collider0, h.collider1)]
            points = []
            for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                point = data[i]
                points.append([list(map(float, vec)) for vec in (point.position, point.normal, point.impulse)])
            self.write(event=str(h.type), kind=classify(actors, self.bodies),
                       actors=actors, colliders=colliders,
                       count=h.num_contact_data, points=points)

    def close(self):
        self.sub = None
        self.stream.close()
