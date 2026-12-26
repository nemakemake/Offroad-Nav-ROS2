"""Static checks shared by the CPU fixture and the remote Isaac launcher."""
from pathlib import Path
from pxr import Usd


def check(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def validate(path):
    stage = Usd.Stage.Open(str(path))
    check(stage and not stage.GetCompositionErrors(), f'USD composition failed for {path}')
    graph = {}
    frames = set()
    for prim in stage.Traverse():
        kind = prim.GetAttribute('node:type').Get()
        if not kind:
            continue
        check('ros1.bridge' not in kind, prim.GetPath())
        if not kind.startswith('isaacsim.ros2.bridge.'):
            continue
        name = kind.split('.')[-1]
        version = 2 if name == 'ROS2CameraHelper' else 1
        check(prim.GetAttribute('node:typeVersion').Get() == version, kind)
        if name == 'ROS2CameraHelper':
            check(prim.GetAttribute('inputs:enabled').Get() is False, prim.GetPath())
            continue
        graph.setdefault(name, []).append(prim)
        for a in prim.GetAttributes():
            for source in a.GetConnections():
                check(stage.GetPropertyAtPath(source), source)
        if name == 'ROS2PublishTransformTree':
            parent = prim.GetRelationship('inputs:parentPrim').GetTargets()
            for target in prim.GetRelationship('inputs:targetPrims').GetTargets():
                check(stage.GetPrimAtPath(target), target)
                if parent:
                    frames.add((parent[0].name, target.name))
    check({('odom', 'base_link'), ('base_link', 'os_sensor')} <= frames, frames)
    for name, topic in [('SubscribeTwist', '/cmd_vel'), ('PublishClock', '/clock'),
                        ('PublishOdometry', '/imu/odometry'), ('PublishImu', '/ouster/imu'),
                        ('RtxLidarHelper', '/ouster/points')]:
        nodes = graph.get('ROS2' + name, [])
        if name == 'PublishImu':  # hard.usd also contains an independent IMU
            nodes = [p for p in nodes if p.GetAttribute('inputs:topicName').Get() == topic]
        check(len(nodes) == 1, (name, len(nodes)))
        node = nodes[0]
        check(node.GetAttribute('inputs:topicName').Get() == topic, (path, topic))
        check(node.GetAttribute('inputs:execIn').GetConnections(), name)
    check(node.GetAttribute('inputs:frameId').Get() == 'os_sensor', 'LiDAR frame')
    check(node.GetAttribute('inputs:type').Get() == 'point_cloud', 'LiDAR output')
    check(node.GetAttribute('inputs:fullScan').Get(), 'partial scan')
    source, = node.GetAttribute('inputs:renderProductPath').GetConnections()
    product = stage.GetPrimAtPath(source.GetPrimPath())
    sensor, = product.GetRelationship('inputs:cameraPrim').GetTargets()
    check(stage.GetPrimAtPath(sensor).GetTypeName() == 'OmniLidar', sensor)
    odom = graph['ROS2PublishOdometry'][0]
    for key, value in [('odomFrameId', 'odom'), ('chassisFrameId', 'base_link')]:
        check(odom.GetAttribute('inputs:' + key).Get() == value, key)
    print('USD OK', Path(path).name, sensor)
