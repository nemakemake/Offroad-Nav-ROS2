"""Generate ROS 2 scene copies beside the original USDs using OpenUSD."""
import argparse
import os
from pathlib import Path

from pxr import Sdf, Usd

ASSETS = Path(__file__).resolve().parents[1] / 'assets'


def update_node(prim):
    attr = prim.attributes.get('node:type')
    if not attr or not str(attr.default).startswith('isaacsim.ros1.bridge.ROS1'):
        return
    kind = attr.default.split('ROS1')[-1]
    attr.default = 'isaacsim.ros2.bridge.ROS2' + kind
    # Keep prim names since other layers and graph edges use the original paths.
    if kind == 'PublishClock':
        prim.attributes['inputs:topicName'].default = '/clock'
    elif kind == 'SubscribeTwist':
        prim.attributes['inputs:topicName'].default = '/cmd_vel'
    elif kind == 'CameraHelper':
        prim.attributes['inputs:enabled'].default = False
    elif kind == 'PublishOdometry':
        prim.attributes['inputs:odomFrameId'].default = 'odom'
        chassis = prim.attributes.get('inputs:chassisFrameId')
        if not chassis:
            chassis = Sdf.AttributeSpec(prim, 'inputs:chassisFrameId', Sdf.ValueTypeNames.String)
        chassis.default = 'base_link'
    elif kind == 'RtxLidarHelper':
        prim.attributes['inputs:fullScan'].default = True


def convert(name, profile, sensor_path):
    source = Sdf.Layer.FindOrOpen(str(ASSETS / f'{name}.usd'))
    layer = Sdf.Layer.CreateAnonymous()
    layer.TransferContent(source)
    for ref in layer.GetExternalReferences():
        if ref == './barakuda.usd':
            layer.UpdateExternalReference(ref, './barakuda_jazzy.usd')
        elif ref.startswith('../isaac/extsUser/'):
            layer.UpdateExternalReference(ref, ref.replace('../isaac/extsUser/', '../'))
    block = layer.GetPrimAtPath('/map/block')
    if block and not block.active and not (ASSETS / 'block.usd').exists():
        block.payloadList.ClearEdits()
    paths = []
    layer.Traverse('/', paths.append)
    for path in paths:
        if not path.IsPrimPath():
            continue
        prim = layer.GetPrimAtPath(path)
        update_node(prim)
        if prim.name == 'ouster_dome_sensor' and prim.typeName == 'Camera':
            prim.typeName = 'OmniLidar'
            prim.ClearInfo('apiSchemas')
            for key in ('cameraSensorType', 'sensorModelConfig', 'sensorModelPluginName',
                        'clippingRange', 'visibility'):
                prim.RemoveProperty(prim.attributes[key])
            prim.referenceList.prependedItems = [
                Sdf.Reference(os.path.relpath(profile, ASSETS), sensor_path)]
    output = ASSETS / f'{name}_jazzy.usd'
    if not layer.Export(str(output)):
        raise RuntimeError(output)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path, help='Converted OmniLidar USD profile')
    args = parser.parse_args()
    profile = args.profile.resolve(strict=True)
    prepare(profile)


def prepare(profile):
    from validate_isaac51 import validate
    stage = Usd.Stage.Open(str(profile))
    sensors = [p.GetPath() for p in stage.Traverse() if p.GetTypeName() == 'OmniLidar']
    if len(sensors) != 1:
        raise ValueError('Expected exactly one OmniLidar in the profile')
    for name in ('barakuda', 'easy', 'medium', 'hard'):
        convert(name, profile, sensors[0])
        if name != 'barakuda':
            validate(ASSETS / f'{name}_jazzy.usd')


if __name__ == '__main__':
    main()
