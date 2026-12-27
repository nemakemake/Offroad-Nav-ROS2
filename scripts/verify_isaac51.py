"""Exercise the actual scene migration without importing Kit or using a GPU."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from pxr import Usd, UsdGeom
import prepare_isaac51 as port
import osdome_usd as dome
import numpy as np
from validate_isaac51 import check

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as work:
    tmp = Path(work)
    port.ASSETS = tmp / 'assets'
    port.ASSETS.mkdir()
    (tmp / 'terrain.generator').symlink_to(root / 'terrain.generator')
    for src in (root / 'assets').glob('*.usd'):
        if not src.stem.endswith('_jazzy'):
            (port.ASSETS / src.name).write_bytes(src.read_bytes())
    subprocess.run([sys.executable, root / 'scripts/generate_dome_lidar.py'], cwd=tmp, check=True)
    spec = json.loads(next(tmp.glob('*.json')).read_text())['profile']
    check(spec['numberOfEmitters'] == 128 * 512, 'OSDome count')
    check(all(len(x) == 65536 for x in spec['emitterStates'][0].values()), 'OSDome arrays')
    profile = tmp / 'osdome.usd'
    dome.convert(next(tmp.glob('*.json')), profile)

    def verify_sensor(sensor, original=False):
        check(sensor.GetTypeName() == 'OmniLidar', 'sensor type')
        check(dome.API in sensor.GetMetadata('apiSchemas').GetAppliedItems(), 'API')
        for key, values in spec['emitterStates'][0].items():
            attr = sensor.GetAttribute('omni:sensor:Core:emitterState:s001:' + key)
            dtype = np.float32 if key.endswith('Deg') else np.uint32
            if key == 'channelId' and not original:
                values = np.arange(1, 65537, dtype=np.uint32)
            actual = np.asarray(attr.Get())
            check(actual.dtype == dtype and np.array_equal(actual, np.asarray(values, dtype)), key)
        for key, value in {'scanType': 'SOLID_STATE', 'numberOfEmitters': 65536, 'numberOfChannels': 65536,
                           'scanRateBaseHz': 10, 'patternFiringRateHz': 10,
                           'rangesMinM': [.5], 'rangesMaxM': [200.], 'waveLengthNm': 865.}.items():
            check(np.array_equal(sensor.GetAttribute('omni:sensor:Core:' + key).Get(), value), key)

    standalone = Usd.Stage.Open(str(profile))
    verify_sensor(standalone.GetDefaultPrim())
    legacy = tmp / 'original.usd'
    dome.convert(next(tmp.glob('*.json')), legacy, original_channels=True)
    old = Usd.Stage.Open(str(legacy))
    verify_sensor(old.GetDefaultPrim(), original=True)
    packaged = Usd.Stage.Open(str(root / 'assets/profiles/osdome_cpu.usd'))
    verify_sensor(packaged.GetDefaultPrim())
    def layer(stage):
        return stage.GetRootLayer().ExportToString()
    check(layer(packaged) == layer(standalone), 'stale packaged USD')
    key = dome.STATE + 'channelId'
    check(layer(old) != layer(standalone), 'identical channel modes')
    old.GetDefaultPrim().GetAttribute(key).Set(standalone.GetDefaultPrim().GetAttribute(key).Get())
    check(layer(old) == layer(standalone), 'unexpected changes beyond channelId')
    print('Packaged profile matches. Only channelId differs between modes.')
    for change in (dict(numberOfChannels=128),
                   dict(emitterStates=[dict(spec['emitterStates'][0], channelId=[65537]*65536)]),
                   dict(emitterStateCount=2), dict(numberOfEmitters=0),
                   dict(scanRateBaseHz=float('nan')), dict(rangeCount=2),
                   dict(emitterStates=[dict(spec['emitterStates'][0], azimuthDeg=[])]),
                   dict(emitterStates=[dict(spec['emitterStates'][0], channelId=[-1]*65536)])):
        try:
            dome.build({**spec, **change})
        except ValueError:
            continue
        raise AssertionError(list(change))
    print('Rejected eight malformed profiles')
    port.prepare(profile)
    for name in ('easy', 'medium', 'hard'):
        mask = Usd.StagePopulationMask()
        mask.Add('/map/odom')
        stages = [Usd.Stage.OpenMasked(str(port.ASSETS / (name + suffix)), mask)
                  for suffix in ('.usd', '_jazzy.usd')]
        def signature(stage):
            return {str(p.GetPath()): UsdGeom.XformCache().GetLocalToWorldTransform(p)
                    for p in stage.Traverse() if p.GetName() in ('base_link', 'os_sensor', 'ouster_dome_sensor')}
        sensor, = [p for p in stages[1].Traverse() if p.GetName() == 'ouster_dome_sensor']
        verify_sensor(sensor)
        before, after = map(signature, stages)
        check(len(before) >= 3 and before == after, name)
    print('CPU profile and scenes verified. No RTX or physics validation.')
