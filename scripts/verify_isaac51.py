"""Exercise the actual scene migration without importing Kit or using a GPU."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from pxr import Usd, UsdGeom
import prepare_isaac51 as port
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
    profile = tmp / 'fixture.usda'
    profile.write_text('#usda 1.0\ndef OmniLidar "Fixture" {}\n')
    port.prepare(profile)
    for name in ('easy', 'medium', 'hard'):
        mask = Usd.StagePopulationMask()
        mask.Add('/map/odom')
        stages = [Usd.Stage.OpenMasked(str(port.ASSETS / (name + suffix)), mask)
                  for suffix in ('.usd', '_jazzy.usd')]
        def signature(stage):
            return {str(p.GetPath()): UsdGeom.XformCache().GetLocalToWorldTransform(p)
                    for p in stage.Traverse() if p.GetName() in ('base_link', 'os_sensor', 'ouster_dome_sensor')}
        before, after = map(signature, stages)
        check(len(before) >= 3 and before == after, name)
    print('CPU fixture only. No RTX or physics validation.')
