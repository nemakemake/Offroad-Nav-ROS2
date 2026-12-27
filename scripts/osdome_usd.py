"""Write the project's OSDome singleshot profile using plain OpenUSD.

See NVIDIA IsaacSim v5.1.0 convert_lidar_json_to_usda.py and Omni Sensors
Schema 109.0.0. usd-core has no Kit registry, so author the types explicitly.
"""
import argparse
import json
import math
from pathlib import Path
import tempfile

from pxr import Sdf, Usd, Vt

T = Sdf.ValueTypeNames
CORE = 'omni:sensor:Core:'
STATE = CORE + 'emitterState:s001:'
API = 'OmniSensorGenericLidarCoreAPI'
FIELDS = {
    T.Token: 'scanType intensityProcessing rotationDirection rayType intensityMappingType',
    T.Float: ('nearRangeM farRangeM focusDistM rangeResolutionM rangeAccuracyM minReflectance '
              'azimuthErrorMean azimuthErrorStd elevationErrorMean elevationErrorStd'),
    T.UInt: ('pulseTimeNs maxReturns scanRateBaseHz numberOfEmitters numberOfChannels '
             'rangeCount stateResolutionStep numLines'),
}
ALIASES = {
    'reportRateBaseHz': ('patternFiringRateHz', T.UInt),
    'wavelengthNm': ('waveLengthNm', T.Float),
    'effectiveApertureSize': ('effectiveApertureSizeM', T.Float),
    'minReflectanceRange': ('minReflectionRangeM', T.Float),
}
ARRAYS = {'azimuthDeg': T.FloatArray, 'elevationDeg': T.FloatArray,
          'channelId': T.UIntArray, 'bank': T.UIntArray,
          'fireTimeNs': T.UIntArray, 'rangeId': T.UIntArray}


def number(x, unsigned=False):
    if type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 3.4028234e38:
        raise ValueError(f'Invalid number {x!r}')
    if unsigned:
        if not 0 <= x < 2**32 or int(x) != x:
            raise ValueError(f'Invalid uint {x!r}')
        return int(x)
    return float(x)


def build(p, *, original_channels=False):
    if (p['scanType'] != 'solidState' or p['emitterStateCount'] != 1
            or len(p['emitterStates']) != 1 or p['numLines'] != 128
            or p['numRaysPerLine'] != [512]*128 or p['numberOfEmitters'] != 65536):
        raise ValueError('Expected OSDome singleshot 128 x 512')
    if p['numberOfChannels'] != p['numberOfEmitters']:
        raise ValueError('Expected 65536 OSDome channels')
    ranges = p['ranges']
    if (not 0 <= p['nearRangeM'] < p['farRangeM'] or not ranges
            or len(ranges) != p['rangeCount']
            or any(not 0 <= r['min'] < r['max'] for r in ranges)):
        raise ValueError('Invalid ranges')
    if p['reportRateBaseHz'] != p['scanRateBaseHz'] or p['scanRateBaseHz'] <= 0:
        raise ValueError('Expected one firing per scan')
    stage = Usd.Stage.CreateInMemory()
    lidar = stage.DefinePrim('/OSDome', 'OmniLidar')
    stage.SetDefaultPrim(lidar)
    lidar.SetMetadata('apiSchemas', Sdf.TokenListOp.Create(prependedItems=[API]))

    def put(name, kind, value):
        if not lidar.CreateAttribute(name, kind, custom=False).Set(value):
            raise ValueError(name)

    for name, value in dict(modelVendor='Ouster', modelName='OSDome',
                            marketName='Generic', modelVersion='0.0.0').items():
        put('omni:sensor:' + name, T.String, value)
    handled = {'emitterStates', 'emitterStateCount', 'numRaysPerLine', 'ranges', *ALIASES}
    for kind, names in FIELDS.items():
        for key in names.split():
            handled.add(key)
            value = p[key]
            if kind == T.Token:
                value = 'SOLID_STATE' if key == 'scanType' else value.upper()
            else:
                value = number(value, kind == T.UInt)
            put(CORE + key, kind, value)
    for key, (name, kind) in ALIASES.items():
        put(CORE + name, kind, number(p[key], kind == T.UInt))
    put(CORE + 'numRaysPerLine', T.UIntArray, Vt.UIntArray(p['numRaysPerLine']))
    for key in ('min', 'max'):
        put(CORE + 'ranges' + key.title() + 'M', T.FloatArray,
            Vt.FloatArray([number(r[key]) for r in ranges]))
    state = p['emitterStates'][0]
    if set(state) != set(ARRAYS):
        raise ValueError(f'Unexpected or missing arrays: {set(state) ^ set(ARRAYS)}')
    for key, kind in ARRAYS.items():
        values = state[key]
        if len(values) != p['numberOfEmitters']:
            raise ValueError(f'Invalid length for {key}')
        uint = kind == T.UIntArray
        values = [number(x, uint) for x in values]
        if key == 'channelId':
            # Accept both the generator's repeated IDs and one-based RTX IDs.
            if max(values) > p['numberOfChannels']:
                raise ValueError('Out of bounds: channelId')
            if not original_channels:
                values = list(range(1, len(values) + 1))
        limit = {'rangeId': p['rangeCount'],
                 'bank': p['numLines']}.get(key)
        if limit is not None and max(values) >= limit:
            raise ValueError(f'Out of bounds: {key}')
        put(STATE + key, kind, (Vt.UIntArray if uint else Vt.FloatArray)(values))
    for key in sorted(set(p) - handled):
        print(f'Skipped profile field: {key}')
    return stage


def convert(source, dest, *, original_channels=False):
    if dest.suffix not in ('.usd', '.usda', '.usdc') or dest.resolve() == source.resolve():
        raise ValueError('Expected a separate USD output')
    stage = build(json.loads(source.read_text())['profile'], original_channels=original_channels)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / dest.name
        if not stage.GetRootLayer().Export(str(path)):
            raise OSError(path)
        reopened = Usd.Stage.Open(str(path))
        prim = reopened.GetDefaultPrim()
        if prim.GetTypeName() != 'OmniLidar' or reopened.GetCompositionErrors():
            raise ValueError(path)
        for attr in stage.GetDefaultPrim().GetAuthoredAttributes():
            other = prim.GetAttribute(attr.GetName())
            if other.GetTypeName() != attr.GetTypeName() or other.Get() != attr.Get():
                raise ValueError(attr.GetName())
        path.replace(dest)
    print(f'OpenUSD OK: {dest}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--original-channels', action='store_true',
                        help='Keep input channelId values instead of assigning 1 through 65536')
    args = parser.parse_args()
    convert(args.source, args.dest, original_channels=args.original_channels)
