"""Generate and validate the Barakuda height mesh without launching Isaac Kit."""
import argparse
import importlib
import logging
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, Vt


def reference():
    # The extension imports Kit in __init__. Load its numerical module separately.
    package = ModuleType('_terrain_cpu')
    package.__path__ = [str(Path(__file__).resolve().parents[1] / 'terrain.generator/terrain/generator')]
    log = SimpleNamespace(log_warn=logging.warning, log_info=logging.info, log_error=logging.error)
    with patch.dict(sys.modules, {'_terrain_cpu': package, 'carb': log}):
        return importlib.import_module('_terrain_cpu.terrain')


def generate(path, seed, size, spacing, relief):
    if path.exists():
        raise FileExistsError(path)
    if size < 2 or not np.isfinite(spacing) or spacing <= 0 or not .001 <= relief <= 32:
        raise ValueError('Invalid mesh dimensions or height range')
    ref = reference()
    field = ref.SubTerrain(size, size, .001, spacing)
    ref.random_uniform_terrain(field, -relief, relief, seed)
    vertices, triangles = ref.convert_heightfield_to_trimesh(field.height_field_raw, spacing, .001)
    if not np.isfinite(vertices).all() or not np.ptp(vertices[:, 2]):
        raise ValueError('Invalid or flat height map')
    stage = Usd.Stage.CreateNew(str(path.absolute()))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    mesh = UsdGeom.Mesh.Define(stage, '/Terrain')
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(triangles.ravel()))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles), 3, np.int32)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    stage.SetDefaultPrim(mesh.GetPrim())
    stage.GetRootLayer().Save()
    check = Usd.Stage.Open(str(path.absolute()))
    obj = UsdGeom.Mesh(check.GetDefaultPrim())
    np.testing.assert_array_equal(np.array(obj.GetPointsAttr().Get()), vertices)
    np.testing.assert_array_equal(np.array(obj.GetFaceVertexIndicesAttr().Get()), triangles.ravel())
    if not obj.GetPrim().HasAPI(UsdPhysics.CollisionAPI) or len(triangles) != 2*(size-1)**2:
        raise ValueError('Mesh verification failed')
    print(path, len(vertices), 'vertices', len(triangles), 'triangles')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--size', type=int, default=101)
    parser.add_argument('--spacing', type=float, default=.15)
    parser.add_argument('--relief', type=float, default=.35)
    args = parser.parse_args()
    generate(args.output, args.seed, args.size, args.spacing, args.relief)
