"""CPU first hits for an unstepped easy stage. Requires pxr and embreex."""
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene

ASSETS = Path(__file__).resolve().parents[1] / 'assets'


def triangles(prim):
    if prim.IsA(UsdGeom.Cube):
        signs = np.array(list(np.ndindex(2, 2, 2))) * 2 - 1
        vertices = signs * prim.GetAttribute('size').Get() / 2
        faces = [[0,1,3,2], [4,5,7,6], [0,1,5,4], [2,3,7,6], [0,2,6,4], [1,3,7,5]]
        return vertices[np.asarray(faces)[:, [[0,1,2],[0,2,3]]]].reshape(-1,3,3)
    vertices = np.asarray(prim.GetAttribute('points').Get())
    counts = np.asarray(prim.GetAttribute('faceVertexCounts').Get())
    indices = np.asarray(prim.GetAttribute('faceVertexIndices').Get())
    starts = np.repeat(counts.cumsum()-counts, counts-2)
    second = np.arange(len(starts)) - np.repeat((counts-2).cumsum()-(counts-2), counts-2) + starts+1
    return vertices[indices[np.stack((starts, second, second+1), axis=1)]]


def scan():
    stage = Usd.Stage.Open(str(ASSETS / 'easy_jazzy.usd'))
    cache = UsdGeom.XformCache()
    base, = [p for p in stage.Traverse() if p.GetName() == 'base_link']
    sensor, = [p for p in stage.Traverse() if p.GetName() == 'ouster_dome_sensor']
    inv = cache.GetLocalToWorldTransform(base).GetInverse()

    def pose(p):
        return np.array(cache.GetLocalToWorldTransform(p)*inv)

    def angles(name):
        return np.deg2rad(np.array(sensor.GetAttribute(
            'omni:sensor:Core:emitterState:s001:' + name).Get(), dtype=float))

    az, el = angles('azimuthDeg'), angles('elevationDeg')
    rays = np.column_stack((np.cos(az)*np.cos(el), np.sin(az)*np.cos(el), np.sin(el)))
    mount = pose(sensor)
    directions = (rays @ mount[:3,:3]).astype('f')
    origin = mount[3,:3]
    scene = EmbreeScene()
    geometry = []
    for p in stage.Traverse():
        if p.GetTypeName() not in ('Mesh', 'Cube') or UsdGeom.Imageable(p).ComputeVisibility() == 'invisible':
            continue
        matrix = pose(p)
        geometry.append(triangles(p) @ matrix[:3,:3] + matrix[3,:3])
    mesh = TriangleMesh(scene, np.concatenate(geometry).astype('f'))
    starts = (origin + .5*directions).astype('f')
    distance = scene.run(starts, directions, query='DISTANCE') + .5
    ok = np.isfinite(distance) & (distance <= 200)
    return rays[ok]*distance[ok,None], origin + directions[ok]*distance[ok,None]


if __name__ == '__main__':
    raw, xyz = scan()
    print(len(raw), xyz.min(axis=0), xyz.max(axis=0))
