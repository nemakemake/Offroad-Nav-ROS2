"""Read-only comparison of USD drive geometry and recorded ROS command streams."""
import argparse
from pathlib import Path
import numpy as np


def drive(stage_path):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(stage_path))
    root = '/map/odom/odom/barakuda/'
    cache = UsdGeom.XformCache()
    base = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root+'base_link')).GetInverse()
    units = UsdGeom.GetStageMetersPerUnit(stage)
    controller = stage.GetPrimAtPath(root+'MotionGraph/differential_controller')
    result = {k: controller.GetAttribute('inputs:'+k).Get()
              for k in ('wheelDistance', 'wheelRadius', 'maxLinearSpeed', 'maxAngularSpeed')}
    graph = root+'MotionGraph/'
    links = {}
    missing = []
    for node in stage.GetPrimAtPath(graph.rstrip('/')).GetChildren():
        for attr in node.GetAttributes():
            if attr.GetName().startswith('inputs:') and attr.GetConnections():
                name = str(attr.GetPath()).removeprefix(graph)
                links[name] = []
                for src in attr.GetConnections():
                    key = str(src).removeprefix(graph)
                    if stage.GetAttributeAtPath(src):
                        links[name].append(key)
                    else:
                        missing.append((name, key))
    result['links'] = links
    result['missing'] = missing
    result['gain'] = stage.GetAttributeAtPath(graph+'constant_float.inputs:value').Get()
    result['joints'] = list(stage.GetAttributeAtPath(graph+'articulation_controller.inputs:jointNames').Get())
    for end in ('front', 'rear'):
        centers = []
        for side in ('left', 'right'):
            wheel = root+end+'_'+side+'_wheel_link'
            link = stage.GetPrimAtPath(wheel)
            center = np.array((cache.GetLocalToWorldTransform(link)*base).ExtractTranslation())
            centers.append(center)
            mesh = stage.GetPrimAtPath(wheel+'/collisions/roue/mesh')
            matrix = np.array(cache.GetLocalToWorldTransform(mesh)*base)
            points = np.asarray(mesh.GetAttribute('points').Get()) @ matrix[:3, :3]+matrix[3, :3]
            radii = np.linalg.norm((points-center)[:, [0, 2]], axis=1)*units
            result[end+'_'+side+'_radius'] = float(radii.max())
        result[end+'_track'] = float(abs(centers[0][1]-centers[1][1])*units)
    return result


def compare(folder):
    from analyze_bag import messages, TOPICS, ODOM, ns
    source = '/mbf_simple_server/cmd_vel'
    topics = {source: 'geometry_msgs/msg/TwistStamped', '/cmd_vel': TOPICS['/cmd_vel'],
              '/clock': TOPICS['/clock'], ODOM: TOPICS[ODOM]}
    streams = {source: [], '/cmd_vel': []}
    states = []
    clock = None
    for topic, msg, t in messages(folder/'bag', topics):
        if topic == '/clock':
            clock = ns(msg.clock)
        elif topic == ODOM:
            p = msg.pose.pose.position
            states.append((ns(msg.header.stamp), p.x, p.y, msg.twist.twist.linear.x))
        else:
            v = msg.twist if topic == source else msg
            if clock is None:
                raise ValueError('Command before clock')
            streams[topic].append((t, clock, v.linear.x, v.angular.z))
    original, forwarded = (np.array(streams[k]) for k in (source, '/cmd_vel'))
    def moving(a):
        return a[(a[:, 2:] != 0).any(axis=1)]
    a, b = moving(original), moving(forwarded)
    print(folder.name, 'nonzero MBF, Twist', len(a), len(b), 'same ordered vx,wz',
          np.array_equal(a[:, 2:], b[:, 2:]))
    if len(a) and np.array_equal(a[:, 2:], b[:, 2:]):
        print('bag time difference ms p50/p95', np.percentile((b[:, 0]-a[:, 0])/1e6, [50, 95]))
    # Hold the last command between ROS clock observations and bound the
    # integration by the first nonzero command and last odometry sample.
    odom = np.array(states)
    odom = odom[odom[:, 0] >= b[0, 1]]
    times = forwarded[:, 1]
    if np.any(np.diff(times) < 0) or np.any(np.diff(odom[:, 0]) < 0):
        raise ValueError('Reset in recorded clocks')
    dt = np.diff(np.clip(np.r_[times, odom[-1, 0]], odom[0, 0], odom[-1, 0]))/1e9
    command = dt @ abs(forwarded[:, 2])
    length = np.linalg.norm(np.diff(odom[:, 1:3], axis=0), axis=1).sum()
    print('integral of |cmd vx|, odom XY length, ratio', command, length, length/command)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='*')
    args = parser.parse_args()
    assets = Path(__file__).resolve().parents[1]/'assets'
    result = drive(assets/'easy.usd')
    print(result)
    if result != drive(assets/'easy_jazzy.usd'):
        raise ValueError('Drive dimensions or limits differ')
    for folder in args.folders:
        compare(folder)
