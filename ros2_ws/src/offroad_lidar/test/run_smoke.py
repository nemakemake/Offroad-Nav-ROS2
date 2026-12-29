"""Run an isolated launch, optionally recording inputs for offline replay."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--inputs', action='store_true')
    modes.add_argument('--obstacle', action='store_true')
    modes.add_argument('--detour', action='store_true')
    modes.add_argument('--dome', action='store_true')
    modes.add_argument('--cancel', action='store_true')
    modes.add_argument('--waypoints', action='store_true')
    modes.add_argument('--course', choices=['corridor', 'pair', 'moving', 'long', 'stuck', 'blocked'])
    modes.add_argument('--cancel-route', action='store_true')
    modes.add_argument('--route', action='store_true')
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--rate', type=float, default=1., choices=(.25, .5, 1.))
    parser.add_argument('--wall-offset', type=float, default=0.)
    parser.add_argument('--trace', action='store_true')
    parser.add_argument('--rviz', action='store_true')
    parser.add_argument('--scene', choices=['baseline', 'easy', 'medium', 'hard'], default='easy')
    parser.add_argument('--block-width', type=float, choices=(.15, .45, .9, 1.8))
    parser.add_argument('--mbf-local-passes', type=int, default=0, choices=(0, 1, 2))
    parser.add_argument('--csf-fill-gaps', action='store_true')
    parser.add_argument('--isolated', action='store_true')
    parser.add_argument('--low-wall', action='store_true')
    parser.add_argument('--gap-iterations', type=int, default=0)
    parser.add_argument('--inflate-unknown', action='store_true')
    parser.add_argument('--sparse', action='store_true')
    parser.add_argument('--grade', type=int, default=0, choices=(-15, -10, -5, 0, 5, 10, 15))
    parser.add_argument('--csf-adaptive', action='store_true')
    parser.add_argument('--csf-iterations', type=int, default=0)
    parser.add_argument('--record', type=Path)
    parser.add_argument('--backend', choices=['nav2', 'mbf'], default='mbf')
    parser.add_argument('--mbf-inflation', choices=['costmap', 'legacy'], default='costmap')
    parser.add_argument('--domain', required=True, type=int)
    args = parser.parse_args()
    if (args.inputs or args.cancel_route or args.course in ('blocked', 'long', 'stuck')) and args.backend != 'mbf':
        parser.error('This test requires MBF')
    if args.csf_adaptive and (args.scene not in ('easy', 'medium') or 0 < args.csf_iterations < 140):
        parser.error('Adaptive CSF requires easy or medium with cap >= 140')
    if not 0 <= args.csf_iterations <= 1000 or (args.csf_iterations and args.scene == 'baseline'):
        parser.error('Invalid CSF iteration setting for this scene')
    if args.gap_iterations and not args.csf_fill_gaps:
        parser.error('--gap-iterations requires --csf-fill-gaps')
    if (args.low_wall or args.sparse) and (not args.detour or args.block_width or args.scene == 'baseline'):
        parser.error('Low and sparse fixtures require --detour with CSF and no block')
    if args.isolated and (not args.detour or args.block_width):
        parser.error('--isolated requires --detour without --block-width')
    if args.csf_fill_gaps and args.scene == 'baseline':
        parser.error('baseline does not use CSF')
    if args.block_width and not args.detour:
        parser.error('--block-width requires --detour')
    if args.mbf_local_passes and (args.backend != 'mbf' or args.scene == 'baseline'):
        parser.error('--mbf-local-passes requires MBF and CSF')
    if args.grade and (args.dome or args.course or args.scene == 'baseline'):
        parser.error('--grade requires a CSF scene and a fixed synthetic plane')
    if args.waypoints and args.backend != 'mbf':
        parser.error('--waypoints requires MBF')
    if args.wall_offset and (not args.detour or not abs(args.wall_offset) < .65):
        parser.error('--wall-offset requires --detour and a wall crossing the direct path')
    if args.cancel and (args.backend != 'mbf' or args.freeze):
        parser.error('--cancel tests an active MBF ExePath without --freeze')
    os.environ.update(ROS_DOMAIN_ID=str(args.domain), ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST')
    processes = []
    try:
        if args.record:
            if args.record.exists():
                parser.error('Recording destination already exists')
            processes.append(subprocess.Popen([
                'ros2', 'bag', 'record', '-o', str(args.record), '--topics',
                '/clock', '/tf', '/tf_static', '/ouster/points', '/imu/odometry']))
        processes.append(subprocess.Popen([
            'ros2', 'launch', 'offroad_lidar', 'lidar.launch.py', f'scene:={args.scene}', f'backend:={args.backend}',
            f'mbf_local_passes:={args.mbf_local_passes}',
            f'csf_fill_gaps:={str(args.csf_fill_gaps).lower()}',
            f'csf_gap_iterations:={args.gap_iterations}',
            f'inflate_unknown:={str(args.inflate_unknown).lower()}',
            f'csf_batch_sparse:={str(args.sparse).lower()}',
            *(['free_space_threshold:=0.10', 'inscribed_inflation_obstacle_threshold:=0.14',
               'lethal_obstacle_threshold:=0.15', 'csf_inflation_threshold:=0.15'] if args.low_wall else []),
            f'csf_adaptive:={str(args.csf_adaptive).lower()}',
            f'csf_iterations:={args.csf_iterations}',
            f'mbf_inflation:={args.mbf_inflation}', f'rviz:={str(args.rviz).lower()}']))
        flags = [f'--{key}' for key in ('isolated', 'inputs', 'obstacle', 'waypoints', 'cancel', 'detour', 'route', 'dome', 'freeze', 'trace') if getattr(args, key)]
        flags.extend(['--rate', str(args.rate)])
        flags.extend(['--wall-offset', str(args.wall_offset)])
        flags.extend(['--grade', str(args.grade)])
        if args.low_wall:
            flags.append('--low-wall')
        if args.sparse:
            flags.append('--sparse')
        if args.block_width:
            flags.extend(['--block-width', str(args.block_width)])
        if args.course:
            flags.extend(['--course', args.course])
        if args.cancel_route:
            flags.extend(['--waypoints', '--cancel'])
        if args.backend == 'mbf':
            flags.append('--mbf')
        subprocess.run([sys.executable, Path(__file__).with_name('smoke.py'), *flags],
                       check=True, timeout=15 + 45 / args.rate)
        if any(proc.poll() is not None for proc in processes):
            raise RuntimeError('Launch or recorder exited prematurely')
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
        for proc in processes:
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=5)


if __name__ == '__main__':
    main()
