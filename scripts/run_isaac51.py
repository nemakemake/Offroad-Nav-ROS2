"""Remote Kit entry point for the Barakuda LiDAR scenes."""
import argparse
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    parser.add_argument('--scene', choices=['easy', 'medium', 'hard'], default='easy')
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--contacts', type=Path, help='New PhysX JSONL file for Barakuda')
    parser.add_argument('--rtx-clock', type=Path, help='New native frame log in an empty directory')
    parser.add_argument('--per-frame', action='store_true', help='Use original fullScan=false in session')
    parser.add_argument('--frames', type=int, default=0, help='0 runs until interrupted')
    parser.add_argument('--max-step-hz', type=int, default=0,
                        help='Limit steps per wall second without changing physics dt (0: unlimited)')
    args = parser.parse_args()
    if args.max_step_hz < 0:
        parser.error('--max-step-hz must be nonnegative')
    if (args.per_frame or args.rtx_clock) and args.scene != 'easy':
        parser.error('RTX timing experiment is limited to easy')
    period = 1.0 / args.max_step_hz if args.max_step_hz else 0
    profile = args.profile.resolve(strict=True)
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': not args.gui, 'renderer': 'RayTracedLighting'})
    contacts = None
    try:
        import omni.kit.app
        from isaacsim.core.utils.stage import open_stage, is_stage_loading
        from prepare_isaac51 import ASSETS, prepare
        manager = omni.kit.app.get_app().get_extension_manager()
        for ext in ('isaacsim.sensors.rtx', 'isaacsim.ros2.bridge'):
            manager.set_extension_enabled_immediate(ext, True)
            app.update()
            if not manager.is_extension_enabled(ext):
                raise RuntimeError(f'Could not enable {ext}')
        prepare(profile)
        if args.prepare_only:
            return
        from isaacsim.core.api import World
        path = ASSETS / f'{args.scene}_jazzy.usd'
        if not open_stage(str(path)):
            raise RuntimeError(f'Failed to open {path}')
        app.update()
        deadline = time.monotonic() + 180
        while is_stage_loading():
            if time.monotonic() >= deadline:
                raise TimeoutError(path)
            app.update()
        if args.contacts:
            from physx_contacts import ContactLog
            contacts = ContactLog(args.contacts)
        probe = None
        if args.per_frame or args.rtx_clock:
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'research'))
            from rtx_clock import ClockProbe, select_writer
            select_writer(not args.per_frame)
            if args.rtx_clock:
                probe = ClockProbe(args.rtx_clock)
        world = World()
        world.reset()
        world.play()
        print(f'Playing {path}. Run the ROS check in a separate terminal.', flush=True)
        frames = 0
        while app.is_running() and (not args.frames or frames < args.frames):
            if contacts:
                contacts.step = frames + 1
            tick = time.monotonic()
            world.step(render=True)
            if probe:
                probe.sample(world.current_time)
            if period:
                time.sleep(max(0., period - (time.monotonic() - tick)))
            frames += 1
    except KeyboardInterrupt:
        pass
    finally:
        if contacts:
            contacts.close()
        app.close()


if __name__ == '__main__':
    main()
