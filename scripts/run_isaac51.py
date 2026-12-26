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
    parser.add_argument('--frames', type=int, default=0, help='0 runs until interrupted')
    args = parser.parse_args()
    profile = args.profile.resolve(strict=True)
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': not args.gui, 'renderer': 'RayTracedLighting'})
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
        world = World()
        world.reset()
        world.play()
        print(f'Playing {path}. Run the ROS check in a separate terminal.', flush=True)
        frames = 0
        while app.is_running() and (not args.frames or frames < args.frames):
            world.step(render=True)
            frames += 1
    except KeyboardInterrupt:
        pass
    finally:
        app.close()


if __name__ == '__main__':
    main()
