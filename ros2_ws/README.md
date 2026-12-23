# Barakuda LiDAR — ROS 2 Jazzy

Experimental CPU baseline. The height-step classifier and Nav2 Regulated Pure Pursuit are provisional. The original lidarsimtuned pipeline uses CSF segmentation, MBF grid maps and a customized TEB controller. Synthetic tests exercise the ROS 2 interfaces. Fidelity to the original stack is still under evaluation.

Run from ros2_ws on Ubuntu 24.04 with Jazzy Desktop, ros-dev-tools, navigation2 and nav2_bringup installed.

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
colcon test
colcon test-result --verbose
source install/local_setup.bash
python3 src/offroad_lidar/test/run_smoke.py --domain 82 --detour --freeze --rviz
```

The runner launches the stack and fixture, then shuts down both. Choose a free local ROS domain. Each run publishes /clock, TF, odometry and synthetic PointCloud2 data. The planar model integrates forward and angular velocity from /cmd_vel.

| Option | Check |
| --- | --- |
| Default | Navigate 2 m on flat ground |
| `--obstacle` | Request a path around a wall without driving |
| `--detour` | Drive around the wall to (6, 0), checking the rectangular footprint at each sample |
| `--route` | NavigateThroughPoses via (2, 1) to (4, 0) in odom |
| `--dome` | Intersect synthetic 128 × 512 rays from the easy.usd mount with a flat plane |
| `--freeze` | Pause clock and scans during movement and check for a stop before resuming |
| `--record PATH` | Write input topics to a new rosbag2 directory |

## Replay and visualization

From ros2_ws after sourcing the workspace, run the following in terminal A.

```bash
python3 src/offroad_lidar/test/run_smoke.py --domain 82 --record /tmp/barakuda-input
export ROS_DOMAIN_ID=82 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch offroad_lidar lidar.launch.py navigation:=false rviz:=true
```

In terminal B, source ROS, set the same discovery parameters and replay the recorded clock.

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=82 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 bag play /tmp/barakuda-input
```

With navigation disabled, the mapper publishes no velocity commands. RViz displays measured cells from /elevation with green for free space and red for obstacles. The optional OccupancyGrid display can trigger a GLSL sampler error on some drivers. The PointCloud2 fields are x, y, z (m), variance (m² at last update), cost (0 or 100). Nav2 uses /terrain_map, including unknown cells (-1). Both outputs use the odom frame.

## CPU mapping

Tune the terrain section of src/offroad_lidar/config/nav2.yaml. The fixed 100.2 m square has 0.15 m cells. Lowest returns are fused with range-dependent noise. A vertical spread or abrupt height change of 0.22 m, or a slope of 35° along either grid axis, blocks a cell. Obstacles persist until observed clear after a one-second hold or until the eight-second observation history expires. Unknown space under the current footprint is seeded free only in the navigation grid. The controller receives a zero command after one second without usable scans in either simulated or monotonic time. The coefficients require calibration against sensor data.

## Isaac Sim 5.1 integration pending GPU validation

1. Run scripts/generate_dome_lidar.py from a scratch directory with NumPy. Convert the generated JSON to a single OmniLidar USD using the [NVIDIA converter](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/sensors/isaacsim_sensors_rtx_lidar.html). From the Isaac installation run `./python.sh tools/isaacsim.sensors.rtx/convert_lidar_json_to_usda.py --help` for the installed converter options.
2. Keep the resulting profile accessible relative to the generated scenes. Run `python3 scripts/prepare_isaac51.py /path/to/profile.usda` from the repository root with OpenUSD Python bindings. This regenerates assets/*_jazzy.usd. Enable isaacsim.ros2.bridge, open assets/easy_jazzy.usd and press Play.
3. For two hosts use a common ROS_DOMAIN_ID with Fast DDS UDP discovery on the LAN. Omit the LOCALHOST setting above. Launch the same ROS package with simulation time enabled (default). The simulator owns /clock, /imu/odometry, TF odom → base_link → os_sensor and /ouster/points. Verify timestamps and frame alignment before sending a NavigateToPose goal in odom. Nav2 sends Twist on /nav_cmd_vel through a map freshness check to /cmd_vel.
4. Run `ros2 launch offroad_lidar lidar.launch.py rviz:=true` for navigation. Verify /terrain_map coverage near the start and goal. Sparse returns can disconnect the free region. Record /clock, /tf, /tf_static, /imu/odometry and /ouster/points for offline checks.
