# Barakuda LiDAR — ROS 2 Jazzy

The default `scene:=easy` runs the CPU port of the bundled cloth simulation filter (CSF). Select `medium` or `hard` to load the corresponding original profile. The ROS 2 navigation layer still uses NavFn A* and Regulated Pure Pursuit. The original customized MBF/TEB behavior and GPU parity remain unverified.

Build in the complete checkout. CMake installs the existing scene YAML files directly from nav_stack. Build dependencies include pybind11-dev and python3-dev. The CPU path uses python3-numpy, python3-scipy and python3-yaml.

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
| `--scene easy`, `medium`, `hard`, `baseline` | Select the mapping pipeline independently of the synthetic test |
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

### Reference path and remaining differences

The reference is commit `69640cf` in this repository. Follow [navigation.launch.xml](../nav_stack/src/Barakuda/barakuda_bringup/launch/modules/navigation.launch.xml) and [lidarsimtuned](../nav_stack/src/Barakuda/barakuda_bringup/config/lidarsimtuned). The checkout includes three named plugin profiles. The generic emc_plugin_config.yaml referenced by emc_setup.yaml is absent.

- [cloth.cpp](src/offroad_lidar/cloth.cpp) translates the inversion, springs, contact, and iteration rules of [csf_gpu.py](../nav_stack/src/Barakuda/elevation_mapping_cupy/elevation_mapping_cupy/script/elevation_mapping_cupy/fusion/csf_gpu.py). Hard-scene smoothing uses deterministic snapshots. CUDA writes in place. Floating point and write ordering can change results.
- [csf.py](src/offroad_lidar/csf.py) projects the cloth and highest returns onto the fixed odom grid. It uses the original 10 m half-width for the base layer and the scene-specific cloth crop. It retains boundary costs in odom. The original rolling GridMap, plugin scheduling and atomic cell collisions are approximated. The CPU implementation computes the current residual before inflation.
- The local 30 m window consumes /terrain_local (CSF residual). The global planner consumes /terrain_map (inflated residual). The original [inflation plugin](../nav_stack/src/Barakuda/elevation_mapping_cupy/elevation_mapping_cupy/script/elevation_mapping_cupy/plugins/inflation.py) accepts threshold and kernel_size. It ignores obstacle_threshold and inflation_radius_m in the profiles. Its effective defaults are 0.31 and 5 × 5. The parity test executes this plugin with NumPy adapters for the CuPy transfers.
- OccupancyGrid quantizes the MBF thresholds 0.15, 0.29 and 0.30. Nav2 adds its own clearance costs. As in astar_default.yaml, A* may cross unknown space in the three CSF profiles. The launch provides identity map → odom for simulation. The mapper preserves observed obstacles inside the footprint. Its separate elevation and variance estimates are diagnostics.
- The command gate reads [teb_default.yaml](../nav_stack/src/Barakuda/barakuda_bringup/config/lidarsimtuned/teb_default.yaml) and applies the differential-drive, independent-axis case of [saturateVelocity](../nav_stack/src/Barakuda/teb_local_planner/src/teb_local_planner_ros.cpp). It caps forward motion at the lower of the single layer and robot limits (2.78 m/s), reverse at 0.5 m/s and yaw at 1 rad/s. RPP requests 0.6 m/s nominally. The legacy dynamic reconfigure callback can overwrite max_vel_x. Runtime parity needs an original ROS 1 trace.
- The OSDome and wall tests are synthetic inputs. Scene selection loads parameters only. A matching GPU recording is required to quantify remaining differences.

### Experimental baseline

Use `scene:=baseline` for the earlier height-step heuristic with unknown-space traversal disabled. Tune the terrain section of src/offroad_lidar/config/nav2.yaml. The fixed 100.2 m square has 0.15 m cells. Lowest returns are fused with range-dependent noise. A vertical spread or abrupt height change of 0.22 m, or a slope of 35° along either grid axis, blocks a cell. Obstacles persist until observed clear after a one-second hold or until the eight-second observation history expires. Unknown space under the current footprint is seeded free only in the navigation grid. The controller receives a zero command after one second without usable scans in either simulated or monotonic time. The coefficients require calibration against sensor data.

## Isaac Sim 5.1 integration pending GPU validation

1. Run scripts/generate_dome_lidar.py from a scratch directory with NumPy. Convert the generated JSON to a single OmniLidar USD using the [NVIDIA converter](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/sensors/isaacsim_sensors_rtx_lidar.html). From the Isaac installation run `./python.sh tools/isaacsim.sensors.rtx/convert_lidar_json_to_usda.py --help` for the installed converter options.
2. Keep the resulting profile accessible relative to the generated scenes. Run `python3 scripts/prepare_isaac51.py /path/to/profile.usda` from the repository root with OpenUSD Python bindings. This regenerates assets/*_jazzy.usd. Enable isaacsim.ros2.bridge, open assets/easy_jazzy.usd and press Play.
3. For two hosts use a common ROS_DOMAIN_ID with Fast DDS UDP discovery on the LAN. Omit the LOCALHOST setting above. Launch the same ROS package with simulation time enabled (default). The simulator owns /clock, /imu/odometry, TF odom → base_link → os_sensor and /ouster/points. Verify timestamps and frame alignment before sending a NavigateToPose goal in odom. Nav2 sends Twist on /nav_cmd_vel through a map freshness check to /cmd_vel.
4. Run `ros2 launch offroad_lidar lidar.launch.py rviz:=true` for navigation. Verify /terrain_map coverage near the start and goal. Sparse returns can disconnect the free region. Record /clock, /tf, /tf_static, /imu/odometry and /ouster/points for offline checks.
