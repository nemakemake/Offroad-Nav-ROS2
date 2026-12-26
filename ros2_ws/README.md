# Barakuda LiDAR — ROS 2 Jazzy

The default `scene:=easy` runs the CPU port of the bundled cloth simulation filter (CSF). Select `medium` or `hard` to load the corresponding original profile. Launch defaults to Nav2 with NavFn and Regulated Pure Pursuit. Use `backend:=mbf` for the experimental Barakuda TEB port in simulation. The smoke runner defaults to MBF. The legacy inflation profile reproduced a collision in the synthetic wall fixture. The MBF default now applies the configured global clearance to CSF. Keep the experimental controller disconnected from hardware.

Build in the complete checkout. CMake installs the existing scene YAML files directly from nav_stack. Build dependencies include pybind11-dev and python3-dev. The CPU path uses python3-numpy, python3-scipy and python3-yaml.

Run from ros2_ws on Ubuntu 24.04 with Jazzy Desktop, ros-dev-tools, navigation2 and nav2_bringup installed.

```bash
sudo apt install ros-jazzy-mbf-simple-nav ros-jazzy-libg2o libsuitesparse-dev libboost-thread-dev libyaml-cpp-dev libeigen3-dev pybind11-dev python3-dev python3-scipy python3-yaml
source /opt/ros/jazzy/setup.bash
CMAKE_BUILD_PARALLEL_LEVEL=2 colcon build --symlink-install --executor sequential
colcon test
colcon test-result --verbose
source install/local_setup.bash
python3 src/offroad_lidar/test/run_smoke.py --domain 82 --detour --freeze --rviz
```

The runner launches the stack and fixture, then shuts down both. Choose a free local ROS domain. Each run publishes /clock, TF, odometry and synthetic PointCloud2 data. The planar model integrates forward and angular velocity from /cmd_vel from the time each command arrives. The freeze interval is excluded from integration.

| Option | Check |
| --- | --- |
| `--scene easy`, `medium`, `hard`, `baseline` | Select the mapping pipeline independently of the synthetic test |
| `--backend mbf`, `--backend nav2` | Choose the action server |
| `--waypoints`, `--cancel-route` | Complete or cancel a two-pose Barakuda Waypoint action |
| `--course corridor`, `pair`, `moving` | Drive between walls, around a pair of walls or around a wall moving in synthetic scans |
| `--course stuck` | Hold odometry fixed and require a stop after ROBOT_STUCK |
| `--grade 5`, `--grade -10` | Add a noisy ramp in percent along the odom x axis |
| `--csf-iterations 500` | Override the cloth iteration budget for this run |
| `--course blocked` | Verify GetPath rejects a blocked goal without commanding motion |
| `--course long` | Drive 34 m on flat ground beyond the initial local window |
| `--inputs` | Set a live speed limit, reject an excessive value and publish four custom obstacle types away from the path |
| `--cancel` | Cancel a moving MBF ExePath and verify the stop |
| `--mbf-inflation costmap`, `legacy` | Use the configured global radius or the original CSF plugin defaults |
| `--wall-offset 0.4`, `--wall-offset -0.4` | Shift the obstacle along y in the detour test |
| `--trace` | Print pose, command, wall-clock command age and band size during a detour |
| `--rate 0.25`, `0.5`, `1.0` | Simulated seconds per wall second, default 1.0 |
| Default | Navigate 2 m on flat ground |
| `--obstacle` | Request a path around a wall without driving |
| `--detour` | Drive around the wall to (6, 0), checking the rectangular footprint at each sample |
| `--route` | Two MBF MoveBase goals or Nav2 NavigateThroughPoses via (2, 1) to (4, 0) in odom |
| `--dome` | Intersect synthetic 128 × 512 rays from the easy.usd mount with a flat plane |
| `--freeze` | Pause clock and scans during movement and check for a stop before resuming |
| `--record PATH` | Write input topics to a new rosbag2 directory |

## MBF and TEB on Jazzy

```bash
ros2 launch offroad_lidar lidar.launch.py backend:=mbf scene:=easy
```

The Jazzy mbf_simple_nav server loads two pluginlib adapters. In the odom frame use `/mbf_simple_server/get_path` for planning, `/mbf_simple_server/exe_path` for control and `/mbf_simple_server/move_base` for both. Inspect `/plan` and `/teb_trajectory` as nav_msgs/Path. The mapper gates TwistStamped from `/mbf_simple_server/cmd_vel` on scan freshness and publishes Twist on `/cmd_vel`.

- [port.py](src/offroad_teb/port.py) prepares the bundled [Barakuda optimizer](../nav_stack/src/Barakuda/teb_local_planner) in the CMake build directory. It adapts message types, g2o registration and the collision interface. The graph, edges, band and obstacle calculations are compiled from the checkout. The adapter loads the original single-layer polygon profile at initialization.
- [mbf.cpp](src/offroad_teb/mbf.cpp) uses [Noetic global_planner sources](src/offroad_teb/vendor/README.md) with astar_default.yaml. In navigation.launch.xml this profile overrides the initial planner rate with 5 Hz. The controller target is 12 Hz. Timings can exceed the 83 ms cycle on a laptop.
- [controller.cpp](src/offroad_teb/controller.cpp) implements the active differential-drive branch and the forced oscillation flag in the original wrapper. The port builds the original FailureDetector and includes horizon reduction. Marker feedback and alternative planners remain unverified. The ROS 2 server handles cancellation. Server timing and recovery semantics still need comparison against recorded ROS 1 runs.

### Reproducing the TEB size regression

The launch option `mbf_inflation:=costmap` applies to MBF in the three CSF scenes. This ROS 2 configuration change connects [costmap_global.yaml](../nav_stack/src/Barakuda/barakuda_bringup/config/lidarsimtuned/costmap_global.yaml) to the existing CSF plugin's iteration count. Select `mbf_inflation:=legacy` to reproduce the original single pass. Both modes use the same local obstacle cells, vehicle polygon, g2o edges, TEB weights and sample limit.

The original global costmap activates only MoveBaseGridMapLayer. The CSF plugin defaults to one 5 × 5 pass, extending the wall by 0.30 m along each grid axis. GridPath can then place a fixed local goal too close to the wall for a vehicle with a half-width of 0.60 m. In a recorded failure, the local goal at (2.775, −1.125) m was only 0.475 m beyond the wall end in y. The obstacle penalty acts on intermediate poses. During successive graph optimizations the band length and total time grew. [autoResize](../nav_stack/src/Barakuda/teb_local_planner/src/timed_elastic_band.cpp) split long intervals until the 500-interval limit yielded 501 poses.

The costmap mode derives five passes from the 1.50 m radius and 0.15 m resolution. The reference plugin uses a square kernel. Corners are more conservative than a circular buffer, and narrow corridors can close. The unit test compares arrays against the bundled plugin with the same iteration count. The ROS 1 launch did not connect these parameters automatically.

Run these trials sequentially in an isolated simulation. The last trial deliberately selects the legacy settings and may fail with a collision. The fixture checks the physical footprint independently of the costmap and rejects a band reaching the interval limit.

```bash
python3 src/offroad_lidar/test/run_smoke.py --domain 52 --detour --freeze --trace
python3 src/offroad_lidar/test/run_smoke.py --domain 54 --detour --wall-offset 0.4 --trace
python3 src/offroad_lidar/test/run_smoke.py --domain 53 --detour --wall-offset -0.4 --trace
python3 src/offroad_lidar/test/run_smoke.py --domain 51 --detour --scene medium --freeze --trace
python3 src/offroad_lidar/test/run_smoke.py --domain 50 --detour --scene hard --freeze --trace
python3 src/offroad_lidar/test/run_smoke.py --domain 71 --detour --mbf-inflation legacy --trace
```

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

### Laptop launch and MBF interfaces

After building, run `../scripts/launch_jazzy.sh backend:=mbf rviz:=true` from ros2_ws. It sources Jazzy, optional local dependencies in .deps/opt/ros/jazzy, and the workspace. Use an isolated domain for synthetic input.

- `/waypoint` uses [Waypoint.action](../nav_stack/src/Barakuda/waypoint_manager/action/Waypoint.action) and waypoint_manager.yml from the original checkout. Send 1–256 poses. The server reports zero-based indices, checks intermediate poses every 0.5 s within 1 m and waits for MBF success at the final pose. Concurrent routes are rejected. Cancellation propagates to MoveBase.
- Publish `costmap_converter_msgs/msg/ObstacleArrayMsg` on `/TebLocalPlannerROS/obstacles`. The plugin transforms vertices into odom. An empty array clears the previous set. The moving-wall fixture uses lidar returns and does not measure velocity prediction.
- Run `ros2 param set /mbf_simple_server TebLocalPlannerROS.max_vel_x 1.2` in a sourced terminal. Other live keys under the same prefix are max_vel_theta, xy_goal_tolerance, yaw_goal_tolerance, weight_obstacle, weight_viapoint, min_obstacle_dist and max_global_plan_lookahead_dist. Speed limits cannot exceed their initial profile values.
- [MBF 1.2.1](https://github.com/naturerobots/move_base_flex/blob/cf092cb0256f695aeaa187bb25e4f9121e285503/mbf_abstract_nav/src/abstract_planner_execution.cpp#L179) treats the original planner_patience=-1 as expired. Zero disables the deadline while preserving two retries.
### Recovery and stopping

The [lidarsimtuned profile](../nav_stack/src/Barakuda/barakuda_bringup/config/lidarsimtuned/move_base.yaml) declares an empty recovery plugin list. MBF recovery is enabled as in [Noetic](https://github.com/naturerobots/move_base_flex/blob/43063b9577ea11a122f65b6067ac9c76dfee92f0/mbf_abstract_nav/src/mbf_abstract_nav/__init__.py). Expect a warning about missing recovery plugins. After two global planner retries or four failed controller retries, MBF reports the failure to the client. The controller stops on each failed attempt. No additional turning, reversing or clearing maneuver is configured. The TEB horizon guard and forced oscillation flag follow Barakuda. A contiguous path normally leaves the guard false.

Run `python3 src/offroad_lidar/test/recovery.py --domain 88` on an isolated domain. The test drives the actual MBF server with synthetic costmaps, odometry and TF. It checks planner and controller failures, cancellation during retry, patience, a wall disappearing mid-action, oscillation and the next goal. It injects arrival after observing forward motion. Only this fixture temporarily shortens patience and enables the MBF oscillation timeout.

In Jazzy 1.2.1 the controller can publish a nonzero command just before reporting ROBOT_STUCK. The terrain node forwards MBF commands only while ExePath is accepted or executing and the map is fresh. It sends zero when execution ends. This additional stop applies to the simulation output /cmd_vel.

### Slope experiments

From ros2_ws in the sourced environment run

```bash
python3 src/offroad_lidar/test/slopes.py > slopes.csv
python3 src/offroad_lidar/test/slopes.py --widths > blocks.csv
python3 src/offroad_lidar/test/run_smoke.py --domain 90 --detour --grade 5 --csf-iterations 500
```

The launch argument `csf_iterations:=0` keeps the YAML value. Values 1–1000 override the budget in memory, subject to the original 4 m fall limit. With time step 0.3 the 100 iterations in easy and medium allow about 0.545 m of free fall including the initial 0.5 m gap. A slope can therefore leave a large residual. On the noisy 8 m square fixture, 500 steps eliminated false lethal cells at 0, ±5, ±10 and ±15 percent while preserving the thin wall. The hard profile also passed with its original step of 0.5.

Keep 500 experimental. On wider raised blocks the cloth can settle on the top surface. In 24 of 36 block trials per easy and medium profile at 500 steps, the local center was free even though the inflated global center was lethal. Global inflation can mask this local error. The fixture varies height and horizontal position without modeling chassis pitch, traction or RTX returns.

### Wide obstacles on ramps

The original local costmap reads the uninflated CSF residual. On a raised flat surface the cloth can settle onto the top, leaving a small residual in the middle. To test a different input to MBF, use `backend:=mbf mbf_local_passes:=2 csf_iterations:=500` for easy or medium. For hard omit the iteration override. The default `mbf_local_passes:=0` preserves the original local layer.

The optional setting applies the existing [inflation plugin](../nav_stack/src/Barakuda/elevation_mapping_cupy/elevation_mapping_cupy/script/elevation_mapping_cupy/plugins/inflation.py) logic to a copy of the local residual before conversion to MBF costs. Global inflation, unknown cells and the stored residual stay unchanged. One pass expands detected cells by 0.30 m along each axis and two by 0.60 m. In 108 synthetic block cases with the above iteration settings, one pass missed the center 49 times and two passes covered all centers. This compensates for gaps near detected edges. It cannot recover an obstacle without detected edges and may narrow traversable gaps.

```bash
python3 src/offroad_lidar/test/slopes.py --widths --mbf-local-passes 2 > blocks.csv
python3 src/offroad_lidar/test/run_smoke.py --domain 92 --detour --block-width 1.8 --grade 10 --csf-iterations 500 --mbf-local-passes 2
```

The moving fixture raises ground samples by 0.5 m within a 1.3 m span across the path. Block width is measured along x. The robot drives from x=0 to x=8 m. At each sampled pose the test checks the rectangular body against the entire block using separating axes. The reported clearance is a lower bound at those samples.

### Completely missed returns

Run these checks in the sourced workspace. The first two count lethal cells on the target before inflation. The final run removes ground samples around a wall and tests the resulting detour.

```bash
python3 src/offroad_lidar/test/misses.py
python3 src/offroad_lidar/test/misses.py --fill-gaps
python3 src/offroad_lidar/test/run_smoke.py --domain 94 --detour --isolated --csf-fill-gaps --grade 10 --csf-iterations 500
```

The Barakuda preprocessing mask rejects any zero coordinate, while the pointcloud_csf_base_layer kernel uses OR. This port uses the kernel rule for both grids. A finite return on a sensor axis or in its horizontal plane is valid. The all-zero placeholder is rejected. Computed cloth height zero is a valid height.

For sparse returns separated from the ground, use `csf_fill_gaps:=true` at launch. This opt-in adaptation applies the original [MinFilter](../nav_stack/src/Barakuda/elevation_mapping_cupy/elevation_mapping_cupy/script/elevation_mapping_cupy/plugins/min_filter.py) neighborhood and iteration settings to missing cloth inputs using synchronous CPU passes. The unobserved cells themselves remain unknown on a fresh output map. This can change the surface near holes and needs validation on real scans. It cannot detect an object with no returns. The minimum cloud size, crop and 0.30 m lethal residual threshold remain unchanged. The 0.20 m control is below this threshold.

### Short packets and low obstacles

The original GPU filter requires 100 cropped returns. The MBF conversion uses free, inscribed and lethal thresholds of 0.15, 0.29 and 0.30 m. The [inflation plugin](../nav_stack/src/Barakuda/elevation_mapping_cupy/elevation_mapping_cupy/script/elevation_mapping_cupy/plugins/inflation.py) seeds expansion strictly above 0.31 m. The launch defaults preserve those settings.

For a separate CPU experiment with 20 cm walls, use these options together in an isolated simulation.

```bash
../scripts/launch_jazzy.sh backend:=mbf csf_batch_sparse:=true csf_fill_gaps:=true \
  csf_gap_iterations:=1 csf_iterations:=500 mbf_local_passes:=2 inflate_unknown:=true \
  free_space_threshold:=0.10 inscribed_inflation_obstacle_threshold:=0.14 \
  lethal_obstacle_threshold:=0.15 csf_inflation_threshold:=0.15
```

- Short packets are transformed independently into odom and combined in disjoint batches spanning less than one second of sensor time. A dense scan discards pending fragments. An incomplete batch cannot refresh the command gate. Moving objects can leave displaced returns.
- One MinFilter pass limits the spread of lower elevations across a sparse slope. A zero override uses the profile count.
- The optional global inflation policy also marks unknown cells inside the dilated obstacle mask. Unknown cells never seed expansion. Local costs retain unknowns. This is a ROS 2 adaptation. The original plugin preserves NaNs, allowing A* to route through gaps next to obstacles.
- The lower thresholds are experimental residual settings. Object height and the measured residual can differ. The synthetic wall provides known returns and the fixture does not simulate ray occlusion.

```bash
python3 src/offroad_lidar/test/sparse.py > sparse.csv
python3 src/offroad_lidar/test/run_smoke.py --domain 95 --detour --sparse --low-wall --inflate-unknown --csf-fill-gaps --gap-iterations 1 --grade -10 --csf-iterations 500 --mbf-local-passes 2
```

The CSV compares two configurations at a common 500 cloth iterations with gap filling enabled. Both use the same deterministic noise and sampling. The tuned configuration also uses the above batching, thresholds, one gap pass and inflation settings. Each 50 or 99 point packet is one half of a scan. The live fixture alternates two 80 point packets.

### Reproducing CPU checks

Run `./ci.sh` after building in a sourced Jazzy environment with domains 81–95 free. To build the optional CPU image from the repository root, run `docker build -f ros2_ws/Dockerfile -t offroad-jazzy .` then `docker run --rm offroad-jazzy ./ci.sh`. The default image command starts MBF without a simulator.

To generate a terrain mesh separately, install `usd-core==26.11`, `perlin-noise==1.14` and NumPy in a Python environment. Run `python3 ../scripts/terrain_cpu.py /tmp/terrain.usda` from ros2_ws with a new output path. The script calls the bundled terrain generator, writes a Z-up collision mesh in meters and checks the saved geometry. Physics and RTX sensor behavior require Isaac Sim.

### Reference path and remaining differences

The reference is commit `69640cf` in this repository. Follow [navigation.launch.xml](../nav_stack/src/Barakuda/barakuda_bringup/launch/modules/navigation.launch.xml) and [lidarsimtuned](../nav_stack/src/Barakuda/barakuda_bringup/config/lidarsimtuned). The checkout includes three named plugin profiles. The generic emc_plugin_config.yaml referenced by emc_setup.yaml is absent.

- [cloth.cpp](src/offroad_lidar/cloth.cpp) translates the inversion, springs, contact, and iteration rules of [csf_gpu.py](../nav_stack/src/Barakuda/elevation_mapping_cupy/elevation_mapping_cupy/script/elevation_mapping_cupy/fusion/csf_gpu.py). Hard-scene smoothing uses deterministic snapshots. CUDA writes in place. Floating point and write ordering can change results.
- [csf.py](src/offroad_lidar/csf.py) projects the cloth and highest returns onto the fixed odom grid. It uses the original 10 m half-width for the base layer and the scene-specific cloth crop. It retains boundary costs in odom. For MBF the residual rolls in 0.15 m cells with a 200 × 200 local window. Uncovered strips and global cells outside the window are unknown. Plugin scheduling and atomic cell collisions remain approximations. The CPU implementation computes the current residual before inflation.
- The local 30 m window consumes /mbf_local_costmap (CSF residual). The MBF global planner consumes /mbf_global_costmap (inflated residual). The original [inflation plugin](../nav_stack/src/Barakuda/elevation_mapping_cupy/elevation_mapping_cupy/script/elevation_mapping_cupy/plugins/inflation.py) accepts threshold and kernel_size. It ignores obstacle_threshold and inflation_radius_m in the profiles. Its effective defaults are 0.31 and 5 × 5. The parity test executes this plugin with NumPy adapters for the CuPy transfers.
- MBF uses nav2_msgs/Costmap with thresholds 0.15, 0.29 and 0.30. Both plugins clear the padded footprint and adjacent cells in their private copies. Nav2 uses a quantized OccupancyGrid. Nav2 adds its own clearance costs. As in astar_default.yaml, A* may cross unknown space in the three CSF profiles. The launch provides identity map → odom for simulation. The mapper preserves observed obstacles inside the footprint. Its separate elevation and variance estimates are diagnostics.
- The command gate reads [teb_default.yaml](../nav_stack/src/Barakuda/barakuda_bringup/config/lidarsimtuned/teb_default.yaml) and applies the differential-drive, independent-axis case of [saturateVelocity](../nav_stack/src/Barakuda/teb_local_planner/src/teb_local_planner_ros.cpp). It caps forward motion at the lower of the single layer and robot limits (2.78 m/s), reverse at 0.5 m/s and yaw at 1 rad/s. RPP requests 0.6 m/s nominally. The optimizer applies the original startup callback after the per-layer assignment. Its internal max_vel_x returns to the YAML value of 5 m/s. The independent output gate retains the 2.78 m/s limit. The startup values come from the bundled cfg definitions and YAML. The live ROS 2 parameters below cover a subset of dynamic_reconfigure.
- The OSDome and wall tests are synthetic inputs. Scene selection loads parameters only. A matching GPU recording is required to quantify remaining differences.

### Experimental baseline

Use `backend:=nav2 scene:=baseline` for the earlier height-step heuristic with unknown-space traversal disabled. Tune the terrain section of src/offroad_lidar/config/nav2.yaml. The fixed 100.2 m square has 0.15 m cells. Lowest returns are fused with range-dependent noise. A vertical spread or abrupt height change of 0.22 m, or a slope of 35° along either grid axis, blocks a cell. Obstacles persist until observed clear after a one-second hold or until the eight-second observation history expires. Unknown space under the current footprint is seeded free only in the navigation grid. The controller receives a zero command after one second without usable scans in either simulated or monotonic time. The coefficients require calibration against sensor data.

## Isaac Sim 5.1 integration pending GPU validation

1. Run scripts/generate_dome_lidar.py from a scratch directory with NumPy. Convert the generated JSON to a single OmniLidar USD using the [NVIDIA converter](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/sensors/isaacsim_sensors_rtx_lidar.html). From the Isaac installation run `./python.sh tools/isaacsim.sensors.rtx/convert_lidar_json_to_usda.py --help` for the installed converter options.
2. Keep the resulting profile accessible relative to the generated scenes. Run `python3 scripts/prepare_isaac51.py /path/to/profile.usda` from the repository root with OpenUSD Python bindings. This regenerates assets/*_jazzy.usd. Enable isaacsim.ros2.bridge, open assets/easy_jazzy.usd and press Play.
3. For two hosts use a common ROS_DOMAIN_ID with Fast DDS UDP discovery on the LAN. Omit the LOCALHOST setting above. Launch the same ROS package with simulation time enabled (default). The simulator owns /clock, /imu/odometry, TF odom → base_link → os_sensor and /ouster/points. Verify timestamps and frame alignment before sending a NavigateToPose goal in odom. Nav2 sends Twist on /nav_cmd_vel through a map freshness check to /cmd_vel.
4. Run `ros2 launch offroad_lidar lidar.launch.py rviz:=true` for navigation. Verify /terrain_map coverage near the start and goal. Sparse returns can disconnect the free region. Record /clock, /tf, /tf_static, /imu/odometry and /ouster/points for offline checks.
