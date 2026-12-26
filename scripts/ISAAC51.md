# Barakuda LiDAR on Isaac Sim 5.1.0

Run from the root of a complete checkout of branch `migration/jazzy-lidar`. Start with everything on the remote Ubuntu 24.04 workstation. Use an isolated simulation domain with no hardware. The wrapper defaults to ROS_DOMAIN_ID=51 and Fast DDS. Use the same ID in every terminal.

## ROS terminal

Install Jazzy Desktop and ros-dev-tools first. Then run

```bash
sudo apt install ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-xacro ros-jazzy-rmw-fastrtps-cpp ros-jazzy-mbf-simple-nav ros-jazzy-libg2o libsuitesparse-dev libboost-thread-dev libyaml-cpp-dev libeigen3-dev pybind11-dev python3-dev python3-numpy python3-scipy python3-yaml
scripts/isaac51.sh build
```

## Simulator terminal on the GPU workstation

Use a fresh shell without a ROS setup script or virtual environment. Set the directory containing python.sh from the standalone 5.1.0 installation. Use a graphical session for the NVIDIA converter, which starts SimulationApp.

```bash
export ISAAC_SIM_PATH="$HOME/isaacsim"
scripts/isaac51.sh profile
scripts/isaac51.sh convert
scripts/isaac51.sh sim --scene easy --gui
```

The original generator writes the OSDome JSON under .isaac51. The [5.1 converter](https://github.com/isaac-sim/IsaacSim/blob/v5.1.0/source/tools/isaacsim.sensors.rtx/convert_lidar_json_to_usda.py) writes a sibling .usd. Inspect warnings about skipped attributes. Use `convert --help` to investigate installation differences. Supply an existing single OmniLidar USD with `sim /absolute/path/profile.usd --scene easy` if needed.

Each sim run regenerates assets/*_jazzy.usd beside the originals and validates all three scenes before playback. Keep .isaac51 in place. Use `sim --prepare-only` for generation alone. Omit --gui for headless rendering after conversion. Use --frames 600 for a bounded run. Match easy, medium or hard in both terminals. Stop with Ctrl+C.

## Before motion

With simulation playing, run in the ROS terminal

```bash
scripts/isaac51.sh check --timeout 90 && scripts/isaac51.sh nav scene:=easy rviz:=true
```

Inspect .isaac51/check.json on failure. Check the [Jazzy bridge libraries](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_ros.html), domain and Play state first. For two hosts allow Fast DDS UDP discovery on the same trusted LAN and remove LOCALHOST restrictions. Run build, check and nav on the ROS host only.

The check observes clock, odometry, IMU, points, TF at scan time and a Twist subscriber. It never publishes motion. Before giving MBF/TEB a nearby free goal in RViz, verify cloud alignment and terrain coverage in odom. Check actual wheel response, stop and clearance manually. Save a bag in another ROS terminal for CPU replay

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=51 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ros2 bag record /clock /tf /tf_static /imu/odometry /ouster/imu /ouster/points /cmd_vel
```

## Scope and reproducibility

LiDAR only. Camera publishers are disabled. Original scene geometry and graph paths are retained. The ROS 1 plotting runner is separate. See [RTX LiDAR](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/sensors/isaacsim_sensors_rtx_lidar.html) and [ROS 2 RTX helper](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/py/source/extensions/isaacsim.ros2.bridge/docs/ogn/OgnROS2RtxLidarHelper.html).

CPU checks use separate environments. Run `python3 scripts/verify_isaac51.py` with NumPy and usd-core (tested with 26.11), then `ROS_DOMAIN_ID=96 python3 scripts/verify_bridge51.py` in a sourced Jazzy shell on an unused domain. These use a placeholder sensor and synthetic messages. Actual conversion, graph execution, RTX returns, physics and closed-loop navigation require validation on the GPU machine.
