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

CPU checks use separate environments. Run `python3 scripts/verify_isaac51.py` with NumPy and usd-core (tested with 26.11), then `ROS_DOMAIN_ID=96 python3 scripts/verify_bridge51.py` in a sourced Jazzy shell on an unused domain. These use the offline OSDome profile and synthetic ROS messages. Actual conversion, graph execution, RTX returns, physics and closed-loop navigation require validation on the GPU machine.

## Offline OSDome conversion without Kit, GPU or RTX

A ready-to-use profile is included. On the GPU workstation with ISAAC_SIM_PATH set, run
`scripts/isaac51.sh sim assets/profiles/osdome_cpu.usd --scene easy` to skip both conversion steps.
SHA-256 is `1b72f38d2c594764ef210ee848ce8761a7d68cb9f7c6b78bdb1115d052390b5d`.

Run from the checkout root with system NumPy and an isolated OpenUSD interpreter.
If needed, install python3-venv first. Skip venv creation and pip when an existing
USD_PYTHON environment already has usd-core.

```bash
python3 -m venv .isaac51/usd-env
export USD_PYTHON="$PWD/.isaac51/usd-env/bin/python"
"$USD_PYTHON" -m pip install usd-core==26.11 numpy
scripts/isaac51.sh profile
scripts/isaac51.sh convert-cpu
"$USD_PYTHON" scripts/verify_isaac51.py
```

The standalone converter also accepts explicit paths with
`"$USD_PYTHON" scripts/osdome_usd.py input.json output.usda`.
It targets the bundled 128 by 512 singleshot profile only. The wrapper writes
`.isaac51/osdome_cpu.usd` separately from the NVIDIA converter output.
Copy just that file to the same relative path on the GPU host or recreate it there.
Use a clean Kit shell with ISAAC_SIM_PATH set. Pass the file explicitly.

```bash
scripts/isaac51.sh sim .isaac51/osdome_cpu.usd --scene easy
```

In a separate ROS terminal run `scripts/isaac51.sh check --timeout 90`.
Record the driver, profile SHA-256, Kit log and check.json. For a driver comparison,
keep the profile identical on both runs. Test the NVIDIA converter separately.

The [5.1.0 NVIDIA source](https://github.com/isaac-sim/IsaacSim/blob/v5.1.0/source/tools/isaacsim.sensors.rtx/convert_lidar_json_to_usda.py#L40-L153)
uses registered attributes, uppercase tokens and one-based state names.
Plain usd-core lacks the registered schemas. We explicitly author the Core API
and types from the [Omni Sensors schema](https://docs.omniverse.nvidia.com/kit/docs/omni.usd.schema.omni_sensors/109.0.0/omni_sensors_schema.html).
The Core API includes s001. The CPU converter assigns one unique channelId per ray
from 1 through 65536 in emission order, preserving numberOfChannels=65536,
bank and rangeId. This matches the channel layout that passed the remote ROS
bridge check. The original JSON generator and NVIDIA converter are unchanged.

For a control run, use `scripts/isaac51.sh convert-cpu --original-channels`
after profile generation. It preserves the input IDs (0 through 127 repeated)
in `.isaac51/osdome_original.usd`. Pass this path explicitly to sim.
The standalone Python command accepts the same flag. The original mode
reproduces the previous CPU profile, which did not yield valid clouds in
the reported GPU trial.

Deliberate differences from NVIDIA's direct field lookup include mapping reportRateBaseHz
to patternFiringRateHz, wavelengthNm to waveLengthNm, effectiveApertureSize to
effectiveApertureSizeM, minReflectanceRange to minReflectionRangeM, and ranges
to rangesMinM/rangesMaxM. Average power has no direct peak-power equivalent.
The converter reports skipped fields and rejects missing emitter arrays.
CPU checks cover serialization, composition and transforms. Only Kit can verify
schema registration, active RTX returns and device-specific behavior.
