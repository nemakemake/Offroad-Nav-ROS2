#!/usr/bin/env bash
set -e
ws="$(cd "$(dirname "${BASH_SOURCE[0]}")/../ros2_ws" && pwd)"
source /opt/ros/jazzy/setup.bash
prefix="$ws/.deps/opt/ros/jazzy"
if [[ -d "$prefix" ]]; then
    export AMENT_PREFIX_PATH="$prefix:$AMENT_PREFIX_PATH"
    export PYTHONPATH="$prefix/lib/python3.12/site-packages:$PYTHONPATH"
    export LD_LIBRARY_PATH="$prefix/lib/x86_64-linux-gnu:$prefix/lib:$LD_LIBRARY_PATH"
fi
source "$ws/install/local_setup.bash"
exec ros2 launch offroad_lidar lidar.launch.py "$@"
