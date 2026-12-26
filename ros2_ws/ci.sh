#!/usr/bin/env bash
# Run in a Jazzy environment, e.g. inside the CPU image.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
source install/local_setup.bash
colcon test --return-code-on-test-failure
colcon test-result --verbose
runner=src/offroad_lidar/test/run_smoke.py
python3 "$runner" --domain 81 --course blocked
python3 "$runner" --domain 82 --waypoints
python3 "$runner" --domain 83 --cancel-route
python3 "$runner" --domain 84 --inputs
python3 "$runner" --domain 85 --detour --freeze
python3 "$runner" --domain 86 --course long
python3 "$runner" --domain 87 --backend nav2
