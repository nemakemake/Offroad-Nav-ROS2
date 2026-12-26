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
python3 src/offroad_lidar/test/recovery.py --domain 88
python3 "$runner" --domain 89 --course stuck
python3 "$runner" --domain 90 --detour --grade 5 --csf-iterations 500
python3 "$runner" --domain 91 --detour --grade -10 --scene medium --csf-iterations 500
python3 "$runner" --domain 92 --detour --block-width 1.8 --grade 10 --csf-iterations 500 --mbf-local-passes 2
python3 "$runner" --domain 93 --detour --block-width 1.8 --grade -10 --scene medium --csf-iterations 500 --mbf-local-passes 2
python3 "$runner" --domain 94 --detour --isolated --csf-fill-gaps --grade 10 --csf-iterations 500
python3 "$runner" --domain 95 --detour --sparse --low-wall --inflate-unknown --csf-fill-gaps --gap-iterations 1 --grade -10 --csf-iterations 500 --mbf-local-passes 2
