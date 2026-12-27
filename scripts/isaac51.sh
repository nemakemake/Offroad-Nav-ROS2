#!/usr/bin/env bash
set -eo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
work="$root/.isaac51"
mkdir -p "$work"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-51}"
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
action="${1:-help}"
shift || true
case "$action" in
  profile)
    cd "$work"
    exec python3 "$root/scripts/generate_dome_lidar.py" ;;
  convert-cpu)
    output="$work/osdome_cpu.usd"
    if [[ "${1:-}" == --original-channels ]]; then output="$work/osdome_original.usd"; fi
    exec "${USD_PYTHON:-python3}" scripts/osdome_usd.py \
      "$work/osdome_singleshot_datasheet_spec.json" "$output" "$@" ;;
  check)
    source /opt/ros/jazzy/setup.bash
    exec python3 scripts/check_isaac51.py "$@" ;;
  nav)
    exec bash scripts/launch_jazzy.sh backend:=mbf "$@" ;;
  build)
    source /opt/ros/jazzy/setup.bash
    cd ros2_ws
    export CMAKE_BUILD_PARALLEL_LEVEL=2
    colcon build --symlink-install --executor sequential
    source install/local_setup.bash
    colcon test --return-code-on-test-failure
    colcon test-result --verbose
    exit ;;
  convert|sim) ;;
  *) echo 'Usage: scripts/isaac51.sh profile | convert-cpu [--original-channels] | convert [--help] | sim [PROFILE] [--scene easy] [--gui] | build | nav [scene:=easy] | check [--timeout 60]'; exit 2 ;;
esac
: "${ISAAC_SIM_PATH:?Set ISAAC_SIM_PATH to the Isaac Sim 5.1.0 installation directory}"
if [[ -n "${ROS_DISTRO:-}" || -n "${AMENT_PREFIX_PATH:-}" ]]; then
    echo 'Start Kit from a clean terminal without sourcing system ROS.' >&2
    exit 2
fi
kit="$(cd "$ISAAC_SIM_PATH" && pwd)"
if [[ ! -x "$kit/python.sh" ]]; then echo "Missing $kit/python.sh" >&2; exit 2; fi
if [[ -f "$kit/VERSION" ]] && ! grep -q '^5\.1\.0' "$kit/VERSION"; then
    echo "Expected Isaac Sim 5.1.0, found $(head -1 "$kit/VERSION")" >&2; exit 2
fi
profile="$work/osdome_singleshot_datasheet_spec"
if [[ "$action" == convert ]]; then
    converter="$kit/tools/isaacsim.sensors.rtx/convert_lidar_json_to_usda.py"
    if (( $# )); then exec "$kit/python.sh" "$converter" "$@"; fi
    [[ -s "$profile.json" ]] || { echo "Run scripts/isaac51.sh profile first" >&2; exit 2; }
    "$kit/python.sh" "$converter" --files "$profile.json" --model-name OSDome --model-vendor Ouster
    [[ -s "$profile.usd" ]] || { echo "Missing $profile.usd" >&2; exit 1; }
    exit 0
fi
if [[ -z "${1:-}" || "$1" == -* ]]; then set -- "$profile.usd" "$@"; fi
lib="$kit/exts/isaacsim.ros2.bridge/jazzy/lib"
[[ -d "$lib" ]] || { echo "Missing $lib" >&2; exit 2; }
export ROS_DISTRO=jazzy
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$kit/python.sh" "$root/scripts/run_isaac51.py" "$@"
