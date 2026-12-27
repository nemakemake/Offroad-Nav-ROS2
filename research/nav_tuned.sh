#!/usr/bin/env bash
# Experimental ROS 2 profile. Simulation only.
set -e
cd "$(dirname "$0")/.."
exec scripts/isaac51.sh nav csf_iterations:=500 csf_fill_gaps:=true \
  csf_gap_iterations:=1 csf_batch_sparse:=true inflate_unknown:=true \
  mbf_local_passes:=2 free_space_threshold:=0.10 \
  inscribed_inflation_obstacle_threshold:=0.14 lethal_obstacle_threshold:=0.15 \
  csf_inflation_threshold:=0.15 "$@"
