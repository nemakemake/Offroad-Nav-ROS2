# global_planner

Source: [ros-planning/navigation, global_planner at f44bb1f](https://github.com/ros-planning/navigation/tree/f44bb1fc2810399165115cc98b530fe4b9397c18/global_planner).
This is the Noetic source chosen for the external dependency. The exact ROS 1 binary used by the original vehicle is unknown.

Only the A* expansion, quadratic potential calculator, grid traceback and their base classes are included. See each file for its original license. The ROS 1 planner_core include has been replaced by the POT_HIGH constant, and the unknown-cell constant comes from Nav2. Endpoint and traceback accesses are bounded at the map edges. Trailing whitespace was removed. The ROS 2 adapter in ../mbf.cpp supplies the half-cell coordinate convention, border, plan reversal and forward orientation filter.
