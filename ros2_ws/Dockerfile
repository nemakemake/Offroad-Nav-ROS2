# Build from the repository root with docker build -f ros2_ws/Dockerfile .
FROM ros:jazzy-ros-base
SHELL ["/bin/bash", "-c"]
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential cmake python3-colcon-common-extensions python3-dev python3-yaml python3-scipy \
    pybind11-dev libsuitesparse-dev libboost-thread-dev libyaml-cpp-dev libeigen3-dev \
    ros-jazzy-ament-cmake-pytest ros-jazzy-ament-cmake-gtest ros-jazzy-sensor-msgs-py \
    ros-jazzy-mbf-simple-nav ros-jazzy-libg2o ros-jazzy-navigation2 ros-jazzy-nav2-bringup \
    ros-jazzy-rviz2 ros-jazzy-nav2-rviz-plugins && rm -rf /var/lib/apt/lists/*
WORKDIR /offroad/nav_stack/src/Barakuda
COPY nav_stack/src/Barakuda/teb_local_planner/ teb_local_planner/
COPY nav_stack/src/Barakuda/barakuda_bringup/config/lidarsimtuned/ barakuda_bringup/config/lidarsimtuned/
COPY nav_stack/src/Barakuda/waypoint_manager/action/ waypoint_manager/action/
COPY nav_stack/src/Barakuda/elevation_mapping_cupy/elevation_mapping_cupy/script/elevation_mapping_cupy/plugins/inflation.py elevation_mapping_cupy/elevation_mapping_cupy/script/elevation_mapping_cupy/plugins/
WORKDIR /offroad/ros2_ws
COPY ros2_ws/src/ src/
COPY ros2_ws/ci.sh ./
COPY scripts/launch_jazzy.sh /offroad/scripts/
RUN source /opt/ros/jazzy/setup.bash && CMAKE_BUILD_PARALLEL_LEVEL=2 colcon build --executor sequential && \
    source install/local_setup.bash && colcon test --return-code-on-test-failure && colcon test-result --verbose
CMD ["/offroad/scripts/launch_jazzy.sh", "backend:=mbf"]
