"""Check the ROS 1 optimizer against a freshly generated Jazzy port."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ROS1 = ROOT/'nav_stack/src/Barakuda/teb_local_planner'


def check_sources(port):
    def compare(path, start=None, end=None):
        expected = (ROS1/path).read_text()
        actual = (port/path).read_text()
        if start:
            def section(text):
                return text[text.index(start):text.index(end, text.index(start))]
            expected, actual = map(section, (expected, actual))
        else:
            actual = actual.removeprefix('#include "bindings.hpp"\n')
        expected = (expected.replace('#include <geometry_msgs/Twist.h>', '')
                    .replace('#include <base_local_planner/BaseLocalPlannerConfig.h>', '')
                    .replace('geometry_msgs::', 'geometry_msgs::msg::')
                    .replace('tf::Pose', 'tf2::Transform').replace('tf::getYaw', 'tf2::getYaw')
                    .replace('g2o::sign', 'offroad::sign'))
        assert expected == actual, path

    compare('src/optimal_planner.cpp', 'bool TebOptimalPlanner::optimizeTEB',
            'void TebOptimalPlanner::extractVelocity')
    compare('src/timed_elastic_band.cpp')
    edges = list(ROS1.glob('include/teb_local_planner/g2o_types/edge*.h'))
    assert len(edges) == 10
    for header in edges:
        compare(header.relative_to(ROS1))


def test_optimizer(tmp_path):
    subprocess.run([sys.executable, ROOT/'ros2_ws/src/offroad_teb/port.py', ROS1, tmp_path],
                   check=True)
    check_sources(tmp_path)
