"""Adapt only the ROS bindings of the bundled TEB sources at configure time."""
from pathlib import Path
import ast
import re
import sys

source, build = map(Path, sys.argv[1:])
include = source / 'include/teb_local_planner'
files = list((include / 'g2o_types').glob('*.h'))
files += [include / name for name in (
    'recovery_behaviors.h', 'misc.h', 'pose_se2.h', 'distance_calculations.h', 'obstacles.h',
    'robot_footprint_model.h', 'planner_interface.h', 'teb_config.h',
    'timed_elastic_band.h', 'timed_elastic_band.hpp', 'optimal_planner.h')]
files += [source / 'src' / (name + '.cpp') for name in (
    'optimal_planner', 'obstacles', 'recovery_behaviors', 'timed_elastic_band')]


def adapt(text):
    text = re.sub(r'^#include [<"](ros/|tf/|base_local_planner/|teb_local_planner/(visualization|TrajectoryMsg|TebLocalPlannerReconfigureConfig))[^\n]*', '', text, flags=re.M)
    text = re.sub(r'^#include <(geometry_msgs|visualization_msgs|nav_msgs|std_msgs)/.*', '', text, flags=re.M)
    text = re.sub(r'(geometry_msgs|visualization_msgs|nav_msgs|std_msgs)::', r'\1::msg::', text)
    text = text.replace('tf::Pose', 'tf2::Transform').replace('tf::getYaw', 'tf2::getYaw')
    text = text.replace('tf::createQuaternionMsgFromYaw(_theta)', 'offroad::quaternion(_theta)')
    text = text.replace('base_local_planner::CostmapModel', 'offroad::CollisionModel')
    text = text.replace('TrajectoryPointMsg', 'offroad::TrajectoryPoint')
    text = text.replace('.time_from_start.fromSec(curr_time)', '.time_from_start = curr_time')
    text = re.sub(r'^  void (loadRosParamFromNodeHandle|reconfigure|checkDeprecated)\(.*', '', text, flags=re.M)
    # ROS 2 adapters publish paths directly from the optimized band.
    text = re.sub(r'void TebOptimalPlanner::(setVisualization|visualize)\([^\n]*\n\{.*?\n\}', '', text, flags=re.S)
    text = re.sub(r'if \(visualization_\)\s*\{\s*visualization_->publishInfeasibleRobotPose.*?\}', '', text, flags=re.S)
    text = re.sub(r'^  (void setVisualization|virtual void visualize\(\);|TebVisualizationPtr visualization_|setVisualization\(visual\)).*', '', text, flags=re.M)
    text = re.sub(r'TebVisualizationPtr visual( = TebVisualizationPtr\(\))?, ', '', text)
    text = text.replace('cfg, obstacles, visual, via_points', 'cfg, obstacles, via_points')
    text = text.replace('g2o::average_angle', 'offroad::average_angle').replace('g2o::sign', 'offroad::sign')
    text = re.sub(r'new (g2o::HyperGraphElementCreator<\w+>)', r'std::make_shared<\1>()', text)
    return '#include "bindings.hpp"\n' + text


for path in files:
    dest = build / path.relative_to(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    content = adapt(path.read_text())
    if not dest.exists() or dest.read_text() != content:
        dest.write_text(content)

# Keep the original ROS parameter-to-struct mapping and constructor defaults.
config = (source / 'src/teb_config.cpp').read_text()
with (build / 'parameters.inc').open('w') as stream:
    for key, field in re.findall(r'nh.param\("([\w]+)", ([\w.]+),', config):
        stream.write(f'load_param(params, "{key}", cfg.{field});\n')

# initialize() registers the callback after constructing the per-layer planner.
# Read literal definitions without executing ROS 1's parameter generator.
schema = ast.parse((source / 'cfg/TebLocalPlannerReconfigure.cfg').read_text())
defaults = {}
for call in ast.walk(schema):
    if isinstance(call, ast.Call) and getattr(call.func, 'attr', '') == 'add':
        key = ast.literal_eval(call.args[0])
        defaults[key] = ast.literal_eval(call.args[4])
callback = config.split('void TebConfig::reconfigure(')[1].split('void TebConfig::')[0]
with (build / 'initial_callback.inc').open('w') as stream:
    for field, key in re.findall(r'^  (\w+\.\w+) = cfg\.(\w+);', callback, re.M):
        value = str(defaults[key]).lower()
        stream.write(f'cfg.{field} = {value};\n')
        stream.write(f'load_param(params, "{key}", cfg.{field});\n')
