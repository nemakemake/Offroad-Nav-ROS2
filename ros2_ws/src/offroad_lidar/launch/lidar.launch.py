from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node, SetParameter
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = Path(get_package_share_directory('offroad_lidar')) / 'config/nav2.yaml'
    servers = {
        'controller_server': 'nav2_controller',
        'planner_server': 'nav2_planner',
        'behavior_server': 'nav2_behaviors',
        'bt_navigator': 'nav2_bt_navigator',
    }
    scene = LaunchConfiguration('scene')
    navigation = LaunchConfiguration('navigation')
    backend = LaunchConfiguration('backend')
    def enabled(name):
        return IfCondition(PythonExpression([
            "'", navigation, "'.lower() in ('true', '1') and '", backend, "' == '", name, "'"]))
    cost_defaults = {'free_space_threshold': '0.15', 'inscribed_inflation_obstacle_threshold': '0.29',
                     'lethal_obstacle_threshold': '0.30', 'csf_inflation_threshold': '0.31'}
    terrain_options = {
        'gpu_mapping': ParameterValue(LaunchConfiguration('gpu_mapping'), value_type=bool),
        'map_mode': LaunchConfiguration('map_mode'),
        'latest_tf': ParameterValue(LaunchConfiguration('latest_tf'), value_type=bool),
        'csf_clear_boundary': ParameterValue(LaunchConfiguration('csf_clear_boundary'), value_type=bool),
        'clear_observations': ParameterValue(LaunchConfiguration('clear_observations'), value_type=int),
        'load_map': ParameterValue(LaunchConfiguration('load_map'), value_type=str),
        'save_map': ParameterValue(LaunchConfiguration('save_map'), value_type=str),
        **{key: ParameterValue(LaunchConfiguration(key), value_type=float) for key in cost_defaults},
        'csf_gap_iterations': ParameterValue(LaunchConfiguration('csf_gap_iterations'), value_type=int),
        'inflate_unknown': ParameterValue(LaunchConfiguration('inflate_unknown'), value_type=bool),
        'csf_batch_sparse': ParameterValue(LaunchConfiguration('csf_batch_sparse'), value_type=bool),
        'backend': backend,
        'mbf_inflation': LaunchConfiguration('mbf_inflation'),
        'scene': scene,
        'mbf_local_passes': ParameterValue(LaunchConfiguration('mbf_local_passes'), value_type=int),
        'csf_fill_gaps': ParameterValue(LaunchConfiguration('csf_fill_gaps'), value_type=bool),
        'csf_adaptive': ParameterValue(LaunchConfiguration('csf_adaptive'), value_type=bool),
        'csf_iterations': ParameterValue(LaunchConfiguration('csf_iterations'), value_type=int),
        'navigation': ParameterValue(navigation, value_type=bool),
    }
    planner_options = {
        'GridBased.allow_unknown': ParameterValue(
            PythonExpression(["'", scene, "' != 'baseline'"]), value_type=bool),
    }
    return LaunchDescription([
        DeclareLaunchArgument('gpu_mapping', default_value='false', choices=['true','false']),
        DeclareLaunchArgument('map_mode', default_value='rolling', choices=['rolling', 'accumulated']),
        DeclareLaunchArgument('latest_tf', default_value='false', choices=['true','false']),
        DeclareLaunchArgument('csf_clear_boundary', default_value='false', choices=['true','false']),
        DeclareLaunchArgument('clear_observations', default_value='1'),
        DeclareLaunchArgument('load_map', default_value=''),
        DeclareLaunchArgument('save_map', default_value=''),
        *[DeclareLaunchArgument(key, default_value=value) for key, value in cost_defaults.items()],
        DeclareLaunchArgument('csf_gap_iterations', default_value='0'),
        DeclareLaunchArgument('inflate_unknown', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('csf_batch_sparse', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('scene', default_value='easy',
                              choices=['baseline', 'easy', 'medium', 'hard']),
        DeclareLaunchArgument('backend', default_value='nav2', choices=['mbf', 'nav2']),
        DeclareLaunchArgument('teb_failure_detector', default_value='false',
                              choices=['true', 'false'],
                              description='Experimental Barakuda FailureDetector with ROS recovery clock'),
        DeclareLaunchArgument('teb_oscillation_ros_time', default_value='false',
                              choices=['true', 'false'],
                              description='Use ROS node clock for Barakuda turn preference only'),
        DeclareLaunchArgument('teb_weight_viapoint', default_value='1.0',
                              choices=['1.0', '5.0'],
                              description='MBF TEB path weight: original 1.0 or turn trial 5.0'),
        DeclareLaunchArgument('mbf_inflation', default_value='costmap', choices=['costmap', 'legacy']),
        DeclareLaunchArgument('mbf_local_passes', default_value='0', choices=['0', '1', '2']),
        DeclareLaunchArgument('csf_fill_gaps', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('csf_adaptive', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('csf_iterations', default_value='0',
                              description='Fixed steps (0: scene default), or adaptive cap (0: original fall limit, otherwise 140..1000)'),
        DeclareLaunchArgument('navigation', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='false'),
        SetParameter(name='use_sim_time', value=ParameterValue(
            LaunchConfiguration('use_sim_time'), value_type=bool)),
        Node(package='offroad_lidar', executable='terrain.py',
             parameters=[str(config), terrain_options]),
        Node(package='tf2_ros', executable='static_transform_publisher',
             name='map_to_odom', arguments=['--frame-id', 'map', '--child-frame-id', 'odom'],
             condition=IfCondition(navigation)),
        Node(package='waypoint_manager', executable='waypoint.py', condition=enabled('mbf')),
        Node(package='mbf_simple_nav', executable='mbf_simple_nav_node',
             parameters=[str(config.with_name('mbf.yaml')), {
                 'TebLocalPlannerROS.use_failure_detector': ParameterValue(
                     LaunchConfiguration('teb_failure_detector'), value_type=bool),
                 'TebLocalPlannerROS.oscillation_ros_time': ParameterValue(
                     LaunchConfiguration('teb_oscillation_ros_time'), value_type=bool),
                 'TebLocalPlannerROS.weight_viapoint': ParameterValue(
                     LaunchConfiguration('teb_weight_viapoint'), value_type=float),
             }], condition=enabled('mbf')),
        *[Node(package=package, executable=name, name=name,
               parameters=[str(config), planner_options] if name == 'planner_server' else [str(config)],
               condition=enabled('nav2'),
               remappings=[('odom', '/imu/odometry'), ('cmd_vel', 'nav_cmd_vel')])
          for name, package in servers.items()],
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_navigation',
             condition=enabled('nav2'),
             parameters=[{'autostart': True, 'node_names': list(servers)}]),
        Node(package='rviz2', executable='rviz2', arguments=['-d', str(config.with_name('lidar.rviz'))],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
