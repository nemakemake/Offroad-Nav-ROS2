from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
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
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('navigation', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='false'),
        SetParameter(name='use_sim_time', value=ParameterValue(
            LaunchConfiguration('use_sim_time'), value_type=bool)),
        Node(package='offroad_lidar', executable='terrain.py',
             parameters=[str(config), {'navigation': ParameterValue(
                 LaunchConfiguration('navigation'), value_type=bool)}]),
        *[Node(package=package, executable=name, name=name, parameters=[str(config)],
               condition=IfCondition(LaunchConfiguration('navigation')),
               remappings=[('odom', '/imu/odometry'), ('cmd_vel', 'nav_cmd_vel')]) for name, package in servers.items()],
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_navigation',
             condition=IfCondition(LaunchConfiguration('navigation')),
             parameters=[{'autostart': True, 'node_names': list(servers)}]),
        Node(package='rviz2', executable='rviz2', arguments=['-d', str(config.with_name('lidar.rviz'))],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
