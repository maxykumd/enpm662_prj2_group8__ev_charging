"""RViz view of a URDF with joint sliders (no Gazebo).

  ros2 launch ev_charging_control display.launch.py          (real robot, UR5)
  ros2 launch ev_charging_control display.launch.py ur_type:=ur3 pedestal_height:=0.45
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory("ev_charging_control")
    real_share = get_package_share_directory("ev_charger_description")
    urdf_file = LaunchConfiguration("urdf_file")
    robot_description = ParameterValue(
        Command(["xacro ", urdf_file,
                 " ur_type:=", LaunchConfiguration("ur_type"),
                 " pedestal_height:=", LaunchConfiguration("pedestal_height")]), value_type=str)
    return LaunchDescription([
        DeclareLaunchArgument("urdf_file", default_value=os.path.join(real_share, "urdf", "master.urdf.xacro")),
        DeclareLaunchArgument("ur_type", default_value="ur5"),
        DeclareLaunchArgument("pedestal_height", default_value="0.64"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": robot_description}]),
        Node(package="joint_state_publisher_gui", executable="joint_state_publisher_gui"),
        Node(package="rviz2", executable="rviz2", arguments=["-d", os.path.join(share, "rviz", "view.rviz")]),
    ])
