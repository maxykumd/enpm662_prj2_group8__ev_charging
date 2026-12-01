"""Gazebo Classic (gazebo11) + ros2_control for the arm.

  ros2 launch ev_charging_control gazebo.launch.py
  ros2 launch ev_charging_control gazebo.launch.py world:=/abs/path/suv_09m.world
  ros2 launch ev_charging_control gazebo.launch.py ur_type:=ur3 pedestal_height:=0.45

sim_bringup.launch.py includes this file, so it rarely needs to be started alone.

Starts gzserver/gzclient, robot_state_publisher, spawns the robot, then the
joint_state_broadcaster and arm_controller (JointTrajectoryController).

Default robot: the real one, ev_charger_description/urdf/master.urdf.xacro
(UR5 on a 0.64 m pedestal, CCS plug, wrist RGB camera).
Default world: ev_charger_description/worlds/sedan_06m.world (panel included).
"""
import os
import re
import subprocess

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.actions import RegisterEventHandler, SetEnvironmentVariable
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def robot_description_text(xacro_file, xacro_args):
    """Run xacro and return the URDF as ONE line with no XML comments.

    gazebo_ros2_control 0.4 hands robot_description to its controller_manager
    as a command-line parameter, which is parsed as YAML. XML comments and
    newlines can break that parse, and then /controller_manager never
    appears. (This is the same trick as ev_charger_description/sim_launch.py.)
    """
    command = ["xacro", xacro_file]
    for argument in xacro_args:
        command.append(argument)       # e.g. "ur_type:=ur3"
    xml = subprocess.check_output(command, text=True)
    xml = re.sub(r"<!--.*?-->", "", xml, flags=re.S)   # remove comments
    xml = re.sub(r"\s+", " ", xml)                      # one line
    return xml.strip()


def start_robot(context):
    """Runs once the launch arguments are known: robot_state_publisher, spawn, controllers."""
    urdf_file = LaunchConfiguration("urdf_file").perform(context)
    ur_type = LaunchConfiguration("ur_type").perform(context)
    pedestal_height = LaunchConfiguration("pedestal_height").perform(context)
    xacro_args = ["ur_type:=" + ur_type, "pedestal_height:=" + pedestal_height]
    robot_description = robot_description_text(urdf_file, xacro_args)

    rsp = Node(package="robot_state_publisher", executable="robot_state_publisher", output="screen",
               parameters=[{"robot_description": robot_description, "use_sim_time": True}])
    spawn = Node(package="gazebo_ros", executable="spawn_entity.py", output="screen",
                 arguments=["-topic", "robot_description", "-entity", "ev_arm"])
    jsb = Node(package="controller_manager", executable="spawner", output="screen",
               arguments=["joint_state_broadcaster", "--controller-manager", "/controller_manager",
                          "--controller-manager-timeout", "60"])
    arm = Node(package="controller_manager", executable="spawner", output="screen",
               arguments=["arm_controller", "--controller-manager", "/controller_manager",
                          "--controller-manager-timeout", "60"])

    actions = []
    actions.append(rsp)
    actions.append(spawn)
    # Controllers only after the robot exists in Gazebo, arm after the broadcaster
    actions.append(RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[jsb])))
    actions.append(RegisterEventHandler(OnProcessExit(target_action=jsb, on_exit=[arm])))
    return actions


def generate_launch_description():
    real_share = get_package_share_directory("ev_charger_description")
    world = LaunchConfiguration("world")
    gui = LaunchConfiguration("gui")

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("gazebo_ros"), "launch", "gazebo.launch.py")),
        launch_arguments={"world": world, "gui": gui}.items(),
    )

    # Model path: the real package's share folder (its worlds use
    # model://meshes/stl/vehicle_panel.stl).
    model_path = real_share
    old_model_path = os.environ.get("GAZEBO_MODEL_PATH", "")
    if old_model_path != "":
        model_path = model_path + ":" + old_model_path

    return LaunchDescription([
        DeclareLaunchArgument("urdf_file", default_value=os.path.join(real_share, "urdf", "master.urdf.xacro")),
        DeclareLaunchArgument("world", default_value=os.path.join(real_share, "worlds", "sedan_06m.world")),
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("ur_type", default_value="ur5", description="ur5 or ur3 (any ur_description type)"),
        DeclareLaunchArgument("pedestal_height", default_value="0.64", description="base_link height [m]"),
        SetEnvironmentVariable("GAZEBO_MODEL_PATH", model_path),
        gazebo,
        OpaqueFunction(function=start_robot),
    ])
