"""Gazebo Classic simulation of the UR5 EV charging robot."""

import os
import re
import subprocess

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _robot_description_xml(xacro_file):
    """Expand the xacro into a form gazebo_ros2_control 0.4 can parse.

    The plugin re-injects robot_description with --param name:=value, and that
    value is parsed as YAML. XML comments and newlines make the parse fail, the
    plugin returns before creating /controller_manager, and the arm is left
    uncontrolled.
    """
    xml = subprocess.check_output(['xacro', xacro_file], text=True)
    xml = re.sub(r'<!--.*?-->', '', xml, flags=re.S)
    return re.sub(r'\s+', ' ', xml).strip()


def _spawn_robot_and_controllers(context):
    pkg_share = get_package_share_directory('ev_charger_description')
    robot_description = _robot_description_xml(
        os.path.join(pkg_share, 'urdf', 'master.urdf.xacro')
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description,
            'use_sim_time': True,
        }],
    )

    spawn_robot = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        name='spawn_ur5',
        output='screen',
        arguments=[
            '-entity', 'ur5',
            '-topic', 'robot_description',
        ],
        parameters=[{'use_sim_time': True}],
    )

    joint_state_broadcaster = Node(
        package='controller_manager',
        executable='spawner',
        output='screen',
        arguments=[
            'joint_state_broadcaster',
            '--controller-manager', '/controller_manager',
            '--controller-manager-timeout', '60',
        ],
        parameters=[{'use_sim_time': True}],
    )
    arm_controller = Node(
        package='controller_manager',
        executable='spawner',
        output='screen',
        arguments=[
            'arm_controller',
            '--controller-manager', '/controller_manager',
            '--controller-manager-timeout', '60',
        ],
        parameters=[{'use_sim_time': True}],
    )
    # Both spawners start only after spawn_entity.py has exited successfully.
    load_controllers = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=spawn_robot,
            on_exit=[joint_state_broadcaster, arm_controller],
        )
    )
    return [robot_state_publisher, spawn_robot, load_controllers]


def generate_launch_description():
    pkg_share = get_package_share_directory('ev_charger_description')
    gazebo_ros_share = get_package_share_directory('gazebo_ros')

    world = LaunchConfiguration('world')
    world_path = PathJoinSubstitution([
        FindPackageShare('ev_charger_description'),
        'worlds',
        world,
    ])

    world_arg = DeclareLaunchArgument(
        'world',
        default_value='sedan_06m.world',
        description=(
            'World file in the package worlds/ directory. '
            'One of sedan_06m.world, suv_09m.world, angled_15deg.world.'
        ),
    )

    gazebo_server = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gazebo_ros_share, 'launch', 'gzserver.launch.py')
        ),
        launch_arguments={'world': world_path}.items(),
    )
    gazebo_client = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gazebo_ros_share, 'launch', 'gzclient.launch.py')
        ),
    )

    apriltag = Node(
        package='apriltag_ros',
        executable='apriltag_node',
        name='apriltag',
        output='screen',
        parameters=[
            os.path.join(pkg_share, 'config', 'apriltag_36h11.yaml'),
            {'use_sim_time': True},
        ],
        remappings=[
            ('image_rect', '/camera/image_raw'),
            ('camera_info', '/camera/camera_info'),
        ],
    )

    # tag +Y points from the socket toward the tag (panel +Y). The socket
    # center is 0.13 m back along that axis. The tag face sits 3.5 mm in
    # front of the socket face (tag box at x=-0.003, 1 mm thick), and tag +Z
    # points into the panel, so the socket face is +0.0035 m along tag Z.
    ev_port_frame = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='ev_port_frame_broadcaster',
        output='screen',
        arguments=[
            '--x', '0.0',
            '--y', '-0.13',
            '--z', '0.0035',
            '--roll', '0.0',
            '--pitch', '0.0',
            '--yaw', '0.0',
            '--frame-id', 'tag36h11:0',
            '--child-frame-id', 'ev_port_frame',
        ],
        parameters=[{'use_sim_time': True}],
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', os.path.join(pkg_share, 'config', 'sim.rviz')],
        parameters=[{'use_sim_time': True}],
    )

    return LaunchDescription([
        world_arg,
        gazebo_server,
        gazebo_client,
        OpaqueFunction(function=_spawn_robot_and_controllers),
        apriltag,
        ev_port_frame,
        rviz,
    ])
