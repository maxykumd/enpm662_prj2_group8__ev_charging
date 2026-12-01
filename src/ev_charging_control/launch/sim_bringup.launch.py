"""Full simulation: Gazebo + arm + port panel for a preset + port pose + FSM.

  ros2 launch ev_charging_control sim_bringup.launch.py preset:=sedan
  ros2 launch ev_charging_control sim_bringup.launch.py preset:=angled trials:=10
  # another arm: everything arm-specific comes from config/robots/<robot>.yaml
  ros2 launch ev_charging_control sim_bringup.launch.py robot:=ur3
  # dock using the camera and AprilTag instead of ground truth (needs apriltag_ros):
  ros2 launch ev_charging_control sim_bringup.launch.py use_apriltag:=true

Arguments: robot (ur5|ur3, picks config/robots/<robot>.yaml), preset
(sedan|suv|angled), trials, urdf_file, kinematics_source (urdf|dh),
use_sim_port_pose (ground truth + noise as the port pose), use_apriltag
(port pose from the camera instead; ground truth is then only used to
score the result), start_fsm, gui.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from ev_charging_control.presets import load_presets
from ev_charging_control.task_frames import vehicle_panel_pose


def start_everything(context):
    """Runs once the launch arguments are known. Reads the robot profile and
    starts Gazebo, the panel, the port pose sim and the FSM to match it."""
    real = get_package_share_directory("ev_charger_description")
    ctrl = get_package_share_directory("ev_charging_control")

    # ---- The robot profile: the ONE file that changes per arm ----
    robot = LaunchConfiguration("robot").perform(context)
    profile_file = os.path.join(ctrl, "config", "robots", robot + ".yaml")
    cfg = load_presets(profile_file)
    ur_type = cfg["ur_type"]
    pedestal_height = str(cfg["pedestal_height"])
    home = cfg["home"]

    preset_name = LaunchConfiguration("preset").perform(context)
    preset = cfg["presets"][preset_name]
    urdf_file = LaunchConfiguration("urdf_file").perform(context)

    actions = []

    # ---- Gazebo world + panel ----
    if "world" in preset:
        # A world from the real package that already has the panel at this
        # preset (test_kinematics.py checks that the profile and world agree).
        world = os.path.join(real, "worlds", preset["world"])
    else:
        # No world for this preset (e.g. the UR3 profile): start an empty
        # world, then spawn the real panel where the profile says.
        world = os.path.join(ctrl, "worlds", "empty_bay.world")
        x, y, z, R, P, Y = vehicle_panel_pose(preset)
        sdf = os.path.join(real, "models", "vehicle_panel", "model.sdf")
        actions.append(Node(package="gazebo_ros", executable="spawn_entity.py", output="screen",
                            arguments=["-file", sdf, "-entity", "vehicle_panel",
                                       "-x", str(x), "-y", str(y), "-z", str(z),
                                       "-R", str(R), "-P", str(P), "-Y", str(Y)]))

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(ctrl, "launch", "gazebo.launch.py")),
        launch_arguments={"urdf_file": urdf_file,
                          "world": world,
                          "ur_type": ur_type,
                          "pedestal_height": pedestal_height,
                          "gui": LaunchConfiguration("gui")}.items())
    actions.insert(0, gazebo)

    # ---- Where the port pose comes from ----
    # use_apriltag:=true  -> the camera: apriltag_ros + tag_pose_bridge publish
    #                        the TAG pose, port_pose_sim only publishes the truth
    #                        (for scoring), and the FSM applies tag_in_port.
    # otherwise           -> port_pose_sim publishes ground truth + noise.
    use_apriltag = LaunchConfiguration("use_apriltag").perform(context).lower() == "true"
    use_sim_port_pose = LaunchConfiguration("use_sim_port_pose").perform(context).lower() == "true"
    publish_sim_estimate = use_sim_port_pose and not use_apriltag
    actions.append(Node(package="ev_charging_control", executable="port_pose_sim", output="screen",
                        parameters=[{"presets_file": profile_file, "preset": preset_name,
                                     "publish_estimate": publish_sim_estimate,
                                     "use_sim_time": True}]))
    if use_apriltag:
        actions.append(Node(package="ev_charging_control", executable="tag_pose_bridge", output="screen",
                            parameters=[{"tag_in_port_xyz": cfg["tag_in_port"]["xyz"],
                                         "tag_in_port_rpy": cfg["tag_in_port"]["rpy"],
                                         "use_sim_time": True}]))

    # ---- Docking state machine: robot.yaml + the arm-specific values ----
    robot_yaml = os.path.join(ctrl, "config", "robot.yaml")
    xacro_command = ["xacro ", urdf_file, " ur_type:=", ur_type, " pedestal_height:=", pedestal_height]
    fsm = Node(package="ev_charging_control", executable="docking_fsm", output="screen",
               condition=IfCondition(LaunchConfiguration("start_fsm")),
               parameters=[robot_yaml, {
                   "use_sim_time": True,
                   "ur_type": ur_type,
                   "home_tcp_xyz": home["tcp_xyz"],
                   "home_pitch_down_deg": float(home["pitch_down_deg"]),
                   "home_q_seed": home["q_seed"],
                   "kinematics_source": LaunchConfiguration("kinematics_source"),
                   "robot_description": ParameterValue(Command(xacro_command), value_type=str),
                   "trials": ParameterValue(LaunchConfiguration("trials"), value_type=int),
                   "scenario_label": preset_name,
                   "pose_is_tag": use_apriltag,
                   "tag_in_port_xyz": cfg["tag_in_port"]["xyz"],
                   "tag_in_port_rpy": cfg["tag_in_port"]["rpy"],
               }])
    # Give Gazebo + controllers time to come up before the FSM starts.
    actions.append(TimerAction(period=8.0, actions=[fsm]))
    return actions


def generate_launch_description():
    real = get_package_share_directory("ev_charger_description")

    # apriltag_ros on the wrist camera (settings from ev_charger_description).
    # tag_pose_bridge (started in start_everything) broadcasts ev_port_frame.
    # tag_pose_bridge (started in start_everything) turns the tag TF into
    # /ev/port_pose for the state machine.
    apriltag = Node(package="apriltag_ros", executable="apriltag_node", name="apriltag", output="screen",
                    condition=IfCondition(LaunchConfiguration("use_apriltag")),
                    parameters=[os.path.join(real, "config", "apriltag_36h11.yaml"), {"use_sim_time": True}],
                    remappings=[("image_rect", "/camera/image_raw"), ("camera_info", "/camera/camera_info")])
    return LaunchDescription([
        DeclareLaunchArgument("robot", default_value="ur5",
                              description="robot profile: config/robots/<robot>.yaml (ur5, ur3)"),
        DeclareLaunchArgument("preset", default_value="sedan"),
        DeclareLaunchArgument("trials", default_value="1"),
        DeclareLaunchArgument("urdf_file", default_value=os.path.join(real, "urdf", "master.urdf.xacro")),
        DeclareLaunchArgument("kinematics_source", default_value="urdf"),
        DeclareLaunchArgument("use_sim_port_pose", default_value="true"),
        DeclareLaunchArgument("use_apriltag", default_value="false"),
        DeclareLaunchArgument("start_fsm", default_value="true"),
        DeclareLaunchArgument("gui", default_value="true"),
        OpaqueFunction(function=start_everything),
        apriltag,
    ])
