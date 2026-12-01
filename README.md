# Autonomous EV Charging Robot (ENPM662 Project 2)

ROS 2 Humble + Gazebo 11 workspace for a stationary UR5 arm that finds an EV
charging port with an eye-in-hand camera and plugs a CCS-style connector
into it.

DEMO video links : https://drive.google.com/drive/folders/1Qpn_59jbgP-G2ZUmUvRrr4QyDvHXE5bM?usp=sharing
What is in here:

* the robot model: a UR5 (from `ur_description`) on a 0.64 m pedestal, with
  the charging plug and a wrist RGB camera, plus the car panel with an
  AprilTag 36h11 marker beside the socket
* the kinematics: DH forward kinematics, the Jacobian, an 8-solution
  analytic IK and a damped-least-squares IK
* the motion: quintic joint moves and a straight-line Cartesian insertion
  with cubic time scaling, retimed to stay under 180 deg/s per joint
* a docking state machine (HOME, IDENTIFY, APPROACH, INSERT, CONFIRM,
  RETRACT) that talks to a `JointTrajectoryController`
* three Gazebo worlds for the validation presets (sedan 0.6 m, SUV 0.9 m,
  angled 15 deg at 0.6 m), an offline check, unit tests and a script that
  makes the report plots

```
src/
  ev_charger_description/       (ament_cmake) robot and scene description
    urdf/master.urdf.xacro            pedestal + UR5 + plug + wrist camera
    urdf/vehicle_panel.urdf.xacro     car panel with the socket and AprilTag 36h11 id 0
    config/ur5_controllers.yaml       joint_state_broadcaster + arm_controller (JTC)
    config/apriltag_36h11.yaml        apriltag_ros settings
    config/sim.rviz                   RViz layout for sim_launch.py
    launch/sim_launch.py              stand-alone Gazebo + AprilTag + RViz launch
    worlds/sedan_06m.world, suv_09m.world, angled_15deg.world   one world per preset
    models/vehicle_panel/             the panel as a Gazebo model
    meshes/stl, meshes/step           CAD parts (pedestal, plug, camera bracket, panel)
    scripts/generate_parts.py         script that builds the CAD parts
  ev_charging_control/          (ament_python) kinematics, motion and the state machine
    ev_charging_control/
      kinematics.py         DHRobot (FK, Jacobian, analytic IK), URDFChain, DLS IK
      trajectory.py         quintic joint moves, Cartesian lines and splines, IK along a path, retiming
      task_frames.py        port and plug-tip frames, pre-insert and insert poses
      presets.py            reads the robot profile and the preset port poses
      model_factory.py      picks the DH model or the URDF model
      docking_fsm_node.py   the docking state machine node
      port_pose_sim_node.py ground-truth port pose with noise (simulated perception)
      tag_pose_bridge_node.py AprilTag TF -> /ev/port_pose for the state machine
      offline_check.py      the whole docking pipeline with no ROS, for quick checks
      report_figures.py     tables and plots for the report
      ros_utils.py          ROS message <-> 4x4 matrix helpers
    config/robot.yaml           state machine parameters
    config/robots/ur5.yaml      robot profile (default): arm type, pedestal, home pose, presets
    config/robots/ur3.yaml      robot profile for a UR3 (checked offline only)
    launch/sim_bringup.launch.py  full simulation for one preset
    launch/gazebo.launch.py       Gazebo + robot + controllers (used by sim_bringup)
    launch/display.launch.py      RViz with joint sliders, no Gazebo
    worlds/empty_bay.world        empty world for profiles without a preset world
    rviz/view.rviz
    test/test_kinematics.py
    test/data/ev_charger_ur5.urdf, ev_charger_ur3.urdf   flattened URDFs for the tests
```

### Reading order

1. `kinematics.py`: rotation and transform helpers, DH forward kinematics,
   the Jacobian, damped least squares IK, the analytic IK and the URDF reader.
2. `trajectory.py`: the quintic joint move, the Cartesian paths and IK along a path.
3. `task_frames.py`: where the plug has to go.
4. `offline_check.py`: the whole pipeline in about 60 lines, with no ROS.
5. `docking_fsm_node.py`: the same steps as a ROS node, one method per state.

## 1. Setup (Ubuntu 22.04, ROS 2 Humble)

```bash
sudo apt install ros-humble-gazebo-ros-pkgs ros-humble-gazebo-ros2-control \
  ros-humble-ros2-control ros-humble-ros2-controllers ros-humble-xacro \
  ros-humble-ur-description ros-humble-apriltag-ros \
  ros-humble-joint-state-publisher-gui ros-humble-robot-state-publisher \
  python3-colcon-common-extensions python3-scipy python3-numpy python3-yaml \
  python3-matplotlib python3-pytest

mkdir -p ~/ev_ws/src && cp -r ev_charging_ws/src/* ~/ev_ws/src/
cd ~/ev_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

## 2. Running it

```bash
# Math only, no ROS or Gazebo needed
python3 -m pytest src/ev_charging_control/test -q
ros2 run ev_charging_control offline_check

# The robot in RViz with joint sliders
ros2 launch ev_charging_control display.launch.py

# Full simulation: Gazebo + controllers + panel + port pose + state machine
ros2 launch ev_charging_control sim_bringup.launch.py preset:=sedan
ros2 launch ev_charging_control sim_bringup.launch.py preset:=suv
ros2 launch ev_charging_control sim_bringup.launch.py preset:=angled trials:=10

# Watching it
ros2 topic echo /ev/fsm_state
ros2 topic echo /ev/docking_result

# Tables and plots for the report (reads ~/ev_docking_results.csv)
ros2 run ev_charging_control report_figures
```

Launch arguments for `sim_bringup.launch.py`:

| argument | default | meaning |
|---|---|---|
| `robot` | `ur5` | robot profile, `config/robots/<robot>.yaml` |
| `preset` | `sedan` | `sedan`, `suv` or `angled` |
| `trials` | `1` | docking trials in one run |
| `kinematics_source` | `urdf` | `urdf` (chain read from the URDF) or `dh` (analytic IK) |
| `use_sim_port_pose` | `true` | port pose from `port_pose_sim` (ground truth + noise) |
| `use_apriltag` | `false` | port pose from the wrist camera instead: starts `apriltag_ros` and `tag_pose_bridge`; ground truth is then only used to score each trial |
| `start_fsm` | `true` | start the docking state machine |
| `gui` | `true` | show the Gazebo window |

Each trial appends a row to `~/ev_docking_results.csv`: position and
orientation error against the commanded pose and against the true port
(`true_*`), execution time, peak joint speed, RMS jerk, and pass/fail for
the 5 mm and 1 deg tolerances.

## 3. How it fits together

```
 port_pose_sim  (or the AprilTag pipeline)
   └─ /ev/port_pose (PoseStamped) ──►  ev_docking_fsm
                                         │ HOME → IDENTIFY → APPROACH → INSERT → CONFIRM → RETRACT
 /joint_states ◄── joint_state_broadcaster      │
 /arm_controller/follow_joint_trajectory ◄─────┘ (FollowJointTrajectory action)
```

* **HOME** is a plug-tip pose (`home.tcp_xyz`, `home.pitch_down_deg` in the
  robot profile) from which the wrist camera sees the tag of all three presets.
* **IDENTIFY** sweeps the base joint until `pose_samples` fresh port poses
  arrive, then averages them.
* **APPROACH** solves IK for the pre-insert pose, `standoff` in front of the
  socket, and does a quintic joint move.
* **INSERT** is a straight line along the tool z axis with cubic time scaling
  (zero velocity at both ends). IK runs at every 20 ms sample, and the path is
  rejected if the IK solution jumps branches. It is then retimed to stay
  under 180 deg/s.
* **CONFIRM** computes the plug-tip error with FK on the measured joint
  states and logs it.
* **RETRACT** pulls the plug back out along the same line.

### Frames (`task_frames.py`)

* `ev_port`: origin at the socket centre on the panel face. z points out of
  the socket toward the robot, y is up.
* `plug_tip` (TCP): z is the insertion direction, 0.14 m along `tool0` z.
  At insertion, TCP z = −port z.
* The tag sits 0.13 m beside the socket, 3.5 mm in front of the panel face
  (`tag_in_port` in the robot profile). The camera chain is
  T_base_port = T_base_camera · T_camera_tag · T_tag_port.
* `ur_description` puts `base_link` 180 deg about z from DH frame 0. With
  `dh_base_yaw_deg: 180` the DH table gives exactly the same FK as the URDF,
  which `offline_check --compare` and the tests check.

## 4. Perception interface

The state machine reads a `geometry_msgs/PoseStamped` on `/ev/port_pose`, in
any frame TF can resolve to `base_link`. There are two sources:

* **Ground truth (default).** `port_pose_sim` publishes the true port pose
  with 0.5 mm / 0.1 deg noise (the proposal's fallback).
* **Camera (`use_apriltag:=true`).** `apriltag_ros` detects tag36h11 id 0 on
  `/camera/image_raw` and publishes the TF frame `tag36h11:0`.
  `tag_pose_bridge` looks up `base_link -> tag36h11:0` and, while the
  detection is less than 0.5 s old, publishes the tag pose on
  `/ev/port_pose`. The state machine runs with `pose_is_tag: true` and
  applies the fixed tag-to-port offset (`tag_in_port`). `port_pose_sim`
  keeps publishing only `/ev/port_pose_truth`, so every trial is still
  scored against the true port, and the bridge logs the perception error
  ("Port from tag vs truth") every 2 s.

## 5. Switching the arm (UR5 / UR3)

Everything that depends on the arm is in one robot profile,
`ev_charging_control/config/robots/<robot>.yaml`:

| key | what it sets |
|---|---|
| `ur_type` | the arm in `master.urdf.xacro`, and the DH table (`kinematics.UR_DH_TABLES`) |
| `pedestal_height` | the xacro `pedestal_height` and the robot base pose in the world |
| `home` | the state machine home pose and IK seed |
| `tag_in_port` | the tag offset (same panel, so the same in every profile) |
| `presets` | port poses; with `world:` the matching world is loaded, otherwise the panel is spawned at `port_xyz` in `empty_bay.world` |

```bash
ros2 run ev_charging_control offline_check --robot ur3
ros2 launch ev_charging_control display.launch.py ur_type:=ur3 pedestal_height:=0.45
ros2 launch ev_charging_control sim_bringup.launch.py robot:=ur3 preset:=suv
```

The UR3 profile has been checked offline only. A UR3 reaches about 0.5 m, so
its panel is 0.50 m in front of the robot (0.65 m for the UR5) and its
pedestal is 0.45 m.

## 6. Tests

`python3 -m pytest src/ev_charging_control/test -q` runs 16 tests: the
analytic IK round trip, the Jacobian against finite differences, DLS IK
convergence, a straight insertion line, quintic end conditions, all three
presets passing on the DH model, the tag-to-port chain, and, for
every robot profile, the URDF joint names, the plug-tip offset, URDF FK =
DH FK, all three presets passing on the URDF model, base height, the panel
pose in each world file, the tag offset, pedestal clearance and the spawned
panel pose.

If the URDF changes, regenerate the flattened copies the tests use (the
command is at the top of `test/data/ev_charger_ur5.urdf`).
