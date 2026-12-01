# =============================================================================
# docking_fsm_node.py
#
# The docking state machine (proposal section 4-1). It runs these states in
# order, once per trial:
#
#   HOME      move to the scanning pose (written as a TCP pose)
#   IDENTIFY  sweep the base joint until the port pose is received
#   APPROACH  joint-space quintic move to the pre-insert pose (uses IK)
#   INSERT    straight line along the tool z axis into the socket
#   CONFIRM   measure the error, save one row to the CSV file
#   RETRACT   pull the plug back out along the same line
#   DONE      all trials finished
#   FAULT     something went wrong (the log says what)
#
# Topics and actions:
#   subscribes /joint_states                     sensor_msgs/JointState
#   subscribes /ev/port_pose                     geometry_msgs/PoseStamped
#   subscribes /ev/port_pose_truth               (only used to score results)
#   action     /arm_controller/follow_joint_trajectory  (control_msgs)
#   publishes  /ev/fsm_state                     std_msgs/String
#   publishes  /ev/docking_result                std_msgs/String (JSON)
#
# HOW THE THREADS WORK
#   ROS callbacks (joint states, port poses) run in the main thread through
#   the executor. The state machine runs in a second thread (self.run), so it
#   can simply wait for motions to finish with a while-loop + time.sleep().
#   self.lock makes sure both threads do not touch shared data at once.
# =============================================================================

import csv
import json
import os
import threading
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectory as JointTrajectoryMessage
from trajectory_msgs.msg import JointTrajectoryPoint

from .kinematics import inv_T, make_T, pose_error_metrics, rpy_to_matrix
from .model_factory import build_model
from .ros_utils import average_poses, pose_to_matrix, transform_to_matrix
from .task_frames import home_tcp_pose, insertion_targets
from .trajectory import cartesian_line
from .trajectory import joint_quintic
from .trajectory import min_duration_quintic
from .trajectory import poses_to_joints
from .trajectory import retime_for_limits
from .trajectory import smoothness_metrics

DEFAULT_JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

CSV_COLUMNS = [
    "time", "scenario", "trial", "pos_err_mm", "rot_err_deg", "true_pos_err_mm",
    "true_rot_err_deg", "exec_time_s", "peak_qd", "rms_jerk", "success",
]


class DockingFSM(Node):

    # =========================================================================
    # Setup
    # =========================================================================
    def __init__(self):
        super().__init__("ev_docking_fsm")
        self.declare_all_parameters()
        self.read_all_parameters()

        # ---- Robot model (DH table or URDF, see model_factory.py) ----
        self.model = build_model(self.kinematics_source, self.robot_description, self.base_link,
                                 self.flange_link, self.tcp_xyz, self.tcp_rpy,
                                 dh_base_yaw_deg=self.dh_base_yaw_deg, ur_type=self.ur_type)
        if sorted(self.model.joint_names) != sorted(self.joint_names):
            raise RuntimeError("Model joints " + str(self.model.joint_names) +
                               " do not match joint_names param " + str(self.joint_names) +
                               ". Update config/robot.yaml and ev_charger_description/config/ur5_controllers.yaml.")

        # Transform from the port to the AprilTag (only used if pose_is_tag)
        self.T_port_tag = make_T(rpy_to_matrix(self.tag_in_port_rpy[0], self.tag_in_port_rpy[1],
                                               self.tag_in_port_rpy[2]), self.tag_in_port_xyz)

        # ---- Shared data (written by callbacks, read by the FSM thread) ----
        self.lock = threading.Lock()
        self.current_joints = None    # latest joint angles, in model order
        self.port_samples = []        # list of (receive_time, 4x4 port pose)
        self.T_port_truth = None      # exact port pose if someone publishes it
        self.state = "START"

        # ---- TF (to convert poses from the camera frame into base_link) ----
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # ---- Subscribers, publishers, action client ----
        group = ReentrantCallbackGroup()
        self.create_subscription(JointState, "/joint_states", self.joint_state_callback, 20,
                                 callback_group=group)
        self.create_subscription(PoseStamped, self.port_pose_topic, self.port_pose_callback, 10,
                                 callback_group=group)
        self.create_subscription(PoseStamped, "/ev/port_pose_truth", self.port_truth_callback, 10,
                                 callback_group=group)
        self.state_publisher = self.create_publisher(String, "/ev/fsm_state", 10)
        self.result_publisher = self.create_publisher(String, "/ev/docking_result", 10)
        self.trajectory_client = ActionClient(self, FollowJointTrajectory, self.controller_action,
                                              callback_group=group)

        self.get_logger().info("Kinematics: " + type(self.model).__name__ +
                               " | joints " + str(self.model.joint_names))

        # ---- Start the state machine in its own thread ----
        if self.autostart:
            fsm_thread = threading.Thread(target=self.run)
            fsm_thread.daemon = True    # stops when the program stops
            fsm_thread.start()

    def declare_all_parameters(self):
        """All the settings. Their values come from config/robot.yaml."""
        # Kinematic model
        self.declare_parameter("kinematics_source", "urdf")  # "dh" or "urdf"
        self.declare_parameter("dh_base_yaw_deg", 180.0)     # base_link -> DH frame 0 (dh only)
        self.declare_parameter("ur_type", "ur5")             # picks the DH table (dh only)
        self.declare_parameter("robot_description", "")     # URDF text (for "urdf")
        self.declare_parameter("base_link", "base_link")
        self.declare_parameter("flange_link", "tool0")
        self.declare_parameter("tcp_xyz", [0.0, 0.0, 0.14])
        self.declare_parameter("tcp_rpy", [0.0, 0.0, 0.0])
        self.declare_parameter("joint_names", DEFAULT_JOINT_NAMES)
        self.declare_parameter("joint_vel_limit", 3.14159)  # rad/s = 180 deg/s
        # Home / scan (sim_bringup sets these from config/robots/<robot>.yaml)
        self.declare_parameter("home_tcp_xyz", [0.30, 0.0, 0.50])
        self.declare_parameter("home_pitch_down_deg", 35.0)
        self.declare_parameter("home_q_seed", [-1.183, -2.07, 1.504, 1.641, 0.71, 2.19])
        self.declare_parameter("scan_pan_amplitude", 0.5)  # rad either side of home
        self.declare_parameter("scan_period", 8.0)          # s for one full sweep
        self.declare_parameter("scan_timeout", 40.0)        # s before giving up
        self.declare_parameter("pose_samples", 10)          # how many poses to average
        # Perception
        self.declare_parameter("port_pose_topic", "/ev/port_pose")
        self.declare_parameter("pose_is_tag", False)
        self.declare_parameter("tag_in_port_xyz", [-0.13, 0.0, 0.0035])
        self.declare_parameter("tag_in_port_rpy", [3.14159265, 0.0, -1.57079633])
        # Docking
        self.declare_parameter("standoff", 0.10)            # m in front of socket
        self.declare_parameter("insertion_depth", 0.05)     # m into socket
        self.declare_parameter("insertion_time", 4.0)       # s
        self.declare_parameter("approach_min_time", 3.0)    # s
        self.declare_parameter("pos_tol", 0.005)            # 5 mm
        self.declare_parameter("rot_tol_deg", 1.0)          # 1 degree
        self.declare_parameter("trials", 1)
        self.declare_parameter("scenario_label", "sedan")
        self.declare_parameter("results_csv", "~/ev_docking_results.csv")
        self.declare_parameter("controller_action", "/arm_controller/follow_joint_trajectory")
        self.declare_parameter("autostart", True)

    def read_all_parameters(self):
        """Copy every parameter into a normal variable (self.something)."""
        self.kinematics_source = self.get_parameter("kinematics_source").value
        self.dh_base_yaw_deg = float(self.get_parameter("dh_base_yaw_deg").value)
        self.ur_type = self.get_parameter("ur_type").value
        self.robot_description = self.get_parameter("robot_description").value
        self.base_link = self.get_parameter("base_link").value
        self.flange_link = self.get_parameter("flange_link").value
        self.tcp_xyz = list(self.get_parameter("tcp_xyz").value)
        self.tcp_rpy = list(self.get_parameter("tcp_rpy").value)
        self.joint_names = list(self.get_parameter("joint_names").value)
        velocity_limit = float(self.get_parameter("joint_vel_limit").value)
        self.vmax = np.full(len(self.joint_names), velocity_limit)

        self.home_tcp_xyz = list(self.get_parameter("home_tcp_xyz").value)
        self.home_pitch_down_deg = float(self.get_parameter("home_pitch_down_deg").value)
        self.home_q_seed = list(self.get_parameter("home_q_seed").value)
        self.scan_pan_amplitude = float(self.get_parameter("scan_pan_amplitude").value)
        self.scan_period = float(self.get_parameter("scan_period").value)
        self.scan_timeout = float(self.get_parameter("scan_timeout").value)
        self.pose_samples = int(self.get_parameter("pose_samples").value)

        self.port_pose_topic = self.get_parameter("port_pose_topic").value
        self.pose_is_tag = bool(self.get_parameter("pose_is_tag").value)
        self.tag_in_port_xyz = list(self.get_parameter("tag_in_port_xyz").value)
        self.tag_in_port_rpy = list(self.get_parameter("tag_in_port_rpy").value)

        self.standoff = float(self.get_parameter("standoff").value)
        self.insertion_depth = float(self.get_parameter("insertion_depth").value)
        self.insertion_time = float(self.get_parameter("insertion_time").value)
        self.approach_min_time = float(self.get_parameter("approach_min_time").value)
        self.pos_tol = float(self.get_parameter("pos_tol").value)
        self.rot_tol_deg = float(self.get_parameter("rot_tol_deg").value)
        self.trials = int(self.get_parameter("trials").value)
        self.scenario_label = self.get_parameter("scenario_label").value
        self.results_csv = self.get_parameter("results_csv").value
        self.controller_action = self.get_parameter("controller_action").value
        self.autostart = bool(self.get_parameter("autostart").value)

    # =========================================================================
    # Callbacks (run when a message arrives)
    # =========================================================================
    def joint_state_callback(self, message):
        """Save the latest joint angles, in the same order as the model."""
        angles = []
        for name in self.model.joint_names:
            if name not in message.name:
                return   # this message does not have all our joints
            index = message.name.index(name)
            angles.append(message.position[index])
        with self.lock:
            self.current_joints = np.array(angles)

    def pose_message_to_base(self, message):
        """Return the pose in base_link as a 4x4 matrix (uses TF if needed)."""
        T = pose_to_matrix(message.pose)
        frame = message.header.frame_id
        if frame == "" or frame == self.base_link:
            return T
        try:
            tf = self.tf_buffer.lookup_transform(self.base_link, frame, Time())
        except Exception as error:
            self.get_logger().warn("TF " + frame + " -> " + self.base_link + " unavailable: " + str(error),
                                   throttle_duration_sec=2.0)
            return None
        T_base_frame = transform_to_matrix(tf.transform)
        return T_base_frame @ T

    def port_pose_callback(self, message):
        T = self.pose_message_to_base(message)
        if T is None:
            return
        if self.pose_is_tag:
            # We got the TAG pose. The port is offset from the tag.
            T = T @ inv_T(self.T_port_tag)
        with self.lock:
            self.port_samples.append((time.monotonic(), T))
            # Keep only the last 50 samples
            if len(self.port_samples) > 50:
                self.port_samples = self.port_samples[-50:]

    def port_truth_callback(self, message):
        T = self.pose_message_to_base(message)
        if T is not None:
            self.T_port_truth = T

    # =========================================================================
    # Helpers
    # =========================================================================
    def set_state(self, new_state):
        self.state = new_state
        self.state_publisher.publish(String(data=new_state))
        self.get_logger().info("[FSM] -> " + new_state)

    def get_current_joints(self, timeout=10.0):
        """Wait until we have joint angles, then return a copy of them."""
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            with self.lock:
                if self.current_joints is not None:
                    return self.current_joints.copy()
            time.sleep(0.05)
        return None

    def get_recent_port_samples(self, max_age=1.0):
        """Port poses received in the last max_age seconds."""
        now = time.monotonic()
        recent = []
        with self.lock:
            for sample in self.port_samples:
                receive_time = sample[0]
                T = sample[1]
                if now - receive_time < max_age:
                    recent.append(T)
        return recent

    def have_enough_port_samples(self):
        """True once we have received enough fresh port poses."""
        return len(self.get_recent_port_samples()) >= self.pose_samples

    def trajectory_to_message(self, trajectory):
        """Turn our JointTrajectory into a ROS trajectory_msgs/JointTrajectory."""
        message = JointTrajectoryMessage()
        message.joint_names = self.joint_names

        # The controller's joint order may differ from the model's order
        order = []
        for name in self.joint_names:
            order.append(self.model.joint_names.index(name))

        for k in range(len(trajectory.t)):
            t = trajectory.t[k]
            if t <= 0.0:
                continue   # the controller already starts from where the arm is
            point = JointTrajectoryPoint()
            positions = []
            velocities = []
            for i in order:
                positions.append(float(trajectory.q[k, i]))
                velocities.append(float(trajectory.qd[k, i]))
            point.positions = positions
            point.velocities = velocities
            whole_seconds = int(t)
            nanoseconds = int((t - whole_seconds) * 1e9)
            point.time_from_start = Duration(sec=whole_seconds, nanosec=nanoseconds)
            message.points.append(point)
        return message

    def execute(self, trajectory, stop_early_on_port=False):
        """Send a trajectory to the controller and WAIT until it is done.

        Returns "ok", "stopped" (stopped early because the port was seen),
        or "error".
        """
        if not self.trajectory_client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("Trajectory action server not available")
            return "error"

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = self.trajectory_to_message(trajectory)

        # 1. Send the goal and wait until the controller accepts it
        send_future = self.trajectory_client.send_goal_async(goal)
        while not send_future.done():
            time.sleep(0.01)
        goal_handle = send_future.result()
        if not goal_handle.accepted:
            self.get_logger().error("Trajectory goal rejected")
            return "error"

        # 2. Wait for the result. Sim time can be slower than real time,
        #    so allow 3x the duration plus 10 s.
        result_future = goal_handle.get_result_async()
        deadline = time.monotonic() + trajectory.duration * 3.0 + 10.0
        while not result_future.done():
            if stop_early_on_port and self.have_enough_port_samples():
                goal_handle.cancel_goal_async()
                return "stopped"
            if time.monotonic() > deadline:
                goal_handle.cancel_goal_async()
                self.get_logger().error("Trajectory timed out")
                return "error"
            time.sleep(0.02)

        error_code = result_future.result().result.error_code
        if error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            self.get_logger().error("Trajectory failed, error_code=" + str(error_code))
            return "error"
        return "ok"

    def move_joints(self, q_goal, min_time=2.0, stop_early_on_port=False):
        """Quintic joint move from where the arm is now to q_goal."""
        q_start = self.get_current_joints()
        if q_start is None:
            return "error"
        duration = min_duration_quintic(q_start, q_goal, self.vmax, min_time)
        trajectory = joint_quintic(q_start, q_goal, duration)
        return self.execute(trajectory, stop_early_on_port)

    # =========================================================================
    # The state machine
    # =========================================================================
    def run(self):
        # Wait for the controller to publish joint states
        if self.get_current_joints(timeout=30.0) is None:
            self.get_logger().error("No /joint_states received; is the controller running?")
            self.set_state("FAULT")
            return

        # Solve IK once for the home pose
        T_home = home_tcp_pose(self.home_tcp_xyz, self.home_pitch_down_deg)
        q_home = self.model.ik(T_home, self.home_q_seed)
        if q_home is None:
            self.get_logger().error("Home TCP pose unreachable; check home_tcp_xyz")
            self.set_state("FAULT")
            return

        for trial in range(self.trials):
            self.get_logger().info("===== Trial %d/%d (%s) =====" % (trial + 1, self.trials, self.scenario_label))
            ok = self.run_one_trial(trial, q_home)
            if not ok:
                self.set_state("FAULT")
                return

        self.move_joints(q_home, 2.0)
        self.set_state("DONE")

    def run_one_trial(self, trial, q_home):
        """One full docking. Returns True if every step worked."""
        # ---------------- HOME ----------------
        self.set_state("HOME")
        if self.move_joints(q_home, 2.0) != "ok":
            return False

        # ---------------- IDENTIFY ----------------
        self.set_state("IDENTIFY")
        T_port = self.identify_port(q_home)
        if T_port is None:
            return False
        T_pre, T_insert = insertion_targets(T_port, self.standoff, self.insertion_depth)
        start_time = time.monotonic()

        # ---------------- APPROACH ----------------
        self.set_state("APPROACH")
        q_now = self.get_current_joints()
        q_pre = self.model.ik(T_pre, q_now)
        if q_pre is None:
            self.get_logger().error("Pre-insert pose unreachable")
            return False
        if self.move_joints(q_pre, self.approach_min_time) != "ok":
            return False

        # ---------------- INSERT ----------------
        self.set_state("INSERT")
        q_now = self.get_current_joints()
        times, poses = cartesian_line(self.model.fk(q_now), T_insert, self.insertion_time)
        insertion = poses_to_joints(self.model, times, poses, q_now)
        if insertion is None:
            self.get_logger().error("IK failed along insertion line")
            return False
        insertion = retime_for_limits(insertion, self.vmax)
        if self.execute(insertion) != "ok":
            return False
        execution_time = time.monotonic() - start_time

        # ---------------- CONFIRM ----------------
        self.set_state("CONFIRM")
        time.sleep(0.5)   # let the arm settle
        self.confirm(trial, T_insert, execution_time, insertion)

        # ---------------- RETRACT ----------------
        self.set_state("RETRACT")
        q_now = self.get_current_joints()
        times, poses = cartesian_line(self.model.fk(q_now), T_pre, self.insertion_time * 0.75)
        retract = poses_to_joints(self.model, times, poses, q_now)
        if retract is None:
            return False
        if self.execute(retime_for_limits(retract, self.vmax)) != "ok":
            return False
        return True

    def identify_port(self, q_home):
        """Sweep the base joint left and right until the port pose arrives,
        then hold still and average the poses. Returns a 4x4 or None."""
        start = time.monotonic()
        side = 1.0
        while not self.have_enough_port_samples():
            if time.monotonic() - start > self.scan_timeout:
                self.get_logger().error("No port pose detected during scan")
                return None
            q_goal = np.array(q_home, dtype=float)
            q_goal[0] = q_goal[0] + side * self.scan_pan_amplitude
            result = self.move_joints(q_goal, self.scan_period / 2.0, stop_early_on_port=True)
            if result == "error":
                return None
            side = -side   # next time sweep the other way

        # Hold still for a moment, then average fresh samples
        q_hold = self.get_current_joints()
        self.execute(joint_quintic(q_hold, q_hold, 0.5))
        time.sleep(self.pose_samples / 15.0 + 0.2)

        samples = self.get_recent_port_samples(max_age=1.5)
        samples = samples[-self.pose_samples:]
        if len(samples) == 0:
            return None
        T_port = average_poses(samples)
        position = np.round(T_port[0:3, 3], 4).tolist()
        self.get_logger().info("Port pose (base): xyz " + str(position) +
                               " from " + str(len(samples)) + " samples")
        return T_port

    def confirm(self, trial, T_insert, execution_time, trajectory):
        """Measure how close the plug got, log it and save it to the CSV."""
        q = self.get_current_joints()
        T_tcp = self.model.fk(q)

        # Error against the pose the robot was told (tracking + IK error)
        position_error, rotation_error = pose_error_metrics(T_tcp, T_insert)
        row = {}
        row["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        row["scenario"] = self.scenario_label
        row["trial"] = trial + 1
        row["pos_err_mm"] = round(position_error * 1000.0, 3)
        row["rot_err_deg"] = round(rotation_error, 4)

        # Error against the TRUE port (includes the camera error)
        final_position_error = position_error
        final_rotation_error = rotation_error
        if self.T_port_truth is not None:
            T_pre_true, T_insert_true = insertion_targets(self.T_port_truth, self.standoff, self.insertion_depth)
            true_position_error, true_rotation_error = pose_error_metrics(T_tcp, T_insert_true)
            row["true_pos_err_mm"] = round(true_position_error * 1000.0, 3)
            row["true_rot_err_deg"] = round(true_rotation_error, 4)
            final_position_error = true_position_error
            final_rotation_error = true_rotation_error

        peak_speed, rms_jerk = smoothness_metrics(trajectory)
        row["exec_time_s"] = round(execution_time, 2)
        row["peak_qd"] = round(peak_speed, 3)
        row["rms_jerk"] = round(rms_jerk, 3)
        success = final_position_error < self.pos_tol and final_rotation_error < self.rot_tol_deg
        row["success"] = bool(success)

        self.get_logger().info("[RESULT] " + str(row))
        self.result_publisher.publish(String(data=json.dumps(row)))

        # Append to the CSV file (write the header the first time)
        path = os.path.expanduser(self.results_csv)
        file_is_new = not os.path.exists(path)
        f = open(path, "a", newline="", encoding="utf-8")
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if file_is_new:
            writer.writeheader()
        writer.writerow(row)
        f.close()


def main():
    rclpy.init()
    node = DockingFSM()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
