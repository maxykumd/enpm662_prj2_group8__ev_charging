# =============================================================================
# port_pose_sim_node.py
#
# Simulated "perception" node. It publishes where the charging port is,
# taken from Gazebo ground truth plus a little noise, so the control side can
# be tested on its own. (This is the proposal's fallback: "Gazebo
# ground-truth TF publishing".)
#
# Publishes:
#   /ev/port_pose        PoseStamped  port pose with a little noise (base_link)
#   /ev/port_pose_truth  PoseStamped  exact port pose, used to score the result
#   TF  base_link -> ev_port
#
# With publish_estimate:=false only the truth is published (the AprilTag
# pipeline then provides /ev/port_pose, and the truth is used for scoring).
#
# sim_bringup.launch.py use_apriltag:=true switches this node to truth only.
# =============================================================================

import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from tf2_ros import TransformBroadcaster

from .kinematics import make_T
from .presets import load_presets, port_in_base
from .ros_utils import matrix_to_pose, matrix_to_transform


class PortPoseSim(Node):

    def __init__(self):
        super().__init__("port_pose_sim")

        # ---- Parameters (can be changed from the launch file) ----
        self.declare_parameter("presets_file", "")
        self.declare_parameter("preset", "sedan")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("port_frame", "ev_port")
        self.declare_parameter("rate_hz", 15.0)
        self.declare_parameter("noise_pos_std", 0.0005)    # metres
        self.declare_parameter("noise_rot_std_deg", 0.1)   # degrees
        self.declare_parameter("start_delay_sec", 2.0)     # pretend detection takes a moment
        # false: publish only the truth (used to score the AprilTag runs)
        self.declare_parameter("publish_estimate", True)

        presets_file = self.get_parameter("presets_file").value
        preset_name = self.get_parameter("preset").value
        self.base_frame = self.get_parameter("base_frame").value
        self.port_frame = self.get_parameter("port_frame").value
        rate_hz = float(self.get_parameter("rate_hz").value)
        self.position_noise = float(self.get_parameter("noise_pos_std").value)
        self.rotation_noise = math.radians(float(self.get_parameter("noise_rot_std_deg").value))
        self.start_delay = float(self.get_parameter("start_delay_sec").value)
        self.publish_estimate = bool(self.get_parameter("publish_estimate").value)

        # ---- The true port pose for this preset ----
        cfg = load_presets(presets_file)
        self.T_true = port_in_base(cfg, preset_name)
        self.random_generator = np.random.default_rng()

        # ---- Publishers ----
        # The /ev/port_pose publisher only exists when this node is the source,
        # so in AprilTag mode the camera is the only publisher on that topic.
        self.estimate_publisher = None
        if self.publish_estimate:
            self.estimate_publisher = self.create_publisher(PoseStamped, "/ev/port_pose", 10)
        self.truth_publisher = self.create_publisher(PoseStamped, "/ev/port_pose_truth", 10)
        self.tf_broadcaster = TransformBroadcaster(self)

        # ---- Timer: calls self.timer_callback rate_hz times per second ----
        self.start_time = self.get_clock().now()
        self.create_timer(1.0 / rate_hz, self.timer_callback)

        p = self.T_true[0:3, 3]
        self.get_logger().info("Preset '%s': port at base-frame xyz [%.3f, %.3f, %.3f]"
                               % (preset_name, p[0], p[1], p[2]))

    def make_pose_message(self, T, stamp):
        message = PoseStamped()
        message.header.stamp = stamp
        message.header.frame_id = self.base_frame
        message.pose = matrix_to_pose(T)
        return message

    def timer_callback(self):
        now = self.get_clock().now()
        seconds_since_start = (now - self.start_time).nanoseconds * 1e-9
        if seconds_since_start < self.start_delay:
            return   # not "detected" yet

        # Add a small random error, like a real camera would have
        random_rotation_vector = self.random_generator.normal(0.0, self.rotation_noise, 3)
        noise_rotation = Rotation.from_rotvec(random_rotation_vector).as_matrix()
        noise_position = self.random_generator.normal(0.0, self.position_noise, 3)

        R_estimate = self.T_true[0:3, 0:3] @ noise_rotation
        p_estimate = self.T_true[0:3, 3] + noise_position
        T_estimate = make_T(R_estimate, p_estimate)

        stamp = now.to_msg()
        self.truth_publisher.publish(self.make_pose_message(self.T_true, stamp))
        if not self.publish_estimate:
            return   # the AprilTag pipeline provides /ev/port_pose instead
        self.estimate_publisher.publish(self.make_pose_message(T_estimate, stamp))

        tf_message = TransformStamped()
        tf_message.header.stamp = stamp
        tf_message.header.frame_id = self.base_frame
        tf_message.child_frame_id = self.port_frame
        tf_message.transform = matrix_to_transform(T_estimate)
        self.tf_broadcaster.sendTransform(tf_message)


def main():
    rclpy.init()
    node = PortPoseSim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
