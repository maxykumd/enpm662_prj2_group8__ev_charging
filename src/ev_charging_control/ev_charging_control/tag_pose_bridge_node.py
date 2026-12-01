# =============================================================================
# tag_pose_bridge_node.py
#
# Connects the AprilTag detector to the docking state machine.
#
# apriltag_ros only publishes the tag as a TF frame (camera_optical_frame ->
# tag36h11:0). The state machine listens to a PoseStamped on /ev/port_pose.
# This node looks up base_link -> tag36h11:0 several times per second and,
# while the detection is fresh, publishes that TAG pose on /ev/port_pose.
# The state machine runs with pose_is_tag: true, so it applies the fixed
# tag -> port offset (tag_in_port) itself.
#
# Tag axes: the offset tag_in_port (robot profile) uses the AprilTag
# library's tag frame (x and y in the tag plane, z INTO the panel).
# apriltag_ros publishes the tag turned 180 degrees from that, so the node
# turns it back. It picks the turn that makes the tag z axis point away from
# the camera (into the panel): 180 deg about z if z already points away,
# otherwise 180 deg about x. The choice is logged once.
#
# The node also broadcasts TF base_link -> ev_port_frame (the socket centre,
# with our port axes: z out of the socket), handy in RViz and tf2_echo.
#
# If /ev/port_pose_truth is available (port_pose_sim with
# publish_estimate:=false), the node also logs how far the tag-based port
# pose is from the true port, which is the measured perception error.
#
# Subscribes: /ev/port_pose_truth  (optional, only for the error log)
# Publishes:  /ev/port_pose        PoseStamped, the TAG pose in base_link
# =============================================================================

import math

import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

import numpy as np

from .kinematics import inv_T, make_T, pose_error_metrics, rot_x, rot_z, rpy_to_matrix
from .ros_utils import matrix_to_pose, matrix_to_transform, pose_to_matrix, transform_to_matrix

# 180 degree turns used to bring the apriltag_ros tag frame to the library frame
T_FLIP_Z = make_T(rot_z(math.pi), [0.0, 0.0, 0.0])
T_FLIP_X = make_T(rot_x(math.pi), [0.0, 0.0, 0.0])


class TagPoseBridge(Node):

    def __init__(self):
        super().__init__("tag_pose_bridge")

        # ---- Parameters ----
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("tag_frame", "tag36h11:0")
        self.declare_parameter("camera_frame", "camera_optical_frame")
        self.declare_parameter("port_frame", "ev_port_frame")
        self.declare_parameter("rate_hz", 15.0)
        self.declare_parameter("max_age_sec", 0.5)       # older detections are ignored
        # Same tag -> port offset as the robot profile, only used for the error log
        self.declare_parameter("tag_in_port_xyz", [-0.13, 0.0, 0.0035])
        self.declare_parameter("tag_in_port_rpy", [math.pi, 0.0, -math.pi / 2.0])

        self.base_frame = self.get_parameter("base_frame").value
        self.tag_frame = self.get_parameter("tag_frame").value
        self.camera_frame = self.get_parameter("camera_frame").value
        self.port_frame = self.get_parameter("port_frame").value
        self.reported_flip = ""
        rate_hz = float(self.get_parameter("rate_hz").value)
        self.max_age = float(self.get_parameter("max_age_sec").value)
        xyz = self.get_parameter("tag_in_port_xyz").value
        rpy = self.get_parameter("tag_in_port_rpy").value
        self.T_port_tag = make_T(rpy_to_matrix(rpy[0], rpy[1], rpy[2]), xyz)

        # ---- TF, publisher, optional ground truth ----
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pose_publisher = self.create_publisher(PoseStamped, "/ev/port_pose", 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.T_truth = None
        self.create_subscription(PoseStamped, "/ev/port_pose_truth", self.truth_callback, 10)

        self.create_timer(1.0 / rate_hz, self.timer_callback)
        self.get_logger().info("Waiting for TF " + self.base_frame + " -> " + self.tag_frame)

    def truth_callback(self, message):
        # port_pose_sim publishes the truth in base_link
        self.T_truth = pose_to_matrix(message.pose)

    def timer_callback(self):
        # Latest available transform base_link -> tag
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, self.tag_frame, Time())
        except Exception:
            self.get_logger().info("Tag not seen yet", throttle_duration_sec=5.0)
            return

        # TF keeps the last detection, so check that it is recent
        stamp = Time.from_msg(tf.header.stamp)
        age = (self.get_clock().now() - stamp).nanoseconds * 1e-9
        if age > self.max_age:
            return

        T_base_tag_ros = transform_to_matrix(tf.transform)

        # Camera position, to see which way the tag z axis points
        try:
            camera_tf = self.tf_buffer.lookup_transform(self.base_frame, self.camera_frame, Time())
        except Exception:
            return
        camera_position = transform_to_matrix(camera_tf.transform)[0:3, 3]

        # Turn 180 deg about z; if z then points toward the camera, use x instead
        T_base_tag = T_base_tag_ros @ T_FLIP_Z
        flip_name = "z"
        tag_z = T_base_tag[0:3, 2]
        camera_to_tag = T_base_tag[0:3, 3] - camera_position
        if np.dot(tag_z, camera_to_tag) < 0.0:
            T_base_tag = T_base_tag_ros @ T_FLIP_X
            flip_name = "x"
        if flip_name != self.reported_flip:
            self.get_logger().info("apriltag_ros tag frame turned 180 deg about " + flip_name +
                                   " to match the tag_in_port convention")
            self.reported_flip = flip_name

        message = PoseStamped()
        message.header.stamp = tf.header.stamp
        message.header.frame_id = self.base_frame
        message.pose = matrix_to_pose(T_base_tag)
        self.pose_publisher.publish(message)

        # Port from the tag, also as TF for RViz / tf2_echo
        T_port_estimate = T_base_tag @ inv_T(self.T_port_tag)
        port_tf = TransformStamped()
        port_tf.header.stamp = tf.header.stamp
        port_tf.header.frame_id = self.base_frame
        port_tf.child_frame_id = self.port_frame
        port_tf.transform = matrix_to_transform(T_port_estimate)
        self.tf_broadcaster.sendTransform(port_tf)

        # Perception error against the true port (only if truth is published)
        if self.T_truth is not None:
            position_error, rotation_error = pose_error_metrics(T_port_estimate, self.T_truth)
            self.get_logger().info("Port from tag vs truth: %.2f mm, %.3f deg"
                                   % (position_error * 1000.0, rotation_error),
                                   throttle_duration_sec=2.0)


def main():
    rclpy.init()
    node = TagPoseBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
