# =============================================================================
# ros_utils.py
#
# Convert between ROS messages (Pose, Transform) and 4x4 NumPy matrices.
# ROS stores rotations as quaternions (x, y, z, w); our math uses matrices.
# =============================================================================

import numpy as np
from geometry_msgs.msg import Pose, Transform
from scipy.spatial.transform import Rotation

from .kinematics import make_T


def pose_to_matrix(pose):
    """geometry_msgs/Pose -> 4x4 matrix."""
    quaternion = [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
    R = Rotation.from_quat(quaternion).as_matrix()
    position = [pose.position.x, pose.position.y, pose.position.z]
    return make_T(R, position)


def transform_to_matrix(transform):
    """geometry_msgs/Transform -> 4x4 matrix."""
    quaternion = [transform.rotation.x, transform.rotation.y, transform.rotation.z, transform.rotation.w]
    R = Rotation.from_quat(quaternion).as_matrix()
    position = [transform.translation.x, transform.translation.y, transform.translation.z]
    return make_T(R, position)


def matrix_to_pose(T):
    """4x4 matrix -> geometry_msgs/Pose."""
    quaternion = Rotation.from_matrix(T[0:3, 0:3]).as_quat()   # x, y, z, w
    pose = Pose()
    pose.position.x = float(T[0, 3])
    pose.position.y = float(T[1, 3])
    pose.position.z = float(T[2, 3])
    pose.orientation.x = float(quaternion[0])
    pose.orientation.y = float(quaternion[1])
    pose.orientation.z = float(quaternion[2])
    pose.orientation.w = float(quaternion[3])
    return pose


def matrix_to_transform(T):
    """4x4 matrix -> geometry_msgs/Transform."""
    quaternion = Rotation.from_matrix(T[0:3, 0:3]).as_quat()
    transform = Transform()
    transform.translation.x = float(T[0, 3])
    transform.translation.y = float(T[1, 3])
    transform.translation.z = float(T[2, 3])
    transform.rotation.x = float(quaternion[0])
    transform.rotation.y = float(quaternion[1])
    transform.rotation.z = float(quaternion[2])
    transform.rotation.w = float(quaternion[3])
    return transform


def average_poses(pose_list):
    """Average several 4x4 poses (mean position + mean rotation).

    The port pose from the camera is a bit noisy, so we average ~10 readings.
    """
    positions = np.zeros((len(pose_list), 3))
    rotations = np.zeros((len(pose_list), 3, 3))
    for i in range(len(pose_list)):
        positions[i, :] = pose_list[i][0:3, 3]
        rotations[i, :, :] = pose_list[i][0:3, 0:3]
    mean_position = np.mean(positions, axis=0)
    mean_rotation = Rotation.from_matrix(rotations).mean().as_matrix()
    return make_T(mean_rotation, mean_position)
