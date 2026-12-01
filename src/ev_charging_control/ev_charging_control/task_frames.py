# =============================================================================
# task_frames.py
#
# Where the plug has to go, written as 4x4 transforms. No ROS here.
#
# Port frame ("ev_port"), at the centre of the socket on the car panel:
#     z axis = points OUT of the socket, toward the robot
#     x axis = horizontal along the panel
#     y axis = up along the panel
#
# TCP frame ("plug_tip"), at the tip of the plug:
#     z axis = the direction the plug pushes in
#
# So when the plug is inserted:  TCP z = - port z
#
#     pre-insert pose = in front of the socket by 'standoff' metres
#     insert pose     = behind the panel face by 'depth' metres
#
# Camera chain from the proposal:
#     T_base_port = T_base_camera * T_camera_tag * T_tag_port
# =============================================================================

import math

import numpy as np

from .kinematics import inv_T, make_T, rot_x, rot_y, rot_z, rpy_to_matrix

# Rotation from the port frame to the TCP frame at insertion:
# turn 180 degrees about x, so z flips (and y flips).
R_PORT_TCP = rot_x(math.pi)

# The Gazebo panel model has +x pointing out of the car. These are the port
# axes written in the model frame (each COLUMN is one port axis):
#     port x = model y,  port y = model z,  port z = model x
R_MODEL_PORT = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
])

# TCP orientation when looking straight at the car (+x of base_link).
# Same roll as the insertion pose, so the approach does not spin the wrist.
R_TCP_FORWARD = np.array([
    [0.0, 0.0, 1.0],
    [-1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
])


def insertion_targets(T_base_port, standoff, depth):
    """Return (T_pre_insert, T_insert): the two TCP goals in base_link."""
    port_position = T_base_port[0:3, 3]
    port_z_axis = T_base_port[0:3, 2]

    R_tcp = T_base_port[0:3, 0:3] @ R_PORT_TCP

    pre_insert_position = port_position + standoff * port_z_axis   # in front
    insert_position = port_position - depth * port_z_axis           # inside

    T_pre_insert = make_T(R_tcp, pre_insert_position)
    T_insert = make_T(R_tcp, insert_position)
    return T_pre_insert, T_insert


def tcp_to_flange(T_base_tcp, T_flange_tcp):
    """Change a TCP goal into a flange (tool0) goal."""
    return T_base_tcp @ inv_T(T_flange_tcp)


def port_from_tag(T_base_camera, T_camera_tag, T_tag_port):
    """The camera chain from the proposal: base -> camera -> tag -> port."""
    return T_base_camera @ T_camera_tag @ T_tag_port


def world_pose_from_cfg(cfg):
    """Turn {'xyz': [x, y, z], 'rpy': [r, p, y]} into a 4x4 matrix."""
    xyz = [0.0, 0.0, 0.0]
    rpy = [0.0, 0.0, 0.0]
    if "xyz" in cfg:
        xyz = cfg["xyz"]
    if "rpy" in cfg:
        rpy = cfg["rpy"]
    return make_T(rpy_to_matrix(rpy[0], rpy[1], rpy[2]), xyz)


def get_angle_deg(preset, key):
    """Read an angle from a preset in degrees (0 if missing), return radians."""
    if key in preset:
        return math.radians(preset[key])
    return 0.0


def preset_port_in_base(preset, T_world_base):
    """Port pose in base_link for one scenario preset.

    The preset gives the socket centre in world coordinates and the
    vehicle yaw/pitch. At 0 degrees the socket faces the robot (-x world).
    """
    yaw = get_angle_deg(preset, "yaw_deg")
    pitch = get_angle_deg(preset, "pitch_deg")

    # Panel model +x is out of the car. Facing the robot means turning it 180 deg.
    R_world_model = rot_z(math.pi + yaw) @ rot_y(pitch)
    T_world_model = make_T(R_world_model, preset["port_xyz"])
    T_world_port = T_world_model @ make_T(R_MODEL_PORT, [0.0, 0.0, 0.0])

    T_base_port = inv_T(T_world_base) @ T_world_port
    return T_base_port


def panel_model_pose(preset):
    """(x, y, z, roll, pitch, yaw) used to spawn the panel model in Gazebo."""
    x = preset["port_xyz"][0]
    y = preset["port_xyz"][1]
    z = preset["port_xyz"][2]
    yaw = math.pi + get_angle_deg(preset, "yaw_deg")
    pitch = get_angle_deg(preset, "pitch_deg")
    return x, y, z, 0.0, pitch, yaw


def home_tcp_pose(xyz, pitch_down_deg=20.0):
    """Home / scanning pose: TCP at xyz, looking toward +x, tilted down.

    It is written as a TCP pose (not joint angles) so it still works after
    the URDF changes.
    """
    R = rot_y(math.radians(pitch_down_deg)) @ R_TCP_FORWARD
    return make_T(R, xyz)


def vehicle_panel_pose(preset):
    """(x, y, z, roll, pitch, yaw) to spawn the REAL panel model in Gazebo.

    The real panel (ev_charger_description, models/vehicle_panel) has +x
    pointing INTO the car, so no extra 180 degree turn is needed. Working it out from preset_port_in_base:
        R = rot_z(pi + yaw) @ rot_y(pitch) @ rot_z(pi) = rot_z(yaw) @ rot_y(-pitch)
    """
    x = preset["port_xyz"][0]
    y = preset["port_xyz"][1]
    z = preset["port_xyz"][2]
    yaw = get_angle_deg(preset, "yaw_deg")
    pitch = get_angle_deg(preset, "pitch_deg")
    return x, y, z, 0.0, -pitch, yaw
