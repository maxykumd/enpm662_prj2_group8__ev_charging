# =============================================================================
# presets.py
#
# Reads a robot profile, config/robots/<ur_type>.yaml (robot type, pedestal
# height, home pose and the sedan / suv / angled scenarios).
# Used by the launch file and by the nodes.
# =============================================================================

import yaml

from .kinematics import inv_T
from .task_frames import preset_port_in_base, world_pose_from_cfg


def load_presets(path):
    """Read a robot profile (config/robots/<ur_type>.yaml) and return it as a dictionary.

    If the file gives pedestal_height but no robot_base_in_world, the base
    pose is filled in as [0, 0, pedestal_height] (base_link straight above
    the world origin), so the height is written in only one place.
    """
    f = open(path, "r", encoding="utf-8")
    cfg = yaml.safe_load(f)
    f.close()
    if "robot_base_in_world" not in cfg and "pedestal_height" in cfg:
        height = float(cfg["pedestal_height"])
        cfg["robot_base_in_world"] = {"xyz": [0.0, 0.0, height], "rpy": [0.0, 0.0, 0.0]}
    return cfg


def port_in_base(cfg, name):
    """4x4 port pose in base_link for the preset called 'name'."""
    if name not in cfg["presets"]:
        raise KeyError("Unknown preset '" + name + "'. Options: " + str(list(cfg["presets"].keys())))
    T_world_base = world_pose_from_cfg(cfg["robot_base_in_world"])
    preset = cfg["presets"][name]
    return preset_port_in_base(preset, T_world_base)


def tag_in_base(cfg, name):
    """4x4 AprilTag pose in base_link for the preset called 'name'."""
    T_port_tag = world_pose_from_cfg(cfg["tag_in_port"])
    return port_in_base(cfg, name) @ T_port_tag


def port_from_tag_pose(cfg, T_base_tag):
    """Port pose from a detected tag pose (both in base_link)."""
    T_port_tag = world_pose_from_cfg(cfg["tag_in_port"])
    return T_base_tag @ inv_T(T_port_tag)
