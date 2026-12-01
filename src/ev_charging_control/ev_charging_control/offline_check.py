# =============================================================================
# offline_check.py
#
# Runs the whole docking pipeline with NO ROS and NO Gazebo. It is the
# quickest way to check the kinematics and trajectories.
#
#   ros2 run ev_charging_control offline_check                 (DH model, UR5)
#   ros2 run ev_charging_control offline_check --robot ur3     (DH model, UR3)
#   ros2 run ev_charging_control offline_check --urdf my.urdf  (real URDF)
#   ros2 run ev_charging_control offline_check --compare my.urdf
#
# --robot picks the robot profile config/robots/<name>.yaml (arm type, pedestal
# height, home pose, presets). The other defaults describe the REAL robot
# (ev_charger_description): DH frame 0 turned 180 deg from base_link, 0.14 m
# plug.
#   (without ROS: python3 -m ev_charging_control.offline_check ...)
#
# For each preset:
#   home -> approach (joint quintic) -> straight-line insertion -> check error
# and it prints PASS if the final error is < 5 mm and < 1 degree.
# =============================================================================

import argparse
import os
import sys

import numpy as np

from .kinematics import URDFChain, compare_models, pose_error_metrics
from .model_factory import build_model
from .presets import load_presets, port_in_base
from .task_frames import home_tcp_pose, insertion_targets
from .trajectory import cartesian_line
from .trajectory import joint_quintic
from .trajectory import min_duration_quintic
from .trajectory import poses_to_joints
from .trajectory import retime_for_limits
from .trajectory import smoothness_metrics

THIS_FOLDER = os.path.dirname(os.path.abspath(__file__))
SOURCE_CONFIG = os.path.join(THIS_FOLDER, "..", "config")

# The robot used when nothing else is said. Change this one word (or pass
# --robot) to switch every offline check to another profile.
DEFAULT_ROBOT = "ur5"
# Any ur_description arm: base_link is DH frame 0 turned 180 deg about z
DH_BASE_YAW_DEG = 180.0
# Plug length: tool0 -> ev_plug_tip in the real URDF
PLUG_LENGTH = 0.14
# 180 deg/s joint speed limit from the proposal
VMAX = [np.pi, np.pi, np.pi, np.pi, np.pi, np.pi]


def find_robot_profile(robot=DEFAULT_ROBOT, path=None):
    """Path of config/robots/<robot>.yaml.

    Uses 'path' if given, else the source folder, else the installed ROS share folder.
    """
    if path is not None and os.path.exists(path):
        return path
    source_file = os.path.join(SOURCE_CONFIG, "robots", robot + ".yaml")
    if os.path.exists(source_file):
        return source_file
    from ament_index_python.packages import get_package_share_directory
    share = get_package_share_directory("ev_charging_control")
    return os.path.join(share, "config", "robots", robot + ".yaml")


def home_from_profile(cfg):
    """(home TCP pose as 4x4, IK seed) from a robot profile."""
    home = cfg["home"]
    T_home = home_tcp_pose(home["tcp_xyz"], home["pitch_down_deg"])
    return T_home, home["q_seed"]


def distance_from_line(point, line_start, line_end):
    """Shortest distance from 'point' to the straight line start -> end."""
    direction = line_end - line_start
    direction = direction / np.linalg.norm(direction)
    offset = point - line_start
    along = np.dot(offset, direction)
    sideways = offset - along * direction
    return np.linalg.norm(sideways)


def run_one_preset(model, cfg, name, home_q, standoff, depth, t_insert):
    """Simulate one docking. Returns a dictionary with the results."""
    result = {"ok": False}

    # 1. Where is the port, and where must the plug go?
    T_port = port_in_base(cfg, name)
    T_pre, T_ins = insertion_targets(T_port, standoff, depth)

    # 2. APPROACH: IK for the pre-insert pose, then a quintic joint move
    q_pre = model.ik(T_pre, home_q)
    if q_pre is None:
        result["why"] = "approach pose unreachable"
        return result
    approach_time = min_duration_quintic(home_q, q_pre, VMAX, 3.0)
    approach = joint_quintic(home_q, q_pre, approach_time)

    # 3. INSERT: straight line from pre-insert to insert, IK at every sample
    times, poses = cartesian_line(model.fk(q_pre), T_ins, t_insert)
    insertion = poses_to_joints(model, times, poses, q_pre)
    if insertion is None:
        result["why"] = "IK failed along insertion line"
        return result
    insertion = retime_for_limits(insertion, VMAX)

    # 4. CONFIRM: error at the end
    q_final = insertion.q[-1]
    position_error, rotation_error = pose_error_metrics(model.fk(q_final), T_ins)

    # How straight was the path? (largest sideways distance from the ideal line)
    worst_deviation = 0.0
    for k in range(len(insertion.q)):
        tip_position = model.fk(insertion.q[k])[0:3, 3]
        deviation = distance_from_line(tip_position, T_pre[0:3, 3], T_ins[0:3, 3])
        if deviation > worst_deviation:
            worst_deviation = deviation

    peak_speed, rms_jerk = smoothness_metrics(insertion)

    result["ok"] = position_error < 0.005 and rotation_error < 1.0
    result["pos_err_mm"] = position_error * 1000.0
    result["rot_err_deg"] = rotation_error
    result["line_dev_mm"] = worst_deviation * 1000.0
    result["approach_s"] = approach.duration
    result["insert_s"] = insertion.duration
    result["peak_qd"] = peak_speed
    result["rms_jerk"] = rms_jerk
    return result


def run(model, cfg, home_q, standoff=0.10, depth=0.05, t_insert=4.0, verbose=True):
    """Run every preset in the config. Returns {preset_name: result_dict}."""
    results = {}
    for name in cfg["presets"]:
        results[name] = run_one_preset(model, cfg, name, home_q, standoff, depth, t_insert)

    if verbose:
        for name in results:
            r = results[name]
            if "why" in r:
                print("[FAIL] %-8s %s" % (name, r["why"]))
                continue
            if r["ok"]:
                label = "PASS"
            else:
                label = "FAIL"
            print("[%s] %-8s pos %.3f mm | rot %.4f deg | line dev %.3f mm | approach %.1fs insert %.1fs | peak qd %.2f rad/s"
                  % (label, name, r["pos_err_mm"], r["rot_err_deg"], r["line_dev_mm"],
                     r["approach_s"], r["insert_s"], r["peak_qd"]))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline docking pipeline check")
    parser.add_argument("--robot", default=DEFAULT_ROBOT, help="robot profile: ur5, ur3 (config/robots/<name>.yaml)")
    parser.add_argument("--profile", default=None, help="path to a robot profile file instead of --robot")
    parser.add_argument("--urdf", default=None, help="URDF file (run xacro first) to use instead of DH")
    parser.add_argument("--compare", default=None, help="URDF file: compare its FK with the DH table")
    parser.add_argument("--base-link", default="base_link")
    parser.add_argument("--flange-link", default="tool0")
    parser.add_argument("--tcp-z", type=float, default=PLUG_LENGTH, help="plug length [m]")
    parser.add_argument("--dh-base-yaw-deg", type=float, default=DH_BASE_YAW_DEG,
                        help="base_link -> DH frame 0 turn about z (180 for ur_description arms)")
    args = parser.parse_args(argv)

    profile_file = find_robot_profile(args.robot, args.profile)
    cfg = load_presets(profile_file)
    ur_type = cfg["ur_type"]
    print("Robot profile: " + profile_file + " (ur_type " + ur_type + ")")

    # Mode 1: only compare the DH table with a URDF
    if args.compare is not None:
        dh_model = build_model("dh", tcp_xyz=(0.0, 0.0, 0.0), dh_base_yaw_deg=args.dh_base_yaw_deg,
                               ur_type=ur_type)
        urdf_model = URDFChain.from_file(args.compare, args.base_link, args.flange_link)
        worst_position, worst_rotation = compare_models(dh_model, urdf_model)
        print("URDF joints: " + str(urdf_model.joint_names))
        print("DH vs URDF max FK mismatch: %.3f mm, %.4f deg" % (worst_position * 1000.0, worst_rotation))
        if worst_position < 1e-4 and worst_rotation < 1e-2:
            print("MATCH")
        else:
            print("MISMATCH: base/tool frames differ from DH frame 0/6, or the DH table is off. "
                  "Use kinematics_source:=urdf, or fix the DH table.")
        return 0

    # Mode 2: run the docking pipeline
    tcp_xyz = (0.0, 0.0, args.tcp_z)
    if args.urdf is not None:
        f = open(args.urdf, encoding="utf-8")
        urdf_text = f.read()
        f.close()
        model = build_model("urdf", urdf_text, args.base_link, args.flange_link, tcp_xyz)
    else:
        model = build_model("dh", tcp_xyz=tcp_xyz, dh_base_yaw_deg=args.dh_base_yaw_deg, ur_type=ur_type)
    print("Model: " + type(model).__name__ + ", joints " + str(model.joint_names))

    T_home, home_seed = home_from_profile(cfg)
    home_q = model.ik(T_home, home_seed)
    if home_q is None:
        print("Home pose unreachable with this model; change 'home' in " + profile_file)
        return 1
    print("Home q: " + str(np.round(home_q, 3).tolist()))

    results = run(model, cfg, home_q)
    for name in results:
        if not results[name]["ok"]:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
