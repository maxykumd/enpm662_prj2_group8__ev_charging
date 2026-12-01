"""Offline tests: python3 -m pytest src/ev_charging_control/test (or colcon test)."""
import os

import numpy as np
import pytest

from ev_charging_control.kinematics import (DHRobot, URDFChain, compare_models, pose_error,
                                            pose_error_metrics, wrap_to_pi)
from ev_charging_control.model_factory import build_model
from ev_charging_control.offline_check import DH_BASE_YAW_DEG, PLUG_LENGTH, home_from_profile, run
from ev_charging_control.presets import load_presets, port_from_tag_pose, port_in_base, tag_in_base
from ev_charging_control.task_frames import insertion_targets
from ev_charging_control.trajectory import cartesian_line, joint_quintic, poses_to_joints

HERE = os.path.dirname(__file__)
ROBOTS_FOLDER = os.path.join(HERE, "..", "config", "robots")
PRESETS = os.path.join(ROBOTS_FOLDER, "ur5.yaml")     # the default robot profile


def test_analytic_ik_roundtrip():
    r = DHRobot()
    rng = np.random.default_rng(1)
    for _ in range(200):
        q = rng.uniform(-np.pi, np.pi, 6)
        T = r.fk(q)
        sols = r.ik_analytic(T)
        assert sols, "no IK solution for a reachable pose"
        for s in sols:
            p, a = pose_error_metrics(r.fk(s), T)
            assert p < 1e-6 and a < 1e-4
        assert min(np.linalg.norm(wrap_to_pi(s - q)) for s in sols) < 1e-4


def test_jacobian_matches_finite_difference():
    r = build_model("dh")
    q = np.array([0.3, -1.2, 1.1, -0.4, 0.8, 0.2])
    J = r.jacobian(q)
    eps = 1e-6
    Jn = np.column_stack([pose_error(r.fk(q), r.fk(q + eps * np.eye(6)[k])) / eps for k in range(6)])
    assert np.abs(J - Jn).max() < 1e-5


def test_dls_ik_converges():
    r = build_model("dh")
    q_true = np.array([0.5, -1.0, 1.2, -0.3, 1.0, 0.4])
    q = r.ik_dls(r.fk(q_true), q_true + 0.2)
    assert q is not None
    p, a = pose_error_metrics(r.fk(q), r.fk(q_true))
    assert p < 1e-4 and a < 1e-2


def test_insertion_line_is_straight():
    r = build_model("dh", dh_base_yaw_deg=DH_BASE_YAW_DEG)
    cfg = load_presets(PRESETS)
    T_home, seed = home_from_profile(cfg)
    home = r.ik(T_home, seed)
    T_pre, T_ins = insertion_targets(port_in_base(cfg, "sedan"), 0.10, 0.05)
    q_pre = r.ik(T_pre, home)
    t, poses = cartesian_line(r.fk(q_pre), T_ins, 4.0)
    traj = poses_to_joints(r, t, poses, q_pre)
    assert traj is not None
    assert np.allclose(traj.qd[0], 0) and np.allclose(traj.qd[-1], 0)
    p, a = pose_error_metrics(r.fk(traj.q[-1]), T_ins)
    assert p < 1e-4 and a < 1e-2


def test_quintic_endpoints():
    tr = joint_quintic(np.zeros(6), np.ones(6), 2.0)
    assert np.allclose(tr.q[0], 0) and np.allclose(tr.q[-1], 1)
    assert np.allclose(tr.qd[0], 0) and np.allclose(tr.qd[-1], 0)


def test_all_presets_pass_offline():
    r = build_model("dh", dh_base_yaw_deg=DH_BASE_YAW_DEG)
    cfg = load_presets(PRESETS)
    T_home, seed = home_from_profile(cfg)
    home = r.ik(T_home, seed)
    res = run(r, cfg, home, verbose=False)
    assert all(v["ok"] for v in res.values()), res


def test_tag_to_port_roundtrip():
    cfg = load_presets(PRESETS)
    T_port = port_in_base(cfg, "angled")
    assert np.allclose(port_from_tag_pose(cfg, tag_in_base(cfg, "angled")), T_port)


# =============================================================================
# Tests for the REAL robot (ev_charger_description package).
# Every test runs once for EACH robot profile in config/robots/ (ur5, ur3),
# so a new profile is checked automatically.
# =============================================================================
import math
import xml.etree.ElementTree as ET

import yaml

from ev_charging_control.kinematics import make_T, rpy_to_matrix

ROBOT_YAML = os.path.join(HERE, "..", "config", "robot.yaml")
REAL_PKG = os.path.join(HERE, "..", "..", "ev_charger_description")


def robot_profiles():
    """List of (name, profile dict) for every config/robots/*.yaml file."""
    profiles = []
    for file_name in sorted(os.listdir(ROBOTS_FOLDER)):
        if file_name.endswith(".yaml"):
            name = file_name[:-5]
            profiles.append((name, load_presets(os.path.join(ROBOTS_FOLDER, file_name))))
    return profiles


def real_urdf_path(ur_type):
    """Flattened real URDF for this arm (see the comment at the top of the file)."""
    return os.path.join(HERE, "data", "ev_charger_" + ur_type + ".urdf")


def read_text(path):
    f = open(path, "r", encoding="utf-8")
    text = f.read()
    f.close()
    return text


def fsm_params():
    """The ev_docking_fsm parameters from config/robot.yaml."""
    f = open(ROBOT_YAML, "r", encoding="utf-8")
    cfg = yaml.safe_load(f)
    f.close()
    return cfg["ev_docking_fsm"]["ros__parameters"]


def fixed_joint_origin(urdf_text, joint_name):
    """(xyz, rpy) of one joint in the URDF."""
    root = ET.fromstring(urdf_text)
    for joint in root.findall("joint"):
        if joint.get("name") == joint_name:
            origin = joint.find("origin")
            xyz = []
            for value in origin.get("xyz").split():
                xyz.append(float(value))
            rpy = []
            for value in origin.get("rpy").split():
                rpy.append(float(value))
            return xyz, rpy
    raise KeyError(joint_name)


def test_every_profile_has_a_urdf_copy():
    for name, cfg in robot_profiles():
        assert name == cfg["ur_type"], "file robots/" + name + ".yaml should have ur_type: " + name
        assert os.path.exists(real_urdf_path(cfg["ur_type"])), "make test/data/ev_charger_" + name + ".urdf with xacro"


def test_real_urdf_names_match_config():
    """Joint names, flange and plug tip in the real URDF match config/robot.yaml."""
    params = fsm_params()
    for name, cfg in robot_profiles():
        text = read_text(real_urdf_path(cfg["ur_type"]))
        model = URDFChain(text, params["base_link"], params["flange_link"])
        assert model.joint_names == params["joint_names"], name

        # The plug tip in the URDF must be where tcp_xyz says it is
        plug = URDFChain(text, params["flange_link"], "ev_plug_tip")
        T_flange_tip = plug.fk(np.zeros(0))
        assert np.allclose(T_flange_tip[0:3, 3], params["tcp_xyz"]), name
        assert np.allclose(T_flange_tip[0:3, 0:3], np.eye(3)), name
        assert abs(PLUG_LENGTH - params["tcp_xyz"][2]) < 1e-9

        # Camera frames used by perception exist under the flange
        URDFChain(text, params["flange_link"], "camera_optical_frame")


def test_real_urdf_matches_dh_with_base_yaw():
    """Each real arm equals its DH table once DH frame 0 is turned 180 deg about z."""
    for name, cfg in robot_profiles():
        real = URDFChain.from_file(real_urdf_path(cfg["ur_type"]), "base_link", "tool0")
        dh = build_model("dh", tcp_xyz=(0.0, 0.0, 0.0), dh_base_yaw_deg=180.0, ur_type=cfg["ur_type"])
        p, a = compare_models(dh, real)
        assert p < 1e-6 and a < 1e-4, name


def test_all_presets_pass_offline_real_urdf():
    params = fsm_params()
    for name, cfg in robot_profiles():
        r = build_model("urdf", read_text(real_urdf_path(cfg["ur_type"])), "base_link", "tool0",
                        params["tcp_xyz"])
        T_home, seed = home_from_profile(cfg)
        home = r.ik(T_home, seed)
        assert home is not None, name
        res = run(r, cfg, home, verbose=False)
        for preset in res:
            assert res[preset]["ok"], (name, preset, res[preset])


def test_arm_stays_clear_of_pedestal():
    """Elbow, wrists and flange stay 5 cm above the pedestal top, or 0.2 m to
    the side of it, from home through approach and insertion (DH model)."""
    for name, cfg in robot_profiles():
        r = build_model("dh", dh_base_yaw_deg=180.0, ur_type=cfg["ur_type"])
        T_home, seed = home_from_profile(cfg)
        home = r.ik(T_home, seed)
        for preset in cfg["presets"]:
            T_pre, T_ins = insertion_targets(port_in_base(cfg, preset), 0.10, 0.05)
            q_pre = r.ik(T_pre, home)
            approach = joint_quintic(home, q_pre, 3.0)
            t, poses = cartesian_line(r.fk(q_pre), T_ins, 4.0)
            insertion = poses_to_joints(r, t, poses, q_pre)
            all_q = list(approach.q) + list(insertion.q)
            for q in all_q:
                frames = r.link_transforms(q)
                for k in range(2, 7):            # elbow ... flange
                    p = frames[k][0:3, 3]
                    side = math.hypot(p[0], p[1])
                    assert p[2] > 0.05 or side > 0.2, (name, preset, k, p)


def test_robot_base_height_matches_urdf():
    for name, cfg in robot_profiles():
        xyz, rpy = fixed_joint_origin(read_text(real_urdf_path(cfg["ur_type"])), "base_joint")
        assert np.allclose(cfg["robot_base_in_world"]["xyz"], xyz), name
        assert np.allclose(cfg["robot_base_in_world"]["rpy"], rpy), name


@pytest.mark.skipif(not os.path.isdir(REAL_PKG), reason="ev_charger_description not next to this package")
def test_presets_match_world_files():
    """A preset that names a world must match the panel pose baked into it."""
    for name, cfg in robot_profiles():
        for preset_name in cfg["presets"]:
            preset = cfg["presets"][preset_name]
            if "world" not in preset:
                continue     # panel is spawned at port_xyz instead
            world = ET.fromstring(read_text(os.path.join(REAL_PKG, "worlds", preset["world"])))
            pose_text = None
            for model in world.iter("model"):
                if model.get("name") == "vehicle_panel":
                    pose_text = model.find("pose").text
            assert pose_text is not None, (name, preset_name)
            pose = []
            for value in pose_text.split():
                pose.append(float(value))
            assert np.allclose(pose[0:3], preset["port_xyz"]), (name, preset_name)
            assert abs(math.degrees(pose[5]) - preset["yaw_deg"]) < 0.01, (name, preset_name)
            assert abs(math.degrees(pose[4]) - preset["pitch_deg"]) < 0.01, (name, preset_name)


def test_spawned_panel_pose_matches_port_frame():
    """vehicle_panel_pose (used when a preset has no world) puts the real panel
    where preset_port_in_base expects the port. Panel link: +X into the car,
    so the port's outward z axis must be the link's -X."""
    from ev_charging_control.task_frames import preset_port_in_base, vehicle_panel_pose
    from ev_charging_control.kinematics import rot_x, rot_y, rot_z
    preset = {"port_xyz": [0.5, 0.1, 0.7], "yaw_deg": 15.0, "pitch_deg": 5.0}
    x, y, z, roll, pitch, yaw = vehicle_panel_pose(preset)
    R_link = rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)      # Gazebo -R -P -Y order
    T_port = preset_port_in_base(preset, np.eye(4))
    assert np.allclose(T_port[0:3, 3], [x, y, z])
    assert np.allclose(T_port[0:3, 2], -R_link[:, 0])    # port z = -link X
    assert np.allclose(T_port[0:3, 1], R_link[:, 2])     # port y = link Z (up)


@pytest.mark.skipif(not os.path.isdir(REAL_PKG), reason="ev_charger_description not next to this package")
def test_tag_in_port_matches_panel_model():
    """tag_in_port (every robot profile and robot.yaml) agrees with vehicle_panel.urdf.xacro.

    Panel link: +X into the car, socket centre at the origin. The tag's black
    square visual gives the tag centre; its front face is half a thickness
    closer to the robot. apriltag_ros tag axes in the panel link (checked by
    decoding the white bits as tag36h11 id 0): x = -Z, y = +Y, z = +X.
    """
    root = ET.fromstring(read_text(os.path.join(REAL_PKG, "urdf", "vehicle_panel.urdf.xacro")))
    tag_xyz = None
    thickness = None
    for visual in root.iter("visual"):
        if visual.get("name") == "apriltag_36h11_id0":
            tag_xyz = []
            for value in visual.find("origin").get("xyz").split():
                tag_xyz.append(float(value))
            thickness = float(visual.find("geometry/box").get("size").split()[0])
    assert tag_xyz is not None

    # Port frame axes written in the panel link (each COLUMN is one port axis):
    # port x = -Y, port y = +Z, port z = -X (out of the socket)
    R_link_port = np.array([[0.0, 0.0, -1.0],
                            [-1.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0]])
    R_link_tag = np.array([[0.0, 0.0, 1.0],
                           [0.0, 1.0, 0.0],
                           [-1.0, 0.0, 0.0]])
    tag_face = np.array([tag_xyz[0] - thickness / 2.0, tag_xyz[1], tag_xyz[2]])
    expected = make_T(R_link_port.T @ R_link_tag, R_link_port.T @ tag_face)

    for name, cfg in robot_profiles():
        rpy = cfg["tag_in_port"]["rpy"]
        got = make_T(rpy_to_matrix(rpy[0], rpy[1], rpy[2]), cfg["tag_in_port"]["xyz"])
        assert np.allclose(got, expected, atol=1e-6), name

    params = fsm_params()
    rpy = params["tag_in_port_rpy"]
    got = make_T(rpy_to_matrix(rpy[0], rpy[1], rpy[2]), params["tag_in_port_xyz"])
    assert np.allclose(got, expected, atol=1e-6)
