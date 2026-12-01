# model_factory.py

# decides which robot model the code uses:
# source = "dh"   -> hand-derived UR DH table (fast analytic IK)
# source = "urdf" -> read the joints from the robot URDF
# Either way, model.fk(q) gives the pose of the PLUG TIP (TCP) in base_link.

# dh_base_yaw_deg: the real UR5 URDF (ur_description) puts base_link turned
# 180 degrees about z compared with DH frame 0 (ur_description calls DH
# frame 0 "base"). With dh_base_yaw_deg = 180 the DH table gives exactly the
# same FK as the real URDF (checked in test_kinematics.py), so the fast
# analytic IK can still be used.

import math
import numpy as np
from .kinematics import UR_DH_TABLES, DHRobot, URDFChain, make_T, rot_z, rpy_to_matrix


def tcp_transform(xyz=(0.0, 0.0, 0.14), rpy=(0.0, 0.0, 0.0)):
    """4x4 transform from the flange (tool0) to the plug tip.

    Default: plug tip is 0.14 m along the flange z axis (the real plug,
    tool0 -> ev_plug_tip in ev_charger_description).
    """
    R = rpy_to_matrix(rpy[0], rpy[1], rpy[2])
    return make_T(R, xyz)


def build_model(source="dh", urdf_xml=None, base_link="base_link", flange_link="tool0",
                tcp_xyz=(0.0, 0.0, 0.14), tcp_rpy=(0.0, 0.0, 0.0), joint_limit=2.0 * math.pi,
                dh_base_yaw_deg=180.0, ur_type="ur5"):
    """Create and return the robot model.

    ur_type picks the DH table ("ur5", "ur3", see kinematics.UR_DH_TABLES).
    It only matters for source="dh"; the URDF already knows its own sizes.
    """
    T_tcp = tcp_transform(tcp_xyz, tcp_rpy)

    if source == "dh":
        if ur_type not in UR_DH_TABLES:
            raise ValueError("No DH table for ur_type '" + str(ur_type) + "'. Known: " +
                             str(list(UR_DH_TABLES.keys())))
        model = DHRobot(UR_DH_TABLES[ur_type])
        model.T_tool = T_tcp
        # base_link -> DH frame 0 (a turn about z, 180 deg for the real UR5)
        model.T_base = make_T(rot_z(math.radians(dh_base_yaw_deg)), [0.0, 0.0, 0.0])
        model.lower = np.full(model.n, -joint_limit)
        model.upper = np.full(model.n, joint_limit)
        return model

    if source == "urdf":
        if urdf_xml is None or urdf_xml == "":
            raise ValueError("source='urdf' needs the URDF text (robot_description)")
        model = URDFChain(urdf_xml, base_link, flange_link, T_tool=T_tcp)
        return model

    raise ValueError("Unknown kinematics source '" + str(source) + "' (use 'dh' or 'urdf')")
