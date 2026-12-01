# kinematics.py
# Forward kinematics (FK), Jacobian and inverse kinematics (IK) for the arm.
#
#   q        = list of the 6 joint angles in radians
#   T        = 4x4 "homogeneous transform" matrix (rotation + position)
#   TCP      = "tool centre point" = the tip of the charging plug
#   flange   = the end of the robot wrist "tool0"
#
# There are two robot models. Both have the same functions
# (fk, jacobian, ik), so the rest of the code can use either one:
#
#   DHRobot    - built from the hand-derived DH table, with analytic IK.
#   URDFChain  - built by reading the joints from the robot's URDF ev_charger_description/urdf/master.urdf.xacro).

import math
import xml.etree.ElementTree as ET
import numpy as np


# -----------------------------------------------------------------------------
# PART 1: small helper functions for rotations and transforms
# -----------------------------------------------------------------------------

def rot_x(angle):
    """3x3 rotation matrix about the x axis."""
    c = math.cos(angle)
    s = math.sin(angle)
    R = np.array([
        [1.0, 0.0, 0.0],
        [0.0, c, -s],
        [0.0, s, c],
    ])
    return R


def rot_y(angle):
    """3x3 rotation matrix about the y axis."""
    c = math.cos(angle)
    s = math.sin(angle)
    R = np.array([
        [c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c],
    ])
    return R


def rot_z(angle):
    """3x3 rotation matrix about the z axis."""
    c = math.cos(angle)
    s = math.sin(angle)
    R = np.array([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1.0],
    ])
    return R


def rpy_to_matrix(roll, pitch, yaw):
    """Roll-pitch-yaw angles to a 3x3 rotation matrix.

    This is the same convention URDF files use:
        R = Rz(yaw) * Ry(pitch) * Rx(roll)
    """
    R = rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)
    return R


def make_T(R, p):
    """Build a 4x4 transform from a 3x3 rotation R and a position p=[x,y,z]."""
    T = np.eye(4)
    T[0:3, 0:3] = R
    T[0, 3] = p[0]
    T[1, 3] = p[1]
    T[2, 3] = p[2]
    return T


def inv_T(T):
    """Inverse of a 4x4 transform.

    For a transform the inverse is easy:
        R_inv = R transpose
        p_inv = -R transpose * p
    """
    R = T[0:3, 0:3]
    p = T[0:3, 3]
    R_inv = R.T
    p_inv = -R.T @ p
    return make_T(R_inv, p_inv)


def axis_angle_to_matrix(axis, angle):
    """Rotation of 'angle' radians about the unit vector 'axis' (Rodrigues formula)."""
    axis = np.array(axis, dtype=float)
    length = np.linalg.norm(axis)
    if length < 1e-12:
        return np.eye(3)
    kx = axis[0] / length
    ky = axis[1] / length
    kz = axis[2] / length

    # K is the "skew symmetric" matrix of the axis
    K = np.array([
        [0.0, -kz, ky],
        [kz, 0.0, -kx],
        [-ky, kx, 0.0],
    ])
    R = np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)
    return R


def rotation_log(R):
    """Turn a rotation matrix into a rotation vector (axis * angle).

    We use this to measure orientation error: the length of the returned vector is the error angle in radians.
    """
    # The angle comes from the trace of R:  trace = 1 + 2 cos(angle)
    cos_angle = (R[0, 0] + R[1, 1] + R[2, 2] - 1.0) / 2.0
    if cos_angle > 1.0:
        cos_angle = 1.0
    if cos_angle < -1.0:
        cos_angle = -1.0
    angle = math.acos(cos_angle)

    # Case 1: (almost) no rotation
    if angle < 1e-9:
        return np.zeros(3)

    # Case 2: angle very close to 180 degrees. The normal formula divides by
    # sin(angle) which is ~0, so we get the axis a different way.
    if math.pi - angle < 1e-6:
        M = (R + np.eye(3)) / 2.0
        diag = np.array([M[0, 0], M[1, 1], M[2, 2]])
        for i in range(3):
            if diag[i] < 0.0:
                diag[i] = 0.0
        diag = np.sqrt(diag)
        best = 0
        for i in range(3):
            if diag[i] > diag[best]:
                best = i
        if diag[best] > 1e-9:
            axis = M[:, best] / diag[best]
        else:
            axis = diag
        axis = axis / np.linalg.norm(axis)
        return axis * angle

    # Case 3: the normal formula
    w = np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1],
    ])
    return w * angle / (2.0 * math.sin(angle))


def pose_error(T_current, T_target):
    """6 numbers: [position error (3), orientation error (3)].

    Both are "target minus current", expressed in the base frame.
    IK uses this to know which way to move.
    """
    position_error = T_target[0:3, 3] - T_current[0:3, 3]
    R_diff = T_target[0:3, 0:3] @ T_current[0:3, 0:3].T
    rotation_error = rotation_log(R_diff)
    error = np.zeros(6)
    error[0:3] = position_error
    error[3:6] = rotation_error
    return error


def pose_error_metrics(T_current, T_target):
    """Return (position error in metres, orientation error in degrees).

    These are the two numbers we compare to the project spec
    (less than 5 mm and less than 1 degree).
    """
    e = pose_error(T_current, T_target)
    position_error_m = float(np.linalg.norm(e[0:3]))
    rotation_error_deg = float(np.degrees(np.linalg.norm(e[3:6])))
    return position_error_m, rotation_error_deg


def wrap_angle(angle):
    """Put one angle into the range [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def wrap_to_pi(q):
    """Put every angle in the list q into the range [-pi, pi)."""
    q = np.array(q, dtype=float)
    result = np.zeros(len(q))
    for i in range(len(q)):
        result[i] = wrap_angle(q[i])
    return result


# ----------------------------------------------------------------------------------------------------
# PART 2: base class with the Jacobian and the numerical IK
# DHRobot and URDFChain both inherit from this class. They only need to
# provide fk(q) and joint_axes(q). The Jacobian and the damped least squares
# IK below then work for both of them.

class KinematicModel:

    def __init__(self):
        self.joint_names = []
        self.lower = np.array([])   # lower joint limits [rad]
        self.upper = np.array([])   # upper joint limits [rad]

    @property
    def n(self):
        """Number of joints."""
        return len(self.joint_names)

    def fk(self, q):
        """Forward kinematics. Must be written by the child class."""
        raise NotImplementedError

    def joint_axes(self, q):
        """List of (point_on_axis, axis_direction) for every joint, in the
        base frame. Must be written by the child class."""
        raise NotImplementedError

    def jacobian(self, q):
        """Geometric Jacobian, size 6 x n.

        For a revolute joint i with axis direction z_i through point o_i:
            linear part  (rows 0-2) = z_i x (p_end - o_i)
            angular part (rows 3-5) = z_i
        """
        q = np.array(q, dtype=float)
        p_end = self.fk(q)[0:3, 3]
        axes = self.joint_axes(q)

        J = np.zeros((6, self.n))
        for i in range(self.n):
            o_i = axes[i][0]
            z_i = axes[i][1]
            linear = np.cross(z_i, p_end - o_i)
            J[0, i] = linear[0]
            J[1, i] = linear[1]
            J[2, i] = linear[2]
            J[3, i] = z_i[0]
            J[4, i] = z_i[1]
            J[5, i] = z_i[2]
        return J

    def within_limits(self, q):
        """True if every joint angle is inside its limits."""
        for i in range(len(q)):
            if q[i] < self.lower[i] - 1e-9:
                return False
            if q[i] > self.upper[i] + 1e-9:
                return False
        return True

    def clip_to_limits(self, q):
        """Push any joint that is outside its limits back to the limit."""
        q_clipped = np.array(q, dtype=float)
        for i in range(len(q_clipped)):
            if q_clipped[i] < self.lower[i]:
                q_clipped[i] = self.lower[i]
            if q_clipped[i] > self.upper[i]:
                q_clipped[i] = self.upper[i]
        return q_clipped

    def ik_dls(self, T_target, q_seed, max_iters=300, pos_tol=1e-5, rot_tol=1e-4,
               damping=0.05, max_step=0.3):
        """Numerical IK with Damped Least Squares (Levenberg-Marquardt style).

        Each loop:
            e   = pose error (6 numbers)
            J   = Jacobian
            dq  = J^T (J J^T + lambda^2 I)^-1 e
            q   = q + dq
        The damping 'lambda' stops dq from blowing up near singularities.

        Returns the joint angles, or None if it did not converge.
        """
        q = np.array(q_seed, dtype=float)
        lambda_squared = damping * damping

        for iteration in range(max_iters):
            T_now = self.fk(q)
            e = pose_error(T_now, T_target)

            position_error = np.linalg.norm(e[0:3])
            rotation_error = np.linalg.norm(e[3:6])
            if position_error < pos_tol and rotation_error < rot_tol:
                return self.clip_to_limits(q)

            J = self.jacobian(q)
            A = J @ J.T + lambda_squared * np.eye(6)
            dq = J.T @ np.linalg.solve(A, e)

            # Limit the biggest joint step so we do not jump too far at once
            biggest = np.max(np.abs(dq))
            if biggest > max_step:
                dq = dq * (max_step / biggest)

            q = self.clip_to_limits(q + dq)

        return None  # did not converge

    def ik(self, T_target, q_seed):
        """IK near q_seed. Tries DLS from the seed, then from a few random
        seeds close to it. Child classes can replace this with something better."""
        q = self.ik_dls(T_target, q_seed)
        if q is not None:
            return q

        random_generator = np.random.default_rng(0)
        for attempt in range(8):
            noise = random_generator.uniform(-0.5, 0.5, self.n)
            new_seed = np.array(q_seed, dtype=float) + noise
            q = self.ik_dls(T_target, new_seed)
            if q is not None:
                return q
        return None


# ---------------------------------------------------------------------------------------------
# PART 3: the DH model (UR5)

def dh_transform(theta, d, a, alpha):
    """One row of the standard DH table as a 4x4 matrix.

        T = Rz(theta) * Tz(d) * Tx(a) * Rx(alpha)
    """
    ct = math.cos(theta)
    st = math.sin(theta)
    ca = math.cos(alpha)
    sa = math.sin(alpha)
    T = np.array([
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0.0, sa, ca, d],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return T


UR5_JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

# Universal Robots' published standard DH parameters for the UR5.
# Units: metres and radians. One value per joint (joint 1 ... joint 6).
UR5_DH = {
    "d": [0.089159, 0.0, 0.0, 0.10915, 0.09465, 0.0823],
    "a": [0.0, -0.425, -0.39225, 0.0, 0.0, 0.0],
    "alpha": [math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0],
    "theta_offset": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
}

# Universal Robots' published standard DH parameters for the UR3
# (same values as ur_description/config/ur3/default_kinematics.yaml).
UR3_DH = {
    "d": [0.1519, 0.0, 0.0, 0.11235, 0.08535, 0.0819],
    "a": [0.0, -0.24365, -0.21325, 0.0, 0.0, 0.0],
    "alpha": [math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0],
    "theta_offset": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
}

# Pick a DH table by robot type: UR_DH_TABLES["ur3"].
UR_DH_TABLES = {
    "ur5": UR5_DH,
    "ur3": UR3_DH,
}


class DHRobot(KinematicModel):

    def __init__(self, dh_table=None):
        KinematicModel.__init__(self)
        if dh_table is None:
            dh_table = UR5_DH
        self.d = list(dh_table["d"])
        self.a = list(dh_table["a"])
        self.alpha = list(dh_table["alpha"])
        self.theta_offset = list(dh_table["theta_offset"])
        self.joint_names = list(UR5_JOINT_NAMES)
        self.lower = np.full(6, -2.0 * math.pi)   # +/- 360 degrees
        self.upper = np.full(6, 2.0 * math.pi)
        # Extra fixed transforms before and after the DH chain:
        self.T_base = np.eye(4)   # world -> DH frame 0 (identity = base_link)
        self.T_tool = np.eye(4)   # flange (tool0) -> TCP (plug tip)

    def link_transforms(self, q):
        """List of the frames T_0^0, T_0^1, ..., T_0^6 (without T_tool)."""
        frames = []
        T = self.T_base.copy()
        frames.append(T)
        for i in range(6):
            theta = q[i] + self.theta_offset[i]
            A_i = dh_transform(theta, self.d[i], self.a[i], self.alpha[i])
            T = T @ A_i
            frames.append(T)
        return frames

    def fk(self, q):
        """TCP pose in base_link for joint angles q."""
        frames = self.link_transforms(q)
        T_flange = frames[6]
        return T_flange @ self.T_tool

    def joint_axes(self, q):
        """In standard DH, joint i turns about the z axis of frame i-1."""
        frames = self.link_transforms(q)
        axes = []
        for i in range(6):
            T = frames[i]
            point = T[0:3, 3]
            z_axis = T[0:3, 2]
            axes.append((point, z_axis))
        return axes

    # ------------------------------------------------------------------
    # Closed-form (analytic) IK for UR-type arms. Gives up to 8 answers:
    #   2 choices for joint 1 (shoulder left/right)
    #   2 choices for joint 5 (wrist up/down)
    #   2 choices for joint 3 (elbow up/down)
    # ------------------------------------------------------------------
    def ik_analytic(self, T_target):
        d1 = self.d[0]
        d4 = self.d[3]
        d6 = self.d[5]
        a2 = self.a[1]
        a3 = self.a[2]

        # Work with the flange pose in DH frame 0
        T = inv_T(self.T_base) @ T_target @ inv_T(self.T_tool)

        solutions = []

        # ---- Joint 1 ----
        # p05 = position of the wrist (frame 5), which is d6 behind the flange
        p05 = T @ np.array([0.0, 0.0, -d6, 1.0])
        r = math.sqrt(p05[0] * p05[0] + p05[1] * p05[1])
        if r < abs(d4):
            return solutions   # target is too close to the base axis
        phi = math.atan2(p05[1], p05[0])
        psi = math.acos(d4 / r)
        theta1_options = [phi + psi + math.pi / 2, phi - psi + math.pi / 2]

        for theta1 in theta1_options:
            s1 = math.sin(theta1)
            c1 = math.cos(theta1)

            # ---- Joint 5 ----
            c5 = (T[0, 3] * s1 - T[1, 3] * c1 - d4) / d6
            if abs(c5) > 1.0 + 1e-9:
                continue   # no solution for this joint 1
            if c5 > 1.0:
                c5 = 1.0
            if c5 < -1.0:
                c5 = -1.0

            for sign5 in [1.0, -1.0]:
                theta5 = sign5 * math.acos(c5)
                s5 = math.sin(theta5)

                # ---- Joint 6 ----
                if abs(s5) < 1e-8:
                    theta6 = 0.0   # wrist singularity: joint 6 can be anything
                else:
                    T60 = inv_T(T)
                    X = T60[0:3, 0]
                    Y = T60[0:3, 1]
                    num = (-X[1] * s1 + Y[1] * c1) / s5
                    den = (X[0] * s1 - Y[0] * c1) / s5
                    theta6 = math.atan2(num, den)

                # ---- Joints 2, 3 (planar 2-link problem) ----
                T01 = dh_transform(theta1, self.d[0], self.a[0], self.alpha[0])
                T45 = dh_transform(theta5, self.d[4], self.a[4], self.alpha[4])
                T56 = dh_transform(theta6, self.d[5], self.a[5], self.alpha[5])
                T14 = inv_T(T01) @ T @ inv_T(T45 @ T56)
                p13 = T14 @ np.array([0.0, -d4, 0.0, 1.0])
                p13 = p13[0:3]
                length13 = np.linalg.norm(p13)

                # Law of cosines for the elbow
                c3 = (length13 * length13 - a2 * a2 - a3 * a3) / (2.0 * a2 * a3)
                if abs(c3) > 1.0 + 1e-9:
                    continue   # out of reach
                if c3 > 1.0:
                    c3 = 1.0
                if c3 < -1.0:
                    c3 = -1.0

                for sign3 in [1.0, -1.0]:
                    theta3 = sign3 * math.acos(c3)
                    sin_value = a3 * math.sin(theta3) / length13
                    if sin_value > 1.0:
                        sin_value = 1.0
                    if sin_value < -1.0:
                        sin_value = -1.0
                    theta2 = -math.atan2(p13[1], -p13[0]) + math.asin(sin_value)

                    # ---- Joint 4 ----
                    T12 = dh_transform(theta2, self.d[1], self.a[1], self.alpha[1])
                    T23 = dh_transform(theta3, self.d[2], self.a[2], self.alpha[2])
                    T34 = inv_T(T12 @ T23) @ T14
                    theta4 = math.atan2(T34[1, 0], T34[0, 0])

                    q = wrap_to_pi([theta1, theta2, theta3, theta4, theta5, theta6])

                    # Clean up tiny rounding errors with a few DLS steps
                    error = pose_error(self.fk(q), T_target)
                    if np.linalg.norm(error) > 1e-6:
                        q_polished = self.ik_dls(T_target, q, max_iters=50)
                        if q_polished is None:
                            continue
                        q = q_polished

                    solutions.append(q)

        return solutions

    def ik(self, T_target, q_seed):
        """Pick the analytic solution closest to q_seed. If there is none,
        fall back to the numerical DLS IK."""
        q_seed = np.array(q_seed, dtype=float)
        best_q = None
        best_cost = None

        for q in self.ik_analytic(T_target):
            # Each joint can go +/- 2*pi. Choose the version closest to the seed.
            q_near = np.zeros(6)
            for i in range(6):
                q_near[i] = q_seed[i] + wrap_angle(q[i] - q_seed[i])
            if not self.within_limits(q_near):
                q_near = wrap_to_pi(q_near)
                if not self.within_limits(q_near):
                    continue

            # Cost = how far the joints have to move
            cost = 0.0
            for i in range(6):
                cost = cost + (q_near[i] - q_seed[i]) ** 2

            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_q = q_near

        if best_q is not None:
            return best_q
        return KinematicModel.ik(self, T_target, q_seed)


# -----------------------------------------------------------------------------
# PART 4: robot model read from a URDF file
# -----------------------------------------------------------------------------

class URDFJoint:
    """Holds the information of one <joint> tag from the URDF."""

    def __init__(self):
        self.name = ""
        self.type = ""          # "fixed", "revolute" or "continuous"
        self.parent = ""        # parent link name
        self.child = ""         # child link name
        self.T_origin = np.eye(4)
        self.axis = np.array([1.0, 0.0, 0.0])
        self.lower = -2.0 * math.pi
        self.upper = 2.0 * math.pi


def read_urdf_joint(joint_element):
    """Turn one <joint> XML element into a URDFJoint object."""
    joint = URDFJoint()
    joint.name = joint_element.get("name")
    joint.type = joint_element.get("type")
    joint.parent = joint_element.find("parent").get("link")
    joint.child = joint_element.find("child").get("link")

    # <origin xyz="..." rpy="..."/>
    xyz = [0.0, 0.0, 0.0]
    rpy = [0.0, 0.0, 0.0]
    origin = joint_element.find("origin")
    if origin is not None:
        xyz_text = origin.get("xyz", "0 0 0").split()
        rpy_text = origin.get("rpy", "0 0 0").split()
        for i in range(3):
            xyz[i] = float(xyz_text[i])
            rpy[i] = float(rpy_text[i])
    joint.T_origin = make_T(rpy_to_matrix(rpy[0], rpy[1], rpy[2]), xyz)

    # <axis xyz="..."/>  (URDF default is the x axis)
    axis_element = joint_element.find("axis")
    if axis_element is not None:
        axis_text = axis_element.get("xyz").split()
        axis = np.array([float(axis_text[0]), float(axis_text[1]), float(axis_text[2])])
        joint.axis = axis / np.linalg.norm(axis)

    # <limit lower="..." upper="..."/>
    limit = joint_element.find("limit")
    if limit is not None:
        joint.lower = float(limit.get("lower", -2.0 * math.pi))
        joint.upper = float(limit.get("upper", 2.0 * math.pi))
    if joint.type == "continuous":
        joint.lower = -2.0 * math.pi
        joint.upper = 2.0 * math.pi
    return joint


class URDFChain(KinematicModel):
    """The joints between base_link and tip_link, read from a URDF string.

    If the file is .xacro, run 'xacro file.urdf.xacro > file.urdf' first.
    Fixed joints are included in the math. Revolute and continuous joints
    are the moving joints (the q values).
    """

    def __init__(self, urdf_xml, base_link, tip_link, T_tool=None):
        KinematicModel.__init__(self)

        # Read every <joint> and remember it by its child link name
        root = ET.fromstring(urdf_xml)
        joint_by_child = {}
        for joint_element in root.findall("joint"):
            joint = read_urdf_joint(joint_element)
            joint_by_child[joint.child] = joint

        # Walk from the tip back to the base, collecting the joints
        chain = []
        link = tip_link
        while link != base_link:
            if link not in joint_by_child:
                raise ValueError("No joint path from '" + base_link + "' to '" + tip_link +
                                 "' (stuck at '" + link + "')")
            joint = joint_by_child[link]
            chain.append(joint)
            link = joint.parent
        chain.reverse()   # now it goes base -> tip

        # Remember the moving joints
        lower_list = []
        upper_list = []
        for joint in chain:
            if joint.type == "fixed":
                continue
            if joint.type != "revolute" and joint.type != "continuous":
                raise ValueError("Joint type '" + joint.type + "' (" + joint.name + ") not supported")
            self.joint_names.append(joint.name)
            lower_list.append(joint.lower)
            upper_list.append(joint.upper)

        self.chain = chain
        self.lower = np.array(lower_list)
        self.upper = np.array(upper_list)
        if T_tool is None:
            self.T_tool = np.eye(4)
        else:
            self.T_tool = T_tool

    @classmethod
    def from_file(cls, path, base_link, tip_link, T_tool=None):
        """Same as URDFChain(...) but takes a file path."""
        f = open(path, "r", encoding="utf-8")
        text = f.read()
        f.close()
        return cls(text, base_link, tip_link, T_tool)

    def walk_chain(self, q):
        """Go joint by joint from the base. Returns (T_flange, list_of_axes)."""
        T = np.eye(4)
        axes = []
        k = 0   # index into q (only moving joints use a q value)
        for joint in self.chain:
            T = T @ joint.T_origin
            if joint.type != "fixed":
                point = T[0:3, 3].copy()
                direction = T[0:3, 0:3] @ joint.axis
                axes.append((point, direction))
                R_joint = axis_angle_to_matrix(joint.axis, q[k])
                T = T @ make_T(R_joint, [0.0, 0.0, 0.0])
                k = k + 1
        return T, axes

    def fk(self, q):
        T_flange, axes = self.walk_chain(q)
        return T_flange @ self.T_tool

    def joint_axes(self, q):
        T_flange, axes = self.walk_chain(q)
        return axes


# -----------------------------------------------------------------------------
# PART 5: compare two models (DH table vs URDF)

def compare_models(model_a, model_b, samples=200, seed=0):
    """Try many random joint angles and return the worst FK difference.

    Returns (max_position_error_m, max_rotation_error_deg).
    If both are ~0, the DH table and the URDF describe the same robot.
    """
    random_generator = np.random.default_rng(seed)
    worst_position = 0.0
    worst_rotation = 0.0
    for i in range(samples):
        q = random_generator.uniform(-math.pi, math.pi, model_a.n)
        position_error, rotation_error = pose_error_metrics(model_a.fk(q), model_b.fk(q))
        if position_error > worst_position:
            worst_position = position_error
        if rotation_error > worst_rotation:
            worst_rotation = rotation_error
    return worst_position, worst_rotation
