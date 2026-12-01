# =============================================================================
# trajectory.py
#
# Makes the motions the robot follows. No ROS here either.
#
#   joint_quintic()       move all joints from q0 to q1 smoothly
#                         (speed and acceleration are zero at both ends)
#   cartesian_line()      straight-line path of the plug tip (for insertion)
#                         with cubic timing (speed is zero at both ends)
#   cartesian_spline()    cubic spline through several Cartesian waypoints
#   poses_to_joints()     run IK at every point of a Cartesian path
#   retime_for_limits()   slow a path down if a joint would go too fast
#   smoothness_metrics()  peak joint speed and jerk, for the report
# =============================================================================

import math

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline

from .kinematics import make_T


class JointTrajectory:
    """A list of time-stamped joint positions and velocities.

        t[k]       time of sample k [s]
        q[k, j]    position of joint j at sample k [rad]
        qd[k, j]   velocity of joint j at sample k [rad/s]
    """

    def __init__(self, t, q, qd):
        self.t = np.array(t, dtype=float)
        self.q = np.array(q, dtype=float)
        self.qd = np.array(qd, dtype=float)

    @property
    def duration(self):
        """Total time of the trajectory [s]."""
        return float(self.t[-1])


def make_time_list(duration, dt):
    """Times 0, dt, 2*dt, ... up to and including 'duration'."""
    times = []
    t = 0.0
    while t < duration - 1e-9:
        times.append(t)
        t = t + dt
    times.append(duration)
    return np.array(times)


# -----------------------------------------------------------------------------
# Joint-space quintic move
# -----------------------------------------------------------------------------

def joint_quintic(q0, q1, duration, dt=0.02):
    """Quintic (5th order) polynomial move from q0 to q1.

    With tau = t / duration (goes from 0 to 1):
        s(tau)  = 10 tau^3 - 15 tau^4 + 6 tau^5       (position 0 -> 1)
        q(t)    = q0 + s * (q1 - q0)
    s has zero speed and zero acceleration at tau = 0 and tau = 1.
    """
    q0 = np.array(q0, dtype=float)
    q1 = np.array(q1, dtype=float)
    number_of_joints = len(q0)

    times = make_time_list(duration, dt)
    positions = np.zeros((len(times), number_of_joints))
    velocities = np.zeros((len(times), number_of_joints))

    for k in range(len(times)):
        tau = times[k] / duration
        s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
        s_dot = (30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4) / duration
        for j in range(number_of_joints):
            positions[k, j] = q0[j] + s * (q1[j] - q0[j])
            velocities[k, j] = s_dot * (q1[j] - q0[j])

    return JointTrajectory(times, positions, velocities)


def min_duration_quintic(q0, q1, vmax, min_time=1.0):
    """Shortest time for a quintic move that keeps every joint under vmax.

    The peak speed of the quintic profile is 1.875 * distance / duration,
    so duration >= 1.875 * distance / vmax for every joint.
    """
    duration = min_time
    for j in range(len(q0)):
        distance = abs(q1[j] - q0[j])
        needed = 1.875 * distance / vmax[j]
        if needed > duration:
            duration = needed
    return float(duration)


# -----------------------------------------------------------------------------
# Cartesian paths
# -----------------------------------------------------------------------------

def cartesian_spline(poses, times, dt=0.02):
    """Cubic spline through a list of 4x4 waypoint poses.

    poses : list of 4x4 matrices (waypoints)
    times : time at each waypoint, e.g. [0.0, 2.0, 4.0]

    Position uses a "clamped" cubic spline: speed is zero at the first and
    last waypoint. Orientation uses a rotation spline.
    Returns (list_of_times, list_of_4x4_poses).
    """
    times = np.array(times, dtype=float)
    number_of_waypoints = len(poses)

    # Collect the waypoint positions and rotations
    waypoint_positions = np.zeros((number_of_waypoints, 3))
    waypoint_rotations = np.zeros((number_of_waypoints, 3, 3))
    for i in range(number_of_waypoints):
        waypoint_positions[i, :] = poses[i][0:3, 3]
        waypoint_rotations[i, :, :] = poses[i][0:3, 0:3]

    sample_times = make_time_list(times[-1], dt)

    # Position: cubic spline with zero end velocities
    position_spline = CubicSpline(times, waypoint_positions, bc_type="clamped")
    sampled_positions = position_spline(sample_times)

    # Orientation
    rotations = Rotation.from_matrix(waypoint_rotations)
    sampled_rotations = []
    if number_of_waypoints == 2:
        # Two waypoints: turn from the first to the second orientation using
        # the same cubic timing s = 3 tau^2 - 2 tau^3 (zero speed at the ends).
        start_rotation = rotations[0]
        end_rotation = rotations[1]
        relative = (start_rotation.inv() * end_rotation).as_rotvec()
        for k in range(len(sample_times)):
            tau = (sample_times[k] - times[0]) / (times[-1] - times[0])
            s = 3 * tau ** 2 - 2 * tau ** 3
            R = start_rotation * Rotation.from_rotvec(s * relative)
            sampled_rotations.append(R.as_matrix())
    else:
        rotation_spline = RotationSpline(times, rotations)
        matrices = rotation_spline(sample_times).as_matrix()
        for k in range(len(sample_times)):
            sampled_rotations.append(matrices[k])

    # Put position and rotation together into 4x4 poses
    sampled_poses = []
    for k in range(len(sample_times)):
        T = make_T(sampled_rotations[k], sampled_positions[k])
        sampled_poses.append(T)

    return sample_times, sampled_poses


def cartesian_line(T_start, T_goal, duration, dt=0.02):
    """Straight line from T_start to T_goal (this is the linear insertion)."""
    return cartesian_spline([T_start, T_goal], [0.0, duration], dt)


def poses_to_joints(model, times, poses, q_seed, max_jump=0.2):
    """Run IK for every pose on a Cartesian path.

    The answer of each IK is used as the starting guess for the next one, so
    the joints change smoothly. If any IK fails, or a joint jumps more than
    'max_jump' radians between two samples (the arm "flipped" to another
    configuration), we return None.
    """
    q_previous = np.array(q_seed, dtype=float)
    joint_list = []

    for k in range(len(poses)):
        T = poses[k]
        q = model.ik_dls(T, q_previous, max_iters=100)
        if q is None:
            q = model.ik(T, q_previous)
        if q is None:
            return None

        if len(joint_list) > 0:
            biggest_jump = np.max(np.abs(q - q_previous))
            if biggest_jump > max_jump:
                return None

        joint_list.append(q)
        q_previous = q

    positions = np.array(joint_list)

    # Velocities by finite differences (numpy.gradient does central differences)
    if len(times) > 1:
        velocities = np.gradient(positions, times, axis=0)
    else:
        velocities = np.zeros(positions.shape)
    velocities[0, :] = 0.0    # start at rest
    velocities[-1, :] = 0.0   # end at rest

    return JointTrajectory(times, positions, velocities)


def retime_for_limits(trajectory, vmax, margin=0.9):
    """If any joint goes faster than margin * vmax, stretch the time so it does not."""
    worst_ratio = 0.0
    number_of_joints = trajectory.q.shape[1]
    for j in range(number_of_joints):
        peak_speed = np.max(np.abs(trajectory.qd[:, j]))
        ratio = peak_speed / (margin * vmax[j])
        if ratio > worst_ratio:
            worst_ratio = ratio

    if worst_ratio <= 1.0:
        return trajectory   # already slow enough

    new_times = trajectory.t * worst_ratio
    new_velocities = trajectory.qd / worst_ratio
    return JointTrajectory(new_times, trajectory.q.copy(), new_velocities)


def smoothness_metrics(trajectory):
    """Return (peak joint speed [rad/s], RMS jerk [rad/s^3]).

    Jerk = derivative of acceleration. Lower jerk = smoother motion.
    """
    if len(trajectory.t) < 4:
        return 0.0, 0.0
    peak_speed = float(np.max(np.abs(trajectory.qd)))
    acceleration = np.gradient(trajectory.qd, trajectory.t, axis=0)
    jerk = np.gradient(acceleration, trajectory.t, axis=0)
    rms_jerk = float(math.sqrt(np.mean(jerk ** 2)))
    return peak_speed, rms_jerk
