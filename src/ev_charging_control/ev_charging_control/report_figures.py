# =============================================================================
# report_figures.py
#
# Makes the tables and plots used in the report. It does two jobs:
#
#   1. OFFLINE plots (no ROS, no Gazebo needed). For every preset it plans the
#      same docking move as offline_check and plots:
#         <preset>_joints.png   joint angles over time
#         <preset>_speeds.png   joint speeds over time, with the 180 deg/s limit
#         <preset>_path.png     the plug tip path in 3D (approach + straight insert)
#      and, once for the whole robot:
#         workspace.png         where the plug tip can reach (side and top view),
#                               with the three port positions marked
#         singularity.png       manipulability and Jacobian condition number
#                               along each insertion (how close to a singularity)
#         ik_example.txt        a worked IK example for the sedan port: the
#                               target pose, all analytic IK solutions and the
#                               one the planner picks
#
#   2. GAZEBO results (only if the results CSV exists). The docking FSM adds
#      one row per trial to ~/ev_docking_results.csv. This script reads it and
#      writes:
#         summary.csv / summary.md  one line per preset: trials, success rate,
#                                   mean and worst error, mean time
#         position_error.png        error of every trial, with the 5 mm line
#         rotation_error.png        error of every trial, with the 1 deg line
#
# Run it:
#   ros2 run ev_charging_control report_figures
#   ros2 run ev_charging_control report_figures --csv ~/ev_docking_results.csv --out ~/ev_report_figures
#   (without ROS: python3 -m ev_charging_control.report_figures ...)
# =============================================================================

import argparse
import csv
import math
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")          # draw straight to PNG files, no window needed
import matplotlib.pyplot as plt

from .kinematics import pose_error_metrics
from .model_factory import build_model
from .offline_check import DH_BASE_YAW_DEG, PLUG_LENGTH, VMAX, find_robot_profile, home_from_profile
from .presets import load_presets, port_in_base
from .task_frames import insertion_targets
from .trajectory import cartesian_line, joint_quintic, min_duration_quintic, poses_to_joints, retime_for_limits

JOINT_LABELS = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
POSITION_TOLERANCE_MM = 5.0
ROTATION_TOLERANCE_DEG = 1.0


# -----------------------------------------------------------------------------
# Part 1: offline plots
# -----------------------------------------------------------------------------

def plan_one_preset(model, cfg, name, home_q, standoff=0.10, depth=0.05, t_insert=4.0):
    """Plan home -> pre-insert -> insert, the same steps as offline_check.

    Returns (approach trajectory, insertion trajectory, pre-insert pose,
    insert pose), or None if a pose cannot be reached.
    """
    T_port = port_in_base(cfg, name)
    T_pre, T_ins = insertion_targets(T_port, standoff, depth)

    q_pre = model.ik(T_pre, home_q)
    if q_pre is None:
        return None
    approach_time = min_duration_quintic(home_q, q_pre, VMAX, 3.0)
    approach = joint_quintic(home_q, q_pre, approach_time)

    times, poses = cartesian_line(model.fk(q_pre), T_ins, t_insert)
    insertion = poses_to_joints(model, times, poses, q_pre)
    if insertion is None:
        return None
    insertion = retime_for_limits(insertion, VMAX)
    return approach, insertion, T_pre, T_ins


def join_in_time(approach, insertion):
    """Put the insertion right after the approach on one time axis."""
    t_all = []
    q_all = []
    qd_all = []
    for k in range(len(approach.t)):
        t_all.append(approach.t[k])
        q_all.append(approach.q[k])
        qd_all.append(approach.qd[k])
    offset = approach.t[-1]
    for k in range(len(insertion.t)):
        t_all.append(offset + insertion.t[k])
        q_all.append(insertion.q[k])
        qd_all.append(insertion.qd[k])
    return np.array(t_all), np.array(q_all), np.array(qd_all), offset


def plot_offline(model, cfg, home_q, out_folder):
    """Make the three offline plots for every preset."""
    made = []
    for name in cfg["presets"]:
        plan = plan_one_preset(model, cfg, name, home_q)
        if plan is None:
            print("[skip] " + name + ": pose unreachable, no plots")
            continue
        approach, insertion, T_pre, T_ins = plan
        t, q, qd, insert_start = join_in_time(approach, insertion)

        # --- Joint angles ---
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for j in range(6):
            ax.plot(t, np.degrees(q[:, j]), label=JOINT_LABELS[j])
        ax.axvline(insert_start, color="gray", linestyle="--", linewidth=1)
        ax.text(insert_start, ax.get_ylim()[1], " insert starts", va="top", color="gray")
        ax.set_xlabel("time [s]")
        ax.set_ylabel("joint angle [deg]")
        ax.set_title("Joint angles, preset " + name)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=3)
        path = os.path.join(out_folder, name + "_joints.png")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        made.append(path)

        # --- Joint speeds ---
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for j in range(6):
            ax.plot(t, np.degrees(qd[:, j]), label=JOINT_LABELS[j])
        limit_deg = np.degrees(VMAX[0])
        ax.axhline(limit_deg, color="red", linestyle=":", linewidth=1, label="limit 180 deg/s")
        ax.axhline(-limit_deg, color="red", linestyle=":", linewidth=1)
        ax.axvline(insert_start, color="gray", linestyle="--", linewidth=1)
        ax.set_xlabel("time [s]")
        ax.set_ylabel("joint speed [deg/s]")
        ax.set_title("Joint speeds, preset " + name)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=3)
        path = os.path.join(out_folder, name + "_speeds.png")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        made.append(path)

        # --- Plug tip path in 3D ---
        tip_points = []
        for k in range(len(q)):
            tip_points.append(model.fk(q[k])[0:3, 3])
        tip_points = np.array(tip_points)
        n_approach = len(approach.t)
        fig = plt.figure(figsize=(6.5, 5.5))
        ax = fig.add_subplot(projection="3d")
        ax.plot(tip_points[:n_approach, 0], tip_points[:n_approach, 1], tip_points[:n_approach, 2],
                label="approach (joint quintic)")
        ax.plot(tip_points[n_approach:, 0], tip_points[n_approach:, 1], tip_points[n_approach:, 2],
                linewidth=3, label="insertion (straight line)")
        ax.scatter([T_pre[0, 3]], [T_pre[1, 3]], [T_pre[2, 3]], marker="o", label="pre-insert")
        ax.scatter([T_ins[0, 3]], [T_ins[1, 3]], [T_ins[2, 3]], marker="x", label="inserted")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z [m]")
        ax.set_title("Plug tip path, preset " + name)
        ax.legend(fontsize=8)
        path = os.path.join(out_folder, name + "_path.png")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        made.append(path)
    return made


# -----------------------------------------------------------------------------
# Part 1b: workspace, singularities and a worked IK example
# -----------------------------------------------------------------------------

def plot_workspace(model, cfg, out_folder, samples=6000):
    """Scatter of plug tip positions for random joint angles, in the world frame."""
    base_height = float(cfg["pedestal_height"])
    random_generator = np.random.default_rng(0)
    xs = []
    ys = []
    zs = []
    for k in range(samples):
        q = random_generator.uniform(-np.pi, np.pi, 6)
        tip = model.fk(q)[0:3, 3]
        xs.append(tip[0])
        ys.append(tip[1])
        zs.append(tip[2] + base_height)     # base_link -> world is a z shift

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].scatter(xs, zs, s=1, alpha=0.25, label="reachable plug tip")
    axes[1].scatter(xs, ys, s=1, alpha=0.25, label="reachable plug tip")
    # Different marker sizes, so ports at the same spot (sedan and angled)
    # still show one inside the other.
    marker_sizes = [260, 140, 50]
    count = 0
    for name in cfg["presets"]:
        port = cfg["presets"][name]["port_xyz"]
        size = marker_sizes[count % len(marker_sizes)]
        count = count + 1
        axes[0].scatter([port[0]], [port[2]], marker="o", s=size, edgecolors="black", label="port: " + name)
        axes[1].scatter([port[0]], [port[1]], marker="o", s=size, edgecolors="black", label="port: " + name)
    axes[0].axhline(base_height, color="gray", linestyle="--", linewidth=1)
    axes[0].text(axes[0].get_xlim()[0], base_height, " base_link height", va="bottom", color="gray")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("z [m] (world)")
    axes[0].set_title("Side view")
    axes[1].set_xlabel("x [m]")
    axes[1].set_ylabel("y [m]")
    axes[1].set_title("Top view")
    for ax in axes:
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
    axes[1].legend(fontsize=7, loc="upper right")
    fig.suptitle("Plug tip workspace (" + str(samples) + " random joint vectors)")
    path = os.path.join(out_folder, "workspace.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def manipulability(model, q):
    """(Yoshikawa manipulability, condition number, smallest singular value) of J(q).

    Manipulability sqrt(det(J J^T)) and the smallest singular value go to
    zero at a singularity; the condition number goes to infinity.
    """
    J = model.jacobian(q)
    singular_values = np.linalg.svd(J, compute_uv=False)
    w = float(np.sqrt(abs(np.linalg.det(J @ J.T))))
    condition = float(singular_values[0] / singular_values[-1])
    return w, condition, float(singular_values[-1])


def plot_singularity(model, cfg, home_q, out_folder):
    """Manipulability and condition number along every insertion line."""
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    for name in cfg["presets"]:
        plan = plan_one_preset(model, cfg, name, home_q)
        if plan is None:
            continue
        insertion = plan[1]
        w_list = []
        condition_list = []
        for k in range(len(insertion.t)):
            w, condition, smallest = manipulability(model, insertion.q[k])
            w_list.append(w)
            condition_list.append(condition)
        axes[0].plot(insertion.t, w_list, label=name)
        axes[1].plot(insertion.t, condition_list, label=name)
    axes[0].set_ylabel("manipulability")
    axes[0].set_title("Distance from singularity during the insertion")
    axes[1].set_ylabel("Jacobian condition number")
    axes[1].set_xlabel("time since insertion start [s]")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    path = os.path.join(out_folder, "singularity.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def format_matrix(T):
    """4x4 matrix as text, 4 decimals."""
    lines = []
    for row in range(4):
        cells = []
        for col in range(4):
            cells.append("%9.4f" % T[row, col])
        lines.append("    [" + " ".join(cells) + " ]")
    return "\n".join(lines)


def write_ik_example(model, cfg, home_q, out_folder, preset="sedan"):
    """Worked IK example for one preset, saved as ik_example.txt."""
    T_port = port_in_base(cfg, preset)
    T_pre, T_ins = insertion_targets(T_port, 0.10, 0.05)
    text = "Worked IK example, preset " + preset + "\n"
    text = text + "All poses are in base_link (0.64 m above the floor).\n\n"
    text = text + "Port pose T_base_port:\n" + format_matrix(T_port) + "\n\n"
    text = text + "Insert target for the plug tip T_base_tcp (port z flipped, 0.05 m deep):\n"
    text = text + format_matrix(T_ins) + "\n\n"

    solutions = model.ik_analytic(T_ins)
    text = text + "Analytic IK: " + str(len(solutions)) + " solutions (shoulder L/R x elbow up/down x wrist flip)\n"
    for k in range(len(solutions)):
        q = solutions[k]
        position_error, rotation_error = pose_error_metrics(model.fk(q), T_ins)
        w, condition, smallest = manipulability(model, q)
        degrees = []
        for j in range(6):
            degrees.append("%7.2f" % math.degrees(q[j]))
        text = text + "  %d: q [deg] = [%s]  FK error %.2e mm, %.2e deg, manipulability %.4f\n" % (
            k + 1, ", ".join(degrees), position_error * 1000.0, rotation_error, w)

    q_pre = model.ik(T_pre, home_q)
    q_ins = model.ik(T_ins, q_pre)
    text = text + "\nThe planner keeps the solution closest to the pre-insert pose (no branch jump):\n"
    degrees = []
    for j in range(6):
        degrees.append("%7.2f" % math.degrees(q_ins[j]))
    text = text + "  q_insert [deg] = [" + ", ".join(degrees) + "]\n"
    position_error, rotation_error = pose_error_metrics(model.fk(q_ins), T_ins)
    text = text + "  check FK(q_insert) vs target: %.2e mm, %.2e deg\n" % (position_error * 1000.0, rotation_error)
    text = text + ("\nUR5 singularities to watch: wrist (theta5 = 0), elbow (theta3 = 0, arm\n"
                   "straight), shoulder (wrist centre on the joint 1 axis).\n")
    text = text + "  at q_insert: |sin(theta5)| = %.3f, |sin(theta3)| = %.3f\n" % (
        abs(math.sin(q_ins[4])), abs(math.sin(q_ins[2])))

    path = os.path.join(out_folder, "ik_example.txt")
    f = open(path, "w", encoding="utf-8")
    f.write(text)
    f.close()
    print(text)
    return path


# -----------------------------------------------------------------------------
# Part 2: Gazebo results from the CSV
# -----------------------------------------------------------------------------

def read_float(row, column):
    """Number from a CSV cell, or None if the cell is empty."""
    if column not in row:
        return None
    text = row[column]
    if text is None or text == "":
        return None
    return float(text)


def read_results(csv_path):
    """Read the FSM results CSV. Returns {scenario: [row, row, ...]} in file order."""
    by_scenario = {}
    f = open(csv_path, newline="", encoding="utf-8")
    reader = csv.DictReader(f)
    for row in reader:
        scenario = row["scenario"]
        if scenario not in by_scenario:
            by_scenario[scenario] = []
        by_scenario[scenario].append(row)
    f.close()
    return by_scenario


def final_errors(row):
    """(position mm, rotation deg) for one trial.

    Uses the error against the TRUE port when it was recorded (this includes
    the camera error), otherwise the error against the commanded pose.
    """
    position = read_float(row, "true_pos_err_mm")
    rotation = read_float(row, "true_rot_err_deg")
    if position is None:
        position = read_float(row, "pos_err_mm")
    if rotation is None:
        rotation = read_float(row, "rot_err_deg")
    return position, rotation


def summarize(by_scenario, out_folder):
    """Write summary.csv and summary.md, print the table, return the rows."""
    summary_rows = []
    for scenario in by_scenario:
        rows = by_scenario[scenario]
        positions = []
        rotations = []
        times = []
        successes = 0
        for row in rows:
            position, rotation = final_errors(row)
            positions.append(position)
            rotations.append(rotation)
            exec_time = read_float(row, "exec_time_s")
            if exec_time is not None:
                times.append(exec_time)
            if row["success"] == "True":
                successes = successes + 1
        line = {}
        line["scenario"] = scenario
        line["trials"] = len(rows)
        line["success_rate_pct"] = round(100.0 * successes / len(rows), 1)
        line["mean_pos_err_mm"] = round(float(np.mean(positions)), 3)
        line["max_pos_err_mm"] = round(float(np.max(positions)), 3)
        line["mean_rot_err_deg"] = round(float(np.mean(rotations)), 4)
        line["max_rot_err_deg"] = round(float(np.max(rotations)), 4)
        if len(times) > 0:
            line["mean_exec_time_s"] = round(float(np.mean(times)), 2)
        else:
            line["mean_exec_time_s"] = ""
        summary_rows.append(line)

    columns = ["scenario", "trials", "success_rate_pct", "mean_pos_err_mm", "max_pos_err_mm",
               "mean_rot_err_deg", "max_rot_err_deg", "mean_exec_time_s"]

    # summary.csv (for a spreadsheet)
    f = open(os.path.join(out_folder, "summary.csv"), "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    for line in summary_rows:
        writer.writerow(line)
    f.close()

    # summary.md (a Markdown table for the report)
    text = "| " + " | ".join(columns) + " |\n"
    text = text + "|" + "---|" * len(columns) + "\n"
    for line in summary_rows:
        cells = []
        for column in columns:
            cells.append(str(line[column]))
        text = text + "| " + " | ".join(cells) + " |\n"
    f = open(os.path.join(out_folder, "summary.md"), "w", encoding="utf-8")
    f.write(text)
    f.close()
    print(text)
    return summary_rows


def plot_errors(by_scenario, out_folder):
    """One point per trial, one colour per preset, with the tolerance line."""
    made = []
    for which in ["position", "rotation"]:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for scenario in by_scenario:
            trial_numbers = []
            values = []
            for row in by_scenario[scenario]:
                position, rotation = final_errors(row)
                trial_numbers.append(int(row["trial"]))
                if which == "position":
                    values.append(position)
                else:
                    values.append(rotation)
            ax.plot(trial_numbers, values, marker="o", label=scenario)
        if which == "position":
            ax.axhline(POSITION_TOLERANCE_MM, color="red", linestyle=":", label="tolerance 5 mm")
            ax.set_ylabel("final position error [mm]")
            file_name = "position_error.png"
        else:
            ax.axhline(ROTATION_TOLERANCE_DEG, color="red", linestyle=":", label="tolerance 1 deg")
            ax.set_ylabel("final rotation error [deg]")
            file_name = "rotation_error.png"
        ax.set_xlabel("trial")
        ax.set_title("Final " + which + " error per trial (Gazebo)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        path = os.path.join(out_folder, file_name)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        made.append(path)
    return made


# -----------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="Tables and plots for the report")
    parser.add_argument("--robot", default="ur5", help="robot profile: ur5, ur3")
    parser.add_argument("--csv", default="~/ev_docking_results.csv", help="results CSV from the docking FSM")
    parser.add_argument("--out", default="~/ev_report_figures", help="folder for the PNG and table files")
    args = parser.parse_args(argv)

    out_folder = os.path.expanduser(args.out)
    if not os.path.isdir(out_folder):
        os.makedirs(out_folder)

    # Part 1: offline plots with the DH model (same as offline_check)
    profile_file = find_robot_profile(args.robot)
    cfg = load_presets(profile_file)
    model = build_model("dh", tcp_xyz=(0.0, 0.0, PLUG_LENGTH), dh_base_yaw_deg=DH_BASE_YAW_DEG,
                        ur_type=cfg["ur_type"])
    T_home, home_seed = home_from_profile(cfg)
    home_q = model.ik(T_home, home_seed)
    if home_q is None:
        print("Home pose unreachable; change 'home' in " + profile_file)
        return 1
    made = plot_offline(model, cfg, home_q, out_folder)
    made.append(plot_workspace(model, cfg, out_folder))
    made.append(plot_singularity(model, cfg, home_q, out_folder))
    made.append(write_ik_example(model, cfg, home_q, out_folder))

    # Part 2: Gazebo results, if there are any yet
    csv_path = os.path.expanduser(args.csv)
    if os.path.exists(csv_path):
        by_scenario = read_results(csv_path)
        summarize(by_scenario, out_folder)
        made = made + plot_errors(by_scenario, out_folder)
        made.append(os.path.join(out_folder, "summary.csv"))
        made.append(os.path.join(out_folder, "summary.md"))
    else:
        print("No results CSV at " + csv_path + " yet (run the Gazebo trials first). "
              "Made the offline plots only.")

    print("Wrote:")
    for path in made:
        print("  " + path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
