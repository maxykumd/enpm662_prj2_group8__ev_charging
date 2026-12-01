from glob import glob

from setuptools import setup

package_name = "ev_charging_control"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/config/robots", glob("config/robots/*.yaml")),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/worlds", glob("worlds/*.world")),
        ("share/" + package_name + "/rviz", glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="max",
    maintainer_email="todo@umd.edu",
    description="Kinematics, trajectories and docking FSM for the EV charging robot",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "docking_fsm = ev_charging_control.docking_fsm_node:main",
            "port_pose_sim = ev_charging_control.port_pose_sim_node:main",
            "tag_pose_bridge = ev_charging_control.tag_pose_bridge_node:main",
            "offline_check = ev_charging_control.offline_check:main",
            "report_figures = ev_charging_control.report_figures:main",
        ],
    },
)
