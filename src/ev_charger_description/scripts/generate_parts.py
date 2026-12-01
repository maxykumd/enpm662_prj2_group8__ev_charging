import os
from build123d import (
    BuildPart, Box, Cylinder, Align, Axis, Locations, Mode,
    chamfer, export_step, export_stl, scale
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STL_DIR = os.path.join(BASE_DIR, "meshes", "stl")
STEP_DIR = os.path.join(BASE_DIR, "meshes", "step")
os.makedirs(STL_DIR, exist_ok=True)
os.makedirs(STEP_DIR, exist_ok=True)

def save_part(part, name):
    export_step(part, os.path.join(STEP_DIR, f"{name}.step"))
    part_m = scale(part, 0.001)
    export_stl(part_m, os.path.join(STL_DIR, f"{name}.stl"))
    print(f"Exported {name}.step (mm) and {name}.stl (m)")

with BuildPart() as pedestal:
    Box(300, 300, 20, align=(Align.CENTER, Align.CENTER, Align.MIN))
    with Locations((0, 0, 20)):
        Cylinder(80, 600, align=(Align.CENTER, Align.CENTER, Align.MIN))
    with Locations((0, 0, 620)):
        Cylinder(90, 20, align=(Align.CENTER, Align.CENTER, Align.MIN))
save_part(pedestal.part, "pedestal")

with BuildPart() as ev_plug:
    Cylinder(37.5, 15, align=(Align.CENTER, Align.CENTER, Align.MIN))
    with Locations((0, 0, 15)):
        Cylinder(22.5, 65, align=(Align.CENTER, Align.CENTER, Align.MIN))
    with Locations((0, 0, 80)):
        Cylinder(17.0, 60, align=(Align.CENTER, Align.CENTER, Align.MIN))
    top_edges = ev_plug.faces().sort_by(Axis.Z)[-1].edges()
    chamfer(top_edges, length=3.0)
save_part(ev_plug.part, "ev_plug")

with BuildPart() as camera_bracket:
    Cylinder(40, 10, align=(Align.CENTER, Align.CENTER, Align.MIN))
    with Locations((0, 45, 0)):
        Box(40, 90, 10, align=(Align.CENTER, Align.CENTER, Align.MIN))
    with Locations((0, 90, 0)):
        Box(50, 10, 45, align=(Align.CENTER, Align.CENTER, Align.MIN))
save_part(camera_bracket.part, "camera_bracket")

with BuildPart() as vehicle_panel:
    Box(80, 500, 400, align=(Align.MIN, Align.CENTER, Align.CENTER))
    with Locations((0, 0, 0)):
        Cylinder(
            20.0, 65.0,
            rotation=(0, 90, 0),
            align=(Align.CENTER, Align.CENTER, Align.MIN),
            mode=Mode.SUBTRACT,
        )
    with Locations((-2, 130, 0)):
        Box(2, 104, 104, align=(Align.MIN, Align.CENTER, Align.CENTER))
save_part(vehicle_panel.part, "vehicle_panel")
