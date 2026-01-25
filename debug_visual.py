#!/usr/bin/env python3
"""Visual debugging script for body simulation.

Generates screenshots and diagnostic data for automated analysis.
"""
import numpy as np
import pyvista as pv
from pathlib import Path

from src.body import Body
from src.mattress import Mattress
from src.simulator import Simulator
from src.visualizer import Visualizer
from src.pressure import calculate_pressure
from src.presets import get_preset


def create_debug_output(name: str, body: Body, mattress: Mattress, sim: Simulator,
                        output_dir: Path, description: str = ""):
    """Generate debug screenshots and data for a simulation state."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Calculate pressure
    pressures = calculate_pressure(body.segments, mattress)

    # Setup plotter for off-screen rendering
    plotter = pv.Plotter(off_screen=True, window_size=[1200, 800])
    plotter.set_background('white', top='lightgray')

    # Build mattress surface mesh
    nx = mattress.cols + 1
    ny = mattress.rows + 1
    x = np.linspace(0, mattress.total_width, nx)
    y = np.linspace(0, mattress.total_depth, ny)
    xx, yy = np.meshgrid(x, y)

    heights = mattress.get_heights_as_array()
    max_physical = mattress.columns[0].max_physical_height

    zz = np.zeros((ny, nx))
    for r in range(ny):
        for c in range(nx):
            cells = []
            if r > 0 and c > 0:
                cells.append(heights[r-1, c-1])
            if r > 0 and c < mattress.cols:
                cells.append(heights[r-1, c])
            if r < mattress.rows and c > 0:
                cells.append(heights[r, c-1])
            if r < mattress.rows and c < mattress.cols:
                cells.append(heights[r, c])
            if cells:
                zz[r, c] = np.mean(cells) * max_physical

    mattress_mesh = pv.StructuredGrid(xx, yy, zz)
    mattress_mesh.point_data["height"] = zz.flatten()
    plotter.add_mesh(mattress_mesh, scalars="height", cmap="viridis",
                     opacity=0.9, show_scalar_bar=False, smooth_shading=True)

    # Add pressure overlay boxes
    col_width = mattress.total_width / mattress.cols
    col_depth = mattress.total_depth / mattress.rows
    z_level = heights.max() * max_physical + 0.015

    pressure_boxes = []
    for r in range(mattress.rows):
        for c in range(mattress.cols):
            p = pressures[r, c]
            if p > 0:
                x_min, x_max = c * col_width, (c + 1) * col_width
                y_min, y_max = r * col_depth, (r + 1) * col_depth
                box = pv.Box(bounds=[x_min, x_max, y_min, y_max, z_level, z_level + 0.005])
                box.cell_data["pressure"] = np.full(box.n_cells, p)
                pressure_boxes.append(box)

    if pressure_boxes:
        combined = pv.MultiBlock(pressure_boxes).combine()
        plotter.add_mesh(combined, scalars="pressure", cmap="YlOrRd",
                         opacity=0.9, show_scalar_bar=True,
                         scalar_bar_args={'title': 'Pressure (Pa)'})

    # Add body segments
    for segment in body.segments:
        w, d, h = segment.dimensions
        box = pv.Box(bounds=[-w/2, w/2, -d/2, d/2, -h/2, h/2])
        if hasattr(segment, 'rotation') and not np.allclose(segment.rotation, 0):
            R = segment.get_rotation_matrix()
            transform = np.eye(4)
            transform[:3, :3] = R
            box.transform(transform, inplace=True)
        box.translate(segment.position, inplace=True)
        plotter.add_mesh(box, color='#E8B89D', opacity=0.9, show_edges=True, edge_color='gray')

    # Add joint connection lines for debugging
    if body.skeleton:
        for joint in body.skeleton.joints:
            parent = body.skeleton.get_segment(joint.parent_segment)
            child = body.skeleton.get_segment(joint.child_segment)

            parent_R = parent.get_rotation_matrix()
            parent_anchor = parent.position + parent_R @ joint.parent_anchor

            child_R = child.get_rotation_matrix()
            child_anchor = child.position + child_R @ joint.child_anchor

            # Draw line between anchors (should be zero length if connected)
            line = pv.Line(parent_anchor, child_anchor)
            plotter.add_mesh(line, color='red', line_width=3)

            # Draw spheres at anchor points
            plotter.add_mesh(pv.Sphere(radius=0.01, center=parent_anchor), color='blue')
            plotter.add_mesh(pv.Sphere(radius=0.01, center=child_anchor), color='green')

    # Scene center and bounds
    cx = mattress.total_width / 2   # ~0.4
    cy = mattress.total_depth / 2   # ~0.8

    # View 1: Top-down (XY plane, looking down Z)
    plotter.view_xy()
    plotter.camera.zoom(0.8)
    screenshot_path = output_dir / f"{name}_top.png"
    plotter.screenshot(str(screenshot_path))

    # View 2: Side view from right (YZ plane, looking along X)
    plotter.view_yz()
    plotter.camera.zoom(0.8)
    screenshot_path = output_dir / f"{name}_side_yz.png"
    plotter.screenshot(str(screenshot_path))

    # View 3: Front view (XZ plane, looking along Y from head end)
    plotter.view_xz()
    plotter.camera.zoom(0.8)
    screenshot_path = output_dir / f"{name}_front_xz.png"
    plotter.screenshot(str(screenshot_path))

    # View 4: Isometric
    plotter.view_isometric()
    plotter.camera.zoom(0.8)
    screenshot_path = output_dir / f"{name}_iso.png"
    plotter.screenshot(str(screenshot_path))

    plotter.close()

    # Generate diagnostic text report
    report_path = output_dir / f"{name}_report.txt"
    with open(report_path, 'w') as f:
        f.write(f"=== Debug Report: {name} ===\n")
        f.write(f"Description: {description}\n\n")

        f.write("--- Segment Positions ---\n")
        f.write(f"{'Segment':<20} {'Center Z':>10} {'Bottom Z':>10} {'Pitch°':>10} {'On Mat?':>10}\n")
        f.write("-" * 65 + "\n")

        for seg in sorted(body.segments, key=lambda s: s.position[1]):
            bottom_z = seg.get_bottom_z()
            support_z = sim._get_support_height(seg)
            pitch = np.degrees(seg.rotation[0])
            gap = bottom_z - support_z
            status = "YES" if abs(gap) < 0.02 else "FLOAT" if gap > 0 else "SUNK"
            f.write(f"{seg.name:<20} {seg.position[2]:>10.4f} {bottom_z:>10.4f} {pitch:>10.1f} {status:>10}\n")

        f.write("\n--- Joint Connectivity ---\n")
        if body.skeleton:
            for joint in body.skeleton.joints:
                parent = body.skeleton.get_segment(joint.parent_segment)
                child = body.skeleton.get_segment(joint.child_segment)

                parent_R = parent.get_rotation_matrix()
                parent_anchor = parent.position + parent_R @ joint.parent_anchor

                child_R = child.get_rotation_matrix()
                child_anchor = child.position + child_R @ joint.child_anchor

                gap = np.linalg.norm(parent_anchor - child_anchor)
                status = "OK" if gap < 0.01 else f"GAP={gap*100:.1f}cm"
                f.write(f"{joint.name:<20} {status}\n")

        f.write("\n--- Pressure Statistics ---\n")
        f.write(f"Max pressure: {pressures.max():.1f} Pa\n")
        f.write(f"Mean pressure (non-zero): {pressures[pressures > 0].mean():.1f} Pa\n")
        f.write(f"Cells with pressure: {np.sum(pressures > 0)} / {pressures.size}\n")
        f.write(f"Pressure coverage: {100 * np.sum(pressures > 0) / pressures.size:.1f}%\n")

    print(f"Generated: {output_dir}/{name}_*.png and {name}_report.txt")
    return report_path


def run_debug_suite():
    """Run full debug suite with multiple configurations."""
    output_dir = Path("debug_output")

    print("=" * 60)
    print("Body Simulation Visual Debug Suite")
    print("=" * 60)

    # Test 1: Flat mattress
    print("\n[1/4] Testing flat mattress...")
    mattress = Mattress(rows=32, cols=16, column_width=0.05, column_depth=0.05)
    body = Body()
    sim = Simulator(body, mattress, articulation_enabled=True)
    sim.settle(max_iterations=200)
    create_debug_output("01_flat", body, mattress, sim, output_dir,
                        "Flat mattress - body should lie flat")

    # Test 2: Body contour preset
    print("\n[2/4] Testing body contour preset...")
    mattress = Mattress(rows=32, cols=16, column_width=0.05, column_depth=0.05)
    get_preset('body_contour')(mattress)
    body = Body()
    sim = Simulator(body, mattress, articulation_enabled=True)
    sim.settle(max_iterations=200)
    create_debug_output("02_contour", body, mattress, sim, output_dir,
                        "Body contour preset - body should conform to surface")

    # Test 3: Wave pattern
    print("\n[3/4] Testing wave pattern...")
    mattress = Mattress(rows=32, cols=16, column_width=0.05, column_depth=0.05)
    heights = np.zeros((32, 16))
    for r in range(32):
        heights[r, :] = 0.075 + 0.03 * np.sin(r / 8 * np.pi)
    mattress.set_heights_from_array(heights)
    body = Body()
    sim = Simulator(body, mattress, articulation_enabled=True)
    sim.settle(max_iterations=200)
    create_debug_output("03_wave", body, mattress, sim, output_dir,
                        "Wave pattern - body should curve to follow waves")

    # Test 4: Steep ramp (legs elevated) - shows articulation clearly
    print("\n[4/5] Testing steep ramp (legs elevated)...")
    mattress = Mattress(rows=32, cols=16, column_width=0.05, column_depth=0.05)
    heights = np.zeros((32, 16))
    for r in range(32):
        if r < 14:  # Upper body flat
            heights[r, :] = 0.5
        else:  # Legs ramp up
            heights[r, :] = 0.5 + (r - 14) * 0.025
    mattress.set_heights_from_array(heights)
    body = Body()
    sim = Simulator(body, mattress, articulation_enabled=True)
    sim.settle(max_iterations=300)
    create_debug_output("04_ramp", body, mattress, sim, output_dir,
                        "Steep ramp - legs should rotate to follow incline")

    # Test 5: No articulation (independent segments)
    print("\n[5/5] Testing without articulation...")
    mattress = Mattress(rows=32, cols=16, column_width=0.05, column_depth=0.05)
    body = Body()
    sim = Simulator(body, mattress, articulation_enabled=False)
    sim.settle(max_iterations=200)
    create_debug_output("05_no_articulation", body, mattress, sim, output_dir,
                        "No articulation - segments settle independently")

    print("\n" + "=" * 60)
    print(f"Debug output saved to: {output_dir.absolute()}")
    print("=" * 60)

    # Print summary of all reports
    print("\n=== SUMMARY ===\n")
    for report_file in sorted(output_dir.glob("*_report.txt")):
        print(f"--- {report_file.name} ---")
        with open(report_file) as f:
            print(f.read())
        print()


if __name__ == "__main__":
    run_debug_suite()
