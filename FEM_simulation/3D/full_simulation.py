from __future__ import annotations

from pathlib import Path

import numpy as np

from g_code_translation import GCodeTranslation, ProcessStep, ToolpathSegment
from mesh_generator import MeshGenerator
from mes_classes_3D import Element, ElemUniv, FACE_NODES, GlobalData, Grid, obliczeniaWKroku
from simulation_history import SimulationHistory

_BASE_DIR = Path(__file__).resolve().parent
_SETTINGS_FILE = "simulation_settings.txt"
_SETTINGS_PATH = _BASE_DIR / _SETTINGS_FILE
_GCODE_FILE = "test_square_prusa.gcode"
_GCODE_PATH = _BASE_DIR / _GCODE_FILE
_HISTORY_PATH = _BASE_DIR / "results" / "simulation_history.npz"

_MIN_THERMAL_DT_S = 1e-6

# filled by read_settings (process params not on GlobalData)
_T_EXTRUDE = 210.0
_T_BED = 60.0


def read_settings(grid: Grid, glob: GlobalData, settings_path: Path | None = None) -> None:
    """
    Load mesh geometry + material + process params from simulation_settings.txt.
    Material is written in SI (W/m·K, W/m²·K, kg/m³) and converted to mm units.
    """
    global _T_EXTRUDE, _T_BED
    path = settings_path or _SETTINGS_PATH
    npc = glob.npc

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            key, raw = parts[0].upper(), parts[1]
            if key == "INTEGRATION_POINTS":
                npc = int(raw)
            elif key == "SIMULATION_TIME":
                glob.simulationTime = float(raw)
            elif key == "SIMULATION_TIME_STEP":
                glob.simulationTimeStep = float(raw)
            elif key == "CONDUCTIVITY":
                glob.conductivity = float(raw)
            elif key == "ALPHA":
                glob.alpha = float(raw)
            elif key == "AMBIENT_TEMPERATURE":
                glob.Tot = float(raw)
            elif key == "EXTRUDE_TEMPERATURE":
                _T_EXTRUDE = float(raw)
            elif key == "DENSITY":
                glob.density = float(raw)
            elif key == "SPECIFIC_HEAT":
                glob.specificHeat = float(raw)
            elif key == "XWIDTH":
                grid.width_x = float(raw)
            elif key == "YWIDTH":
                grid.width_y = float(raw)
            elif key == "ZWIDTH":
                grid.width_z = float(raw)
            elif key == "FULLX":
                grid.full_width_x = float(raw)
            elif key == "FULLY":
                grid.full_width_y = float(raw)
            elif key == "FULLZ":
                grid.full_width_z = float(raw)
            elif key == "BED_TEMPERATURE":
                _T_BED = float(raw)

    if grid.width_x > 0 and grid.full_width_x > 0:
        grid.nx = int(grid.full_width_x / grid.width_x) + 1
    if grid.width_y > 0 and grid.full_width_y > 0:
        grid.ny = int(grid.full_width_y / grid.width_y) + 1
    if grid.width_z > 0 and grid.full_width_z > 0:
        grid.nz = int(grid.full_width_z / grid.width_z) + 1

    # SI -> mm: k/1000, alpha/1e6, rho/1e9; c unchanged
    glob.conductivity /= 1000.0
    glob.alpha /= 1e6
    glob.density /= 1e9

    if npc != glob.npc:
        glob.npc = npc
        glob.elemUniv = ElemUniv(glob.npc)
    if glob.simulationTimeStep <= 0.0:
        glob.simulationTimeStep = 2.0


def _allocate_global(glob: GlobalData, grid: Grid) -> None:
    glob.nNode = grid.nNode
    glob.nElem = grid.nElem
    glob.MatrixH = np.zeros((grid.nNode, grid.nNode))
    glob.MatrixC = np.zeros((grid.nNode, grid.nNode))
    glob.P = np.zeros(grid.nNode)
    grid.attach_glob(glob)


def reset_matrices(glob: GlobalData, grid: Grid) -> None:
    glob.MatrixH[:, :] = 0.0
    glob.MatrixC[:, :] = 0.0
    glob.P[:] = 0.0
    for elem in grid.elems:
        if not elem.is_active():
            continue
        elem.H[:, :] = 0.0
        elem.C[:, :] = 0.0
        elem.P[:] = 0.0


def freeze_inactive_dofs(A, b, t0, grid: Grid) -> None:
    active_nodes = set()
    for elem in grid.elems:
        if elem.is_active():
            active_nodes.update(elem.ID)

    for i in range(A.shape[0]):
        if (i + 1) not in active_nodes:
            A[i, :] = 0.0
            A[i, i] = 1.0
            b[i] = t0[i]


def apply_extrusion_temperature(elem: Element, t0: np.ndarray, T_new: float) -> None:
    for nid in elem.ID:
        t0[nid - 1] = T_new


def tip_to_mesh_xyz(x: float, y: float, z: float, grid: Grid) -> tuple[float, float, float]:
    z_hit = max(0.0, z - 0.5 * grid.width_z)
    return x, y, z_hit


def elements_along_segment(grid: Grid, seg: ToolpathSegment) -> list[Element]:
    x0, y0, z0 = tip_to_mesh_xyz(seg.x0, seg.y0, seg.z0, grid)
    x1, y1, z1 = tip_to_mesh_xyz(seg.x1, seg.y1, seg.z1, grid)
    return grid.find_elements_along_segment(x0, y0, z0, x1, y1, z1)


def activate_from_step(grid: Grid, step: ProcessStep, t0: np.ndarray) -> tuple[list[Element], list[Element]]:
    seen: set[int] = set()
    touched: list[Element] = []
    newly: list[Element] = []
    for seg in step.segments:
        for elem in elements_along_segment(grid, seg):
            if elem.i not in seen:
                seen.add(elem.i)
                touched.append(elem)
            if elem.is_active():
                continue
            elem.activate()
            apply_extrusion_temperature(elem, t0, seg.T_extrude)
            newly.append(elem)
    return touched, newly

def apply_Dirichlet_boundary_conditions(A: np.ndarray, b: np.ndarray, grid: Grid, t0: np.ndarray, T_bed: float) -> None:
    for elem in grid.elems:
        if elem.ez == 0 and elem.is_active():
            for nid in elem.ID[:4]:
                t0[nid - 1] = T_bed
                A[nid - 1, :] = 0.0
                A[nid - 1, nid - 1] = 1.0
                b[nid - 1] = t0[nid - 1]


def thermal_step(glob: GlobalData, grid: Grid, t0: np.ndarray, dt: float) -> np.ndarray:
    reset_matrices(glob, grid)
    obliczeniaWKroku(glob, grid)
    A = glob.MatrixH + glob.MatrixC / dt
    b = (glob.MatrixC / dt) @ t0 + glob.P
    freeze_inactive_dofs(A, b, t0, grid)
    apply_Dirichlet_boundary_conditions(A, b, grid, t0, _T_BED)
    return np.linalg.solve(A, b)


def full_simulation(
    gcode_file: str | Path | None = None,
    settings_path: Path | None = None,
    history_path: Path | None = _HISTORY_PATH,
):
    gcode_path = Path(gcode_file) if gcode_file else _GCODE_PATH

    grid = Grid()
    glob = GlobalData(2)
    read_settings(grid, glob, settings_path=settings_path)

    MeshGenerator(grid)

    _allocate_global(glob, grid)
    t_ambient = glob.Tot
    t0 = np.full(grid.nNode, t_ambient)
    dt_target = glob.simulationTimeStep
    t_max = glob.simulationTime

    gct = GCodeTranslation(gcode_path, initial_hotend_temp=_T_EXTRUDE)
    print(gct.summary())
    if not gct.extrusion_segments():
        raise ValueError(f"No extrusion moves in {gcode_path}")

    steps = list(gct.iter_process_steps(dt_target))
    n_ext = sum(1 for s in steps if s.extruding)
    n_trv = sum(1 for s in steps if not s.extruding)
    print(
        f"Process steps: {len(steps)} ({n_ext} extrusion, {n_trv} travel), "
        f"split target {dt_target:.2f} s, "
        f"hotend seed {_T_EXTRUDE:.0f} C\n"
    )
    print(
        f"Mesh: {grid.nNode} nodes, {grid.nElem} elems, "
        f"domain {grid.full_width_x}x{grid.full_width_y}x{grid.full_width_z} mm\n"
    )

    history = SimulationHistory.from_grid(grid, t_ambient, _T_EXTRUDE, _T_BED)

    n_active = 0
    sim_time = 0.0
    for idx, step in enumerate(steps, start=1):
        if t_max > 0.0 and sim_time >= t_max:
            print(f"Reached SIMULATION_TIME={t_max:.2f} s, stop.")
            break

        dt = step.duration_s
        if t_max > 0.0 and sim_time + dt > t_max:
            dt = t_max - sim_time

        newly: list[Element] = []
        touched: list[Element] = []

        if step.extruding:
            touched, newly = activate_from_step(grid, step, t0)

        bc = grid.compute_boundary_conditions(glob=glob)
        n_active = sum(1 for e in grid.elems if e.is_active())

        print(
            f"--- step {idx}/{len(steps)} [{step.kind}] --- "
            f"{len(step.segments)} move(s), dt={dt:.3f} s"
        )
        if step.extruding:
            T_used = sorted({seg.T_extrude for seg in step.segments})
            print(
                f"  elements along path: {len(touched)}, "
                f"newly activated: {len(newly)}, active total: {n_active}, "
                f"T_extrude={T_used}"
            )
        else:
            print(f"  travel / cooling only, active total: {n_active}")

        if n_active == 0:
            print("  no active elements yet\n")
            continue
        if dt < _MIN_THERMAL_DT_S:
            print("  skip thermal (zero duration)\n")
            continue

        t0 = thermal_step(glob, grid, t0, dt)
        sim_time += dt
        last = step.segments[-1]
        history.record(sim_time, t0, grid, step.kind, nozzle=(last.x1, last.y1, last.z1))
        active_ids = sorted({nid for e in grid.elems if e.is_active() for nid in e.ID})
        t_active = t0[[i - 1 for i in active_ids]]
        if newly:
            new_ids = sorted({nid for e in newly for nid in e.ID})
            t_new = t0[[i - 1 for i in new_ids]]
            print(
                f"  sim_t={sim_time:.2f} s, BC={len(bc)}, "
                f"T new={t_new.min():.1f}/{t_new.max():.1f}, "
                f"T all={t_active.min():.1f}/{t_active.max():.1f}\n"
            )
        else:
            print(
                f"  sim_t={sim_time:.2f} s, BC={len(bc)}, "
                f"T all={t_active.min():.1f}/{t_active.max():.1f}\n"
            )

    print("Done.")
    print(f"Simulated print timeline: {sim_time:.2f} s")
    print(f"Final active elements: {n_active}/{grid.nElem}")
    print(f"Final BC ({len(glob.BC)}): {glob.BC}")
    if history_path is not None and len(history):
        print(f"History ({len(history)} snapshots) saved: {history.save(history_path)}")
    return grid, glob, t0, gct, history


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Thermal FEM simulation of the 3D printing process.")
    parser.add_argument("--show", action="store_true", help="open the interactive temperature viewer")
    parser.add_argument("--gif", type=Path, help="save temperature animation (.gif / .mp4)")
    args = parser.parse_args()

    *_, history = full_simulation()
    if args.gif or args.show:
        import visualization

        if args.gif:
            print(f"Animation saved: {visualization.save_animation(history, args.gif)}")
        if args.show:
            visualization.show_interactive(history)
