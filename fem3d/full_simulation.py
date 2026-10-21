from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .g_code_translation import GCodeTranslation, ProcessStep, ToolpathSegment
from .mes_classes_3d import ElemUniv, GlobalData, Grid
from .paths import DEFAULT_GCODE, DEFAULT_SETTINGS, RESULTS_DIR, find_gcode
from .simulation_history import SimulationHistory
from .sparse_thermal import SparseThermalModel

_SETTINGS_PATH = DEFAULT_SETTINGS
_GCODE_PATH = DEFAULT_GCODE

_MIN_THERMAL_DT_S = 1e-6

# filled by read_settings (process params not on GlobalData)
_T_EXTRUDE = 210.0
_T_BED = 60.0
_HISTORY_INTERVAL = 0.0  # s between saved snapshots (0 = every thermal step)
_SOLVER_DEVICE = "auto"  # cpu / gpu / auto (GPU via CuPy when available)
_MERGE_TRAVEL = False  # batch travel moves into neighboring extrusion steps
_CHECKPOINT_INTERVAL = 300.0  # wall-clock s between history checkpoints (0 = only at the end)


def read_settings(grid: Grid, glob: GlobalData, settings_path: Path | None = None) -> None:
    """
    Load mesh geometry + material + process params from simulation_settings.txt.
    Material is written in SI (W/m·K, W/m²·K, kg/m³) and converted to mm units.
    """
    global _T_EXTRUDE, _T_BED, _HISTORY_INTERVAL, _SOLVER_DEVICE, _MERGE_TRAVEL, _CHECKPOINT_INTERVAL
    path = settings_path or _SETTINGS_PATH
    # optional keys: don't keep values from a previous settings file
    _HISTORY_INTERVAL = 0.0
    _SOLVER_DEVICE = "auto"
    _MERGE_TRAVEL = False
    _CHECKPOINT_INTERVAL = 300.0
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
            elif key == "HISTORY_INTERVAL":
                _HISTORY_INTERVAL = float(raw)
            elif key == "SOLVER_DEVICE":
                _SOLVER_DEVICE = raw.lower()
            elif key == "MERGE_TRAVEL":
                _MERGE_TRAVEL = raw.lower() in ("1", "true", "yes", "on")
            elif key == "CHECKPOINT_INTERVAL":
                _CHECKPOINT_INTERVAL = float(raw)

    # +1e-9: 82.6 / 0.2 == 412.99999999999994 would otherwise drop the last layer
    if grid.width_x > 0 and grid.full_width_x > 0:
        grid.nx = int(grid.full_width_x / grid.width_x + 1e-9) + 1
    if grid.width_y > 0 and grid.full_width_y > 0:
        grid.ny = int(grid.full_width_y / grid.width_y + 1e-9) + 1
    if grid.width_z > 0 and grid.full_width_z > 0:
        grid.nz = int(grid.full_width_z / grid.width_z + 1e-9) + 1

    # SI -> mm: k/1000, alpha/1e6, rho/1e9; c unchanged
    glob.conductivity /= 1000.0
    glob.alpha /= 1e6
    glob.density /= 1e9

    if npc != glob.npc:
        glob.npc = npc
        glob.elemUniv = ElemUniv(glob.npc)
    if glob.simulationTimeStep <= 0.0:
        glob.simulationTimeStep = 2.0


def tip_to_mesh_xyz(x: float, y: float, z: float, grid: Grid) -> tuple[float, float, float]:
    z_hit = max(0.0, z - 0.5 * grid.width_z)
    return x, y, z_hit


def cells_along_segment(grid: Grid, seg: ToolpathSegment) -> list[tuple[int, int, int]]:
    x0, y0, z0 = tip_to_mesh_xyz(seg.x0, seg.y0, seg.z0, grid)
    x1, y1, z1 = tip_to_mesh_xyz(seg.x1, seg.y1, seg.z1, grid)
    return grid.find_cells_along_segment(x0, y0, z0, x1, y1, z1)


def activate_from_step(model: SparseThermalModel, step: ProcessStep) -> tuple[int, np.ndarray]:
    """Activate cells along the step's moves; returns (cells touched, new element indices)."""
    cells: list[tuple[int, int, int]] = []
    temps: list[float] = []
    for seg in step.segments:
        if not seg.extruding:  # travel moves (merged steps) only cool
            continue
        seg_cells = cells_along_segment(model.grid, seg)
        cells += seg_cells
        temps += [seg.T_extrude] * len(seg_cells)
    return len(set(cells)), model.activate_cells(cells, temps)


def full_simulation(
    gcode_file: str | Path | None = None,
    settings_path: Path | None = None,
    history_path: Path | str | None = "auto",
):
    """history_path: "auto" = output/results/<G-code name>.npz, None = keep the history in memory only."""
    gcode_path = find_gcode(gcode_file) if gcode_file else _GCODE_PATH
    if history_path == "auto":
        history_path = RESULTS_DIR / f"{gcode_path.stem}.npz"

    grid = Grid()  # metadata only: cells/nodes are created lazily by the model
    glob = GlobalData(2)
    read_settings(grid, glob, settings_path=settings_path)

    t_ambient = glob.Tot
    model = SparseThermalModel(grid, glob, t_ambient, _T_BED, device=_SOLVER_DEVICE)
    dt_target = glob.simulationTimeStep
    t_max = glob.simulationTime

    gct = GCodeTranslation(gcode_path, initial_hotend_temp=_T_EXTRUDE)
    print(gct.summary())
    if not gct.extrusion_segments():
        raise ValueError(f"No extrusion moves in {gcode_path}")

    steps = list(gct.iter_process_steps(dt_target, merge_travel=_MERGE_TRAVEL))
    n_ext = sum(1 for s in steps if s.extruding)
    n_trv = sum(1 for s in steps if not s.extruding)
    print(
        f"Process steps: {len(steps)} ({n_ext} extrusion, {n_trv} travel), "
        f"split target {dt_target:.2f} s{' (travel merged)' if _MERGE_TRAVEL else ''}, "
        f"hotend seed {_T_EXTRUDE:.0f} C\n"
    )
    n_cells = (grid.nx - 1) * (grid.ny - 1) * (grid.nz - 1)
    print(
        f"Mesh: {grid.nx}x{grid.ny}x{grid.nz} nodes, {n_cells} cells (created on activation), "
        f"domain {grid.full_width_x}x{grid.full_width_y}x{grid.full_width_z} mm, "
        f"CG on {'GPU (CuPy)' if model.use_gpu else 'CPU'}\n"
    )

    # with a path, snapshot temperatures are written to disk as the run goes
    history = SimulationHistory(t_ambient, _T_EXTRUDE, _T_BED, stream_to=history_path)
    last_record = -np.inf
    wall_start = time.perf_counter()
    last_checkpoint = wall_start

    sim_time = 0.0
    for idx, step in enumerate(steps, start=1):
        if t_max > 0.0 and sim_time >= t_max:
            print(f"Reached SIMULATION_TIME={t_max:.2f} s, stop.")
            break

        dt = step.duration_s
        if t_max > 0.0 and sim_time + dt > t_max:
            dt = t_max - sim_time

        n_touched, newly = activate_from_step(model, step) if step.extruding else (0, np.zeros(0, int))

        print(
            f"--- step {idx}/{len(steps)} [{step.kind}] --- "
            f"{len(step.segments)} move(s), dt={dt:.3f} s"
        )
        if step.extruding:
            T_used = sorted({seg.T_extrude for seg in step.segments if seg.extruding})
            print(
                f"  elements along path: {n_touched}, "
                f"newly activated: {len(newly)}, active total: {model.n_elems}, "
                f"T_extrude={T_used}"
            )
        else:
            print(f"  travel / cooling only, active total: {model.n_elems}")

        if model.n_elems == 0:
            print("  no active elements yet\n")
            continue
        if dt < _MIN_THERMAL_DT_S:
            print("  skip thermal (zero duration)\n")
            continue

        t_step = time.perf_counter()
        T = model.step(dt)
        sim_time += dt
        t_step = time.perf_counter() - t_step

        if sim_time - last_record >= _HISTORY_INTERVAL - 1e-9 or idx == len(steps) or (t_max > 0.0 and sim_time >= t_max):
            last = step.segments[-1]
            history.record(sim_time, model, step.kind, nozzle=(last.x1, last.y1, last.z1))
            last_record = sim_time
            # periodically make the streamed history loadable, so a crash keeps the results so far
            now = time.perf_counter()
            if _CHECKPOINT_INTERVAL > 0 and now - last_checkpoint >= _CHECKPOINT_INTERVAL and history.checkpoint():
                last_checkpoint = now
                print(f"  history checkpoint: {len(history)} snapshots up to t={sim_time:.1f} s")

        line = f"  sim_t={sim_time:.2f} s, nodes={model.n_nodes}, "
        if len(newly):
            t_new = T[model.nodes_of(newly)]
            line += f"T new={t_new.min():.1f}/{t_new.max():.1f}, "
        it = model.stats["last_iters"]
        print(line + f"T all={T.min():.1f}/{T.max():.1f}, solve {t_step:.2f} s" + (f", CG {it} it" if it else "") + "\n")

    # make sure the final state is in the history
    if model.n_nodes and (not history.snapshots or history.snapshots[-1].time < sim_time):
        history.record(sim_time, model, "end")

    print("Done.")
    print(f"Simulated print timeline: {sim_time:.2f} s (wall {time.perf_counter() - wall_start:.1f} s)")
    print(f"Final active elements: {model.n_elems}, nodes: {model.n_nodes}, model arrays: {model.memory_mb():.1f} MB")
    st = model.stats
    print(f"Time in assembly {st['assemble_s']:.1f} s, linear solves {st['solve_s']:.1f} s "
          f"({'GPU' if model.use_gpu else 'CPU'} CG, {st['cg_iters']} iterations total)")
    if history_path is not None and len(history):
        saved = history.save()
        print(f"History ({len(history)} snapshots) saved: {saved}")
        history = SimulationHistory.load(saved)  # temperatures are read from disk on demand
    return model, gct, history


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Thermal FEM simulation of the 3D printing process.")
    parser.add_argument("gcode", nargs="?", type=Path, help="G-code file, or a file name from gcode/ (default: test_square_prusa.gcode)")
    parser.add_argument("--settings", type=Path, help="settings file (default: config/simulation_settings.txt)")
    parser.add_argument("--show", action="store_true", help="open the interactive temperature viewer")
    parser.add_argument("--gif", type=Path, help="save temperature animation (.gif / .mp4)")
    args = parser.parse_args()

    *_, history = full_simulation(args.gcode, settings_path=args.settings)
    if args.gif or args.show:
        from . import visualization

        if args.gif:
            print(f"Animation saved: {visualization.save_animation(history, args.gif)}")
        if args.show:
            visualization.show_interactive(history)
