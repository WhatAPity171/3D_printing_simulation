# FEM 3D printing simulation

Transient thermal finite element simulation of FFF/FDM 3D printing, driven by G-code.

The program reads a sliced G-code file, follows the nozzle along the toolpath and deposits
material as it goes: every structured-grid cell the extruding path passes through becomes an
active HEX8 element at the current hotend temperature. After each process step the
temperature field of all printed material is advanced in time, so you can watch how
the part heats up and cools down during the print.

Model in short:

- **Toolpath**: G0/G1 linear moves and G2/G3 arcs (I/J or R form, XY plane, split into
  chords of at most 1 mm with at most 0.05 mm deviation). G90/G91, M82/M83, G92 and
  G20/G21 are honoured; M104/M109 `S` set the deposition temperature. Moves are grouped into
  process steps of about `SIMULATION_TIME_STEP` seconds of print time.
- **Elements**: identical box-shaped 8-node hexahedra (HEX8) on a structured voxel grid
  covering the build volume. Cells and nodes are created only when the toolpath activates
  them, so memory grows with the printed material, not with the grid size.
- **Time integration**: implicit (backward) Euler,
  `(H + C/dt) T = (C/dt) T0 + P`, with the consistent capacity matrix `C`.
- **Boundary conditions**: Dirichlet bed temperature on all nodes at z = 0; convection to
  ambient air (`ALPHA`) on every element face without an active neighbour, except faces
  lying on the bed.
- **Solver**: sparse matrices updated incrementally as elements are added. Small systems
  (up to 20 000 unknowns) use a direct sparse solve; larger ones use warm-started,
  Jacobi-preconditioned conjugate gradient (CG), on an NVIDIA GPU via CuPy when available
  (from 100 000 unknowns), otherwise on the CPU with SciPy.

## Repository layout

```
main.py               GUI entry point (python main.py)
requirements.txt      Python dependencies
conftest.py           makes the repository root importable for pytest
fem3d/                the simulation package
  __main__.py         python -m fem3d -> GUI
  gui.py              Tkinter main window: pick G-code and settings, run, browse results
  full_simulation.py  simulation driver and CLI; read_settings() parses the settings file
  g_code_translation.py  G-code parser: moves, arcs, temperatures, process steps
  sparse_thermal.py   sparse HEX8 thermal model, incremental assembly, CPU/GPU solvers
  mes_classes_3d.py   grid, HEX8 universal element, face definitions, path-to-cell lookup
  gauss_legendre.py   Gauss-Legendre quadrature points and weights
  simulation_history.py  saving/loading results (snapshots of the temperature field)
  visualization.py    viewer (top view + 3D panel) and PNG/GIF/MP4 export, also a CLI
  render3d.py         GPU 3D panel with PyVista/VTK (nodal colour interpolation, mouse rotation)
  paths.py            project folders (config/, gcode/, output/...)
config/               settings files
  simulation_settings.txt   default: 0.45 x 0.45 x 0.2 mm elements, domain for the 65x5base print
  test_square_settings.txt  coarse 5 mm elements for the small test square (runs in ~1 s)
gcode/                input G-code (test_square_prusa.gcode, the 65x5base PrusaSlicer print)
output/
  results/            simulation histories (.npz + .T.f32) and logs; gitignored, can be several GB
  renders/            exported PNG / GIF / MP4 images
tests/                pytest checks for arc parsing and process-step splitting
legacy/
  fem_2d/             original 2D FEM course code (quad elements, text-file meshes)
  fem_3d_dense/       first 3D solver with dense matrices and a mesh generator
docs/                 (planned) write-up of the computational optimizations, in Polish
```

## Installation

Requires Python 3.13 (3.10+ syntax is used throughout).

```bash
python -m pip install -r requirements.txt
```

This installs NumPy, SciPy, matplotlib and PyVista (VTK, used for the GPU 3D view;
without it the viewer falls back to the slower matplotlib 3D view). Tkinter (for the GUI) ships with the standard
python.org installers.

Optional GPU solver for an NVIDIA card (CUDA 12):

```bash
python -m pip install "cupy-cuda12x[ctk]"
```

Without CuPy, or with `SOLVER_DEVICE cpu`, everything runs on the CPU.
Saving `.mp4` animations needs `ffmpeg` on the PATH; `.gif` works out of the box.
The code in `legacy/fem_2d` additionally uses pandas.

All commands below are run from the repository root.

## Usage

### GUI

```bash
python main.py
```

or

```bash
python -m fem3d
```

Choose a G-code file and a settings file, press **Run simulation** and follow the log and
progress bar. When the run ends the viewer opens (if **Open visualization when done** is
checked) with a time slider, play/pause and PNG/GIF export. **Load results (.npz)…** opens a
history saved earlier. Results go to `output/results/<G-code name>.npz`.

### Command line

```bash
python -m fem3d.full_simulation [gcode] [--settings SETTINGS] [--show] [--gif GIF]
```

| Argument | Meaning |
|---|---|
| `gcode` | G-code file. A bare file name that does not exist as given is looked up in `gcode/`. Default: `gcode/test_square_prusa.gcode` |
| `--settings` | settings file. Default: `config/simulation_settings.txt` |
| `--show` | open the interactive viewer after the run |
| `--gif` | save a temperature animation (`.gif` or `.mp4`) |

Quick test (about 1 s):

```bash
python -m fem3d.full_simulation test_square_prusa.gcode --settings config/test_square_settings.txt
```

The history is written to `output/results/<G-code name>.npz` plus the temperature sidecar
`output/results/<G-code name>.T.f32`; a new run of the same G-code overwrites them. The
console prints a G-code summary, the mesh size, one block per process step (newly activated
elements, temperature range, solve time, CG iterations) and timing totals at the end.

Only plain-text G-code is read; for Prusa binary `.bgcode` files export plain `.gcode` from
the slicer instead.

### Viewer

```bash
python -m fem3d.visualization output/results/test_square_prusa.npz
```

Without `--png` or `--gif` it opens an interactive window: a 3D view of the printed part
and a top view, with a step slider. Left/right arrows step, space plays/pauses, `+`/`-` change
the playback speed.

Playback runs at a multiple of the real print time (10× … 1200×, or every frame as fast as it
draws). The default is chosen so the whole run takes about 30 s. When drawing a frame takes
longer than the chosen speed allows, frames are skipped to keep the pace. The GUI viewer has
the same choice in its *Speed* box, and its *Save GIF…* exports at that speed.

The 3D panel is rendered by VTK on the GPU (PyVista): the visible element faces form one
surface whose points are the FEM nodes, so the nodal temperatures are interpolated across
each face by the graphics card. Drag in the 3D panel to rotate, scroll to zoom. Without
PyVista (or with `--renderer matplotlib`) the panel uses matplotlib 3D, which subdivides each
face and interpolates with the HEX8 face shape functions, but is slow for large parts.

| Option | Default | Meaning |
|---|---|---|
| `--png FILE` | | save one frame instead of opening the viewer |
| `--gif FILE` | | save an animation (`.gif` or `.mp4`) instead of opening the viewer |
| `--frame N` | `-1` | frame for `--png`, start frame for the viewer (negative counts from the end) |
| `--speed X` | auto (~30 s per run) | playback speed in × real print time; with `--gif`, snapshots are sampled at this speed |
| `--fps F` | up to 10 with `--speed`, else 3 | animation frame rate |
| `--cmap NAME` | `turbo` | matplotlib colormap (`turbo` without its near-black end) |
| `--gamma G` | `0.5` | colour scale exponent; < 1 gives more colour range to low temperatures, 1 = linear |
| `--t-range TMIN TMAX` | whole-run min/max | fixed colour scale in °C |
| `--z-scale S` | auto | Z exaggeration of the 3D view |
| `--renderer R` | `auto` | 3D panel: `pyvista` (VTK on the GPU, default when installed) or `matplotlib` |
| `--subdiv N` | `8` | matplotlib renderer only: sub-quads per longest element edge |

Example:

```bash
python -m fem3d.visualization output/results/test_square_prusa.npz --png output/renders/final.png --frame -1
```

### Tests

```bash
python -m pytest
```

## Settings file

Plain text, one `KEY value` pair per line; `#` starts a comment line and keys are
case-insensitive. Material properties are written in SI units and converted to
millimetre-based units when read. Keys with a default of "—" must be present (their
internal default is 0, which makes no physical sense).

| Key | Unit | Default | Meaning |
|---|---|---|---|
| `XWIDTH`, `YWIDTH` | mm | — | element size in X/Y, usually the extrusion width |
| `ZWIDTH` | mm | — | element size in Z, usually the layer height |
| `FULLX`, `FULLY`, `FULLZ` | mm | — | simulated domain from the bed origin (0, 0, 0); should be multiples of the element size and cover all extrusion |
| `CONDUCTIVITY` | W/(m·K) | — | thermal conductivity of the filament |
| `ALPHA` | W/(m²·K) | — | convective heat transfer coefficient on free faces |
| `DENSITY` | kg/m³ | — | material density |
| `SPECIFIC_HEAT` | J/(kg·K) | — | specific heat capacity |
| `AMBIENT_TEMPERATURE` | °C | — | air temperature for convection |
| `EXTRUDE_TEMPERATURE` | °C | 210 | hotend temperature until the G-code sets one with M104/M109 |
| `BED_TEMPERATURE` | °C | 60 | fixed temperature of nodes on the bed (M140/M190 are ignored) |
| `INTEGRATION_POINTS` | – | 2 | Gauss-Legendre points per element axis |
| `SIMULATION_TIME_STEP` | s | 2.0 if missing or ≤ 0 | target print time per process step (one thermal solve per step) |
| `SIMULATION_TIME` | s | 0 | stop after this much print time; 0 = whole G-code |
| `HISTORY_INTERVAL` | s | 0 | minimum simulated time between saved snapshots; 0 = every step (use > 0 for large prints) |
| `SOLVER_DEVICE` | – | `auto` | `cpu`, `gpu` (error if CuPy is not usable) or `auto` (GPU when available) |
| `MERGE_TRAVEL` | – | 0 | `1`/`true`/`yes`/`on`: travel moves join the neighbouring step (about half as many steps); `0`: separate travel (cooling-only) steps |
| `CHECKPOINT_INTERVAL` | s (wall clock) | 300 | how often the history on disk is made loadable during a run; 0 = only at the end |

The element counts follow from the domain: `nx = FULLX / XWIDTH + 1` nodes, and so on.
Material is deposited in the layer just below the nozzle tip (tip Z minus half `ZWIDTH`).

## Output format

Results are stored as a v3 history: two files with the same base name.

- `<name>.npz` — geometry and metadata: `version` (3), `nodes` (N×3 coordinates in mm),
  `elem_nodes` (E×8 node indices), `elem_cells` (E×3 grid cell indices),
  `params` (ambient, extrusion and bed temperature), and per snapshot `times`, `n_active`,
  `n_nodes`, `t_range` (min/max °C), `kinds` (extrusion/travel/end) and `nozzle` position.
- `<name>.T.f32` — raw little-endian float32 nodal temperatures of all snapshots, one after
  another. Elements and nodes are numbered in activation order, so snapshot *i* holds
  `n_nodes[i]` values for nodes `0 … n_nodes[i]-1`, and its active elements are
  `0 … n_active[i]-1`.

Temperatures are streamed to the `.T.f32` file during the run and read back from disk on
demand, so even multi-gigabyte histories do not need to fit in RAM.
`SimulationHistory.load()` rejects files of older formats; re-run the simulation to
regenerate them.

Every `CHECKPOINT_INTERVAL` seconds of wall time the `.T.f32` file is flushed and an
uncompressed `.npz` is written for all snapshots so far (through a temporary file and a
rename, so it is never half-written). If a run is interrupted, the last checkpoint can be
opened in the viewer or GUI like a finished result. The final save writes a compressed `.npz`.

## Performance

Measured on a Ryzen 5 5600 with an RTX 2060 SUPER: the first 5000 s of a 4 h PrusaSlicer
print (`gcode/65x5base_…_4h18m.gcode`, `config/simulation_settings.txt`:
0.45 × 0.45 × 0.2 mm elements, 2.79 million active nodes at the end) ran in about
21 minutes with the GPU CG solver.

What makes this possible:

- only activated cells exist, and the global matrices are extended with each step's new
  elements instead of being reassembled;
- all elements are identical boxes, so the element and face matrices are computed once;
- CG is warm-started from the previous temperatures; on the GPU the matrices stay in
  video memory between steps;
- `MERGE_TRAVEL 1` roughly halves the number of thermal solves;
- `HISTORY_INTERVAL` limits how many snapshots are written to disk.

Viewer, last frame of that run (1.82 million visible faces): the VTK 3D panel builds a new
frame in about 1.4 s and re-renders a rotation in about 60 ms; the matplotlib 3D view needed
about 21 s per frame and 12.7 s per rotation.

## Known limitations

- The consistent capacity matrix causes some non-physical over/undershoot of temperature
  next to newly deposited hot elements, especially with short time steps.
- Prusa purge-line/blob extrusions (and other deposition in mid-air) create elements without
  support below them; they are simulated as floating material.
- The mesh is a structured voxel grid of equal boxes: each extruded line is approximated by
  whole cells, and curved or thin features are as coarse as the element size.
- The matplotlib 3D fallback gets slow above about 100 000 visible faces; install PyVista
  for large prints. In the VTK view all faces of a frame are drawn, including the inside of
  sparse infill, so a new frame of a large part still takes about a second.
- G-code support is limited to what slicers commonly emit: arcs only in the XY plane,
  G28/G29 and other commands are ignored, heating times (M109) and acceleration are not
  modelled, and `.bgcode` is not read.
