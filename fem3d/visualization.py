"""
Temperature visualization for the 3D printing FEM simulation.

Colors are interpolated inside every element face with the same bilinear shape
functions the HEX8 element uses on its faces, so the picture shows the FEM field
(not one flat color per element):

    T(u, v) = (1-u)(1-v) T0 + u(1-v) T1 + u v T2 + (1-u) v T3,   u, v ∈ [0, 1]

Each visible face is split into small sub-quads, each colored by T at its center.
The top-view panel uses Gouraud shading (per-vertex color interpolation).

Usage:
    python -m fem3d.visualization output/results/simulation_history.npz            # interactive viewer
    python -m fem3d.visualization output/results/simulation_history.npz --gif output/renders/out.gif
    python -m fem3d.visualization output/results/simulation_history.npz --png output/renders/out.png --frame -1
"""
from __future__ import annotations

import argparse
import bisect
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation, cm, colors
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from matplotlib.tri import Triangulation
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from .mes_classes_3d import FACE_NEIGHBOR, FACE_NODES
from .render3d import PyVistaView3D, pyvista_module
from .simulation_history import SimulationHistory, Snapshot

_FACE_NODES = np.array(FACE_NODES)
_TOP_FACE = 2
_MAX_QUADS = 150_000  # total sub-quads drawn in the 3D view
_MAX_EDGES = 5_000    # draw element outlines only below this many faces
# direction the 3D faces are lit from (data axes): mostly from above, a bit from the front-left
_LIGHT = np.array([-0.35, -0.55, 0.76]) / np.linalg.norm([-0.35, -0.55, 0.76])


def temperature_colormap(name: str = "turbo") -> colors.Colormap:
    """Colormap for temperatures; for "turbo" the near-black low end is cut off so cold material stays visible."""
    if name == "turbo":
        return colors.ListedColormap(plt.get_cmap("turbo")(np.linspace(0.08, 1.0, 256)), name="turbo_light")
    return plt.get_cmap(name)


def _shade(rgba: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Darken faces by orientation (Lambert-like) so equally hot top and side faces stay distinguishable."""
    n = np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    light = 0.55 + 0.45 * np.abs(n @ _LIGHT)
    out = rgba.copy()
    out[:, :3] *= light[:, None]
    return out


def exterior_faces(elem_cells: np.ndarray, n_active: int, skip_bed: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """
    Faces of elements [0, n_active) without an active neighbor, as (element indices, face indices).
    Uses a dense occupancy grid over the bounding box of the active cells (fast for millions of cells).
    """
    cells = elem_cells[:n_active].astype(np.int64)
    if not len(cells):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    c = cells - cells.min(axis=0) + 1             # 1-cell empty margin on every side
    solid = np.zeros(c.max(axis=0) + 2, dtype=bool)
    solid[c[:, 0], c[:, 1], c[:, 2]] = True
    out_e, out_f = [], []
    for f, d in enumerate(FACE_NEIGHBOR):
        nb = c + np.array(d)
        free = ~solid[nb[:, 0], nb[:, 1], nb[:, 2]]
        if skip_bed and f == 0:
            free &= cells[:, 2] > 0  # bottom faces lying on the bed are never visible
        idx = np.flatnonzero(free)
        out_e.append(idx)
        out_f.append(np.full(len(idx), f))
    return np.concatenate(out_e), np.concatenate(out_f)


def interpolated_face_quads(
    hist: SimulationHistory, T: np.ndarray, faces: tuple[np.ndarray, np.ndarray], subdiv: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Split each face into sub-quads (count proportional to edge length) and
    bilinearly interpolate T at each sub-quad center.
    Returns quads (Q, 4, 3) and their temperatures (Q,).
    """
    e_idx, f_idx = faces
    if not len(e_idx):
        return np.zeros((0, 4, 3)), np.zeros(0)

    corner_ids = hist.elem_nodes[e_idx[:, None], _FACE_NODES[f_idx]]  # (F, 4)
    P = hist.nodes[corner_ids]                                        # (F, 4, 3)
    Tc = T[corner_ids]                                                # (F, 4)

    # keep big meshes drawable: at most ~_MAX_QUADS sub-quads in total
    subdiv = max(1, min(subdiv, int(np.sqrt(_MAX_QUADS / len(e_idx)))))
    len_u = np.linalg.norm(P[:, 1] - P[:, 0], axis=1)
    len_v = np.linalg.norm(P[:, 3] - P[:, 0], axis=1)
    ref = max(len_u.max(), len_v.max())
    n_u = np.maximum(1, np.ceil(subdiv * len_u / ref - 1e-9)).astype(int)
    n_v = np.maximum(1, np.ceil(subdiv * len_v / ref - 1e-9)).astype(int)

    quads, temps = [], []
    for nu, nv in {(a, b) for a, b in zip(n_u, n_v)}:
        sel = (n_u == nu) & (n_v == nv)
        Ps, Ts = P[sel], Tc[sel]

        u = np.linspace(0.0, 1.0, nu + 1)
        v = np.linspace(0.0, 1.0, nv + 1)
        # sub-quad corners in (u, v), cyclic order like the face nodes
        cu = np.stack([u[:-1, None].repeat(nv, 1), u[1:, None].repeat(nv, 1),
                       u[1:, None].repeat(nv, 1), u[:-1, None].repeat(nv, 1)], -1).reshape(-1, 4)
        cv = np.stack([v[None, :-1].repeat(nu, 0), v[None, :-1].repeat(nu, 0),
                       v[None, 1:].repeat(nu, 0), v[None, 1:].repeat(nu, 0)], -1).reshape(-1, 4)

        def shape(uu, vv):  # bilinear face shape functions, (..., 4)
            return np.stack([(1 - uu) * (1 - vv), uu * (1 - vv), uu * vv, (1 - uu) * vv], -1)

        Nc = shape(cu, cv)                                      # (S, 4 corners, 4 nodes)
        Nm = shape(cu.mean(1), cv.mean(1))                      # (S, 4 nodes)
        quads.append(np.einsum("skn,fnd->fskd", Nc, Ps).reshape(-1, 4, 3))
        temps.append(np.einsum("sn,fn->fs", Nm, Ts).reshape(-1))

    return np.concatenate(quads), np.concatenate(temps)


def top_surface(hist: SimulationHistory, n_active: int) -> tuple[np.ndarray, np.ndarray]:
    """Top face of the highest active element in every (ex, ey) column -> (F, 4) node ids, (F,) elem ids."""
    cells = hist.elem_cells[:n_active]
    if not len(cells):
        return np.zeros((0, 4), dtype=int), np.zeros(0, dtype=int)
    col = cells[:, 1] * (cells[:, 0].max() + 1) + cells[:, 0]
    order = np.lexsort((cells[:, 2], col))           # by column, then by height
    last = np.r_[col[order][1:] != col[order][:-1], True]
    elems = np.sort(order[last])
    return hist.elem_nodes[elems[:, None], _FACE_NODES[_TOP_FACE]], elems


class TemperatureView:
    """3D view (interpolated face colors) + top view (Gouraud) of one snapshot at a time."""

    def __init__(
        self,
        hist: SimulationHistory,
        subdiv: int = 8,
        cmap: str = "turbo",
        z_scale: float | None = None,
        t_range: tuple[float, float] | None = None,
        show_edges: bool = True,
        fig: Figure | None = None,
        gamma: float = 0.5,
        renderer: str = "auto",
    ):
        """
        Pass `fig` to draw into an existing Figure (e.g. embedded in a Tk window).
        renderer: "pyvista" (GPU via VTK), "matplotlib" (CPU, slow on large parts) or "auto".
        """
        if not hist.snapshots:
            raise ValueError("History has no snapshots.")
        self.hist = hist
        self.subdiv = subdiv
        self.show_edges = show_edges
        self.cmap = temperature_colormap(cmap)

        if t_range is None:  # same scale for every frame: min/max of material temperature over the run
            t_range = (min(s.t_min for s in hist.snapshots), max(s.t_max for s in hist.snapshots))
        # gamma < 1 spreads the colors over low temperatures, where most of the cooled part is
        # (values are clipped to the range by _clip: a clipping norm breaks the colorbar ticks)
        self.norm = (colors.Normalize(*t_range) if gamma == 1.0
                     else colors.PowerNorm(gamma, vmin=t_range[0], vmax=t_range[1]))

        # printed part bounding box, padded in XY, from the bed (z = 0) up
        lo, hi = hist.nodes.min(axis=0), hist.nodes.max(axis=0)
        pad = 0.08 * max(hi[0] - lo[0], hi[1] - lo[1])
        self.origin = np.array([lo[0] - pad, lo[1] - pad, 0.0])
        self.extent = np.array([hi[0] - lo[0] + 2 * pad, hi[1] - lo[1] + 2 * pad, hi[2]])
        lx, ly, lz = self.extent
        if z_scale is None:  # thin layers: stretch Z so the part is readable
            z_scale = max(1.0, 0.25 * max(lx, ly) / lz) if lz > 0 else 1.0
        self.z_scale = z_scale

        self.fig = fig if fig is not None else plt.figure(figsize=(13, 6.2))
        gs = self.fig.add_gridspec(1, 3, width_ratios=[1.45, 1.0, 0.05], wspace=0.3)
        if renderer not in ("auto", "pyvista", "matplotlib"):
            raise ValueError(f"renderer must be auto/pyvista/matplotlib, got {renderer!r}")
        if renderer == "pyvista" and pyvista_module() is None:
            raise RuntimeError("renderer 'pyvista' requested, but PyVista/VTK is not installed.")
        self.view3d = None
        if renderer != "matplotlib" and pyvista_module() is not None:
            # 3D panel shows an image rendered by VTK on the GPU
            self.ax3d = self.fig.add_subplot(gs[0, 0])
            self.ax3d.set_axis_off()
            self.ax3d.set_navigate(False)
            self.view3d = PyVistaView3D(hist, self.cmap, self.norm, self.origin, self.extent, z_scale, exterior_faces)
            self._img = None
        else:
            self.ax3d = self.fig.add_subplot(gs[0, 0], projection="3d")
            self.ax3d.view_init(elev=28, azim=-60)
        self.ax2d = self.fig.add_subplot(gs[0, 1])
        cax = self.fig.add_subplot(gs[0, 2])
        self.fig.colorbar(cm.ScalarMappable(norm=self.norm, cmap=self.cmap), cax=cax, label="Temperature [°C]")
        self.title = self.fig.suptitle("")

    def draw(self, idx: int) -> None:
        snap = self.hist.snapshots[idx]
        T = snap.T  # may be read from disk: once per frame
        self._draw_3d(snap, T)
        self._draw_top(snap, T)
        self.title.set_text(
            f"Step {idx + 1}/{len(self.hist)}  [{snap.kind}]   t = {snap.time:.2f} s   "
            f"T = {snap.t_min:.1f} … {snap.t_max:.1f} °C"
        )

    def _clip(self, T: np.ndarray) -> np.ndarray:
        return np.clip(T, self.norm.vmin, self.norm.vmax)

    def _draw_3d(self, snap: Snapshot, T: np.ndarray) -> None:
        if self.view3d is not None:
            self.view3d.set_frame(snap, T)
            self._render_vtk()
            return
        ax = self.ax3d
        elev, azim = ax.elev, ax.azim
        ax.cla()
        ax.view_init(elev=elev, azim=azim)

        lx, ly, lz = self.extent
        x0, y0, z0 = self.origin
        bed = np.array([[x0, y0, z0], [x0 + lx, y0, z0], [x0 + lx, y0 + ly, z0], [x0, y0 + ly, z0]])
        ax.add_collection3d(Poly3DCollection([bed], facecolor=(0.6, 0.6, 0.65, 0.15), edgecolor=(0.4, 0.4, 0.45, 0.6)))

        faces = exterior_faces(self.hist.elem_cells, snap.n_active)
        quads, temps = interpolated_face_quads(self.hist, T, faces, self.subdiv)
        e_idx, f_idx = faces
        if len(quads):
            rgba = _shade(self.cmap(self.norm(self._clip(temps))), quads)
            # edges in the face color hide anti-aliasing seams between sub-quads
            ax.add_collection3d(Poly3DCollection(quads, facecolors=rgba, edgecolors=rgba, linewidths=0.3))
        if self.show_edges and 0 < len(e_idx) <= _MAX_EDGES:
            pts = self.hist.nodes[self.hist.elem_nodes[e_idx[:, None], _FACE_NODES[f_idx]]]
            segs = np.stack([pts, np.roll(pts, -1, axis=1)], axis=2).reshape(-1, 2, 3)
            ax.add_collection3d(Line3DCollection(segs, colors=(0, 0, 0, 0.25), linewidths=0.4))

        if np.all(np.isfinite(snap.nozzle)):
            nx_, ny_, nz_ = snap.nozzle
            ax.plot([nx_, nx_], [ny_, ny_], [nz_, nz_ + 0.5 * lz], color="deepskyblue", lw=2)
            ax.scatter([nx_], [ny_], [nz_], color="deepskyblue", s=25, depthshade=False)

        ax.set_xlim(x0, x0 + lx)
        ax.set_ylim(y0, y0 + ly)
        ax.set_zlim(z0, z0 + lz)
        ax.set_box_aspect((lx, ly, lz * self.z_scale))
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.zaxis.set_major_locator(MaxNLocator(3))
        ax.set_title(f"3D view (z [mm] stretched ×{self.z_scale:g})", fontsize=10)

    # --- VTK 3D panel ---------------------------------------------------------
    def _render_vtk(self) -> None:
        """Render the VTK scene at the 3D panel's pixel size and show it in the axes."""
        pos = self.ax3d.get_position()
        w_in, h_in = self.fig.get_size_inches()
        scale = 1.3 * self.fig.dpi  # a bit above screen resolution, for sharper exports
        img = self.view3d.render(pos.width * w_in * scale, pos.height * h_in * scale)
        if self._img is None:
            self._img = self.ax3d.imshow(img, aspect="auto", interpolation="antialiased")
            self.ax3d.set_title(f"3D view (VTK/GPU, z stretched ×{self.z_scale:g}; drag to rotate, scroll to zoom)",
                                fontsize=10)
        else:
            self._img.set_data(img)

    def connect_mouse(self) -> None:
        """Drag in the 3D panel to rotate, scroll to zoom (VTK renderer; matplotlib 3D rotates by itself)."""
        if self.view3d is None:
            return
        canvas = self.fig.canvas
        state = {"xy": None}

        def press(ev):
            if ev.inaxes is self.ax3d and ev.button == 1:
                state["xy"] = (ev.x, ev.y)

        def release(ev):
            state["xy"] = None

        def motion(ev):
            if state["xy"] is None or ev.x is None:
                return
            dx, dy = ev.x - state["xy"][0], ev.y - state["xy"][1]
            state["xy"] = (ev.x, ev.y)
            self.view3d.set_camera(elev=self.view3d.elev - 0.4 * dy, azim=self.view3d.azim - 0.4 * dx)
            self.refresh_3d()

        def scroll(ev):
            if ev.inaxes is self.ax3d:
                self.view3d.set_camera(zoom=self.view3d.zoom * (1.15 if ev.button == "up" else 1 / 1.15))
                self.refresh_3d()

        for name, fn in (("button_press_event", press), ("button_release_event", release),
                         ("motion_notify_event", motion), ("scroll_event", scroll)):
            canvas.mpl_connect(name, fn)

    def refresh_3d(self) -> None:
        """Re-render only the 3D panel (camera changed) and blit it, without redrawing the whole figure."""
        self._render_vtk()
        canvas = self.fig.canvas
        if getattr(canvas, "supports_blit", False) and self._img is not None:
            self.ax3d.draw_artist(self._img)
            canvas.blit(self.ax3d.bbox)
        else:
            canvas.draw_idle()

    def close(self) -> None:
        if self.view3d is not None:
            self.view3d.close()
            self.view3d = None

    def _draw_top(self, snap: Snapshot, T: np.ndarray) -> None:
        ax = self.ax2d
        ax.cla()
        lx, ly, _ = self.extent
        x0, y0, _ = self.origin
        ax.add_patch(plt.Rectangle((x0, y0), lx, ly, facecolor=(0.6, 0.6, 0.65, 0.15), edgecolor=(0.4, 0.4, 0.45, 0.6)))

        quads, elems = top_surface(self.hist, snap.n_active)
        if len(quads):
            used, inv = np.unique(quads, return_inverse=True)
            inv = inv.reshape(quads.shape)
            tris = np.concatenate([inv[:, [0, 1, 2]], inv[:, [0, 2, 3]]])
            tri = Triangulation(self.hist.nodes[used, 0], self.hist.nodes[used, 1], tris)
            ax.tripcolor(tri, self._clip(T[used]), shading="gouraud", cmap=self.cmap, norm=self.norm)
            if self.show_edges and len(quads) <= _MAX_EDGES:
                ax.add_collection(PolyCollection(self.hist.nodes[quads][:, :, :2], facecolors="none",
                                                 edgecolors=(0, 0, 0, 0.2), linewidths=0.4))
            top_z = self.hist.nodes[quads[:, 0], 2]
            ax.text(0.01, 0.99, f"top surface, z up to {top_z.max():.2f} mm", transform=ax.transAxes,
                    va="top", fontsize=8, color="0.3")

        if np.all(np.isfinite(snap.nozzle)):
            ax.plot(snap.nozzle[0], snap.nozzle[1], "o", color="deepskyblue", ms=6, mec="k", mew=0.5)

        ax.set_xlim(x0, x0 + lx)
        ax.set_ylim(y0, y0 + ly)
        ax.set_aspect("equal")
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.set_title("Top view (Gouraud interpolation)", fontsize=10)


# playback speeds, as multiples of the real print time; None = show every frame as fast as it renders
PLAYBACK_SPEEDS = (None, 10, 30, 60, 120, 300, 600, 1200)


def speed_label(speed: float | None) -> str:
    return "every frame" if speed is None else f"{speed:g}× print speed"


def default_speed(hist: SimulationHistory, seconds: float = 30.0) -> float:
    """The listed speed that plays the whole run in roughly `seconds`."""
    total = hist.snapshots[-1].time - hist.snapshots[0].time
    speeds = [s for s in PLAYBACK_SPEEDS if s is not None]
    return min(speeds, key=lambda s: abs(np.log(max(total, 1e-9) / s / seconds)))


class Playback:
    """
    Real-time playback clock: the frame to show is the first snapshot whose simulated time has
    been reached at `speed` × wall-clock time. Frames are skipped when drawing is slower than that.
    """

    def __init__(self, hist: SimulationHistory):
        self.times = [s.time for s in hist.snapshots]
        self.speed: float | None = default_speed(hist)
        self._t0 = self._w0 = 0.0

    def start(self, idx: int) -> None:
        self._t0, self._w0 = self.times[idx], time.perf_counter()

    def next_frame(self, idx: int) -> int:
        """Frame to show now (may equal idx when it is too early for the next one)."""
        if self.speed is None:
            return min(idx + 1, len(self.times) - 1)
        target = self._t0 + self.speed * (time.perf_counter() - self._w0)
        return min(max(bisect.bisect_right(self.times, target) - 1, idx), len(self.times) - 1)

    def export_fps(self, max_fps: float = 10.0) -> float:
        """Animation frame rate that keeps this speed without repeating snapshots (slow speeds -> lower fps)."""
        if self.speed is None or len(self.times) < 2:
            return max_fps
        dt = float(np.median(np.diff(self.times)))  # simulated seconds between snapshots
        return max(0.5, min(max_fps, self.speed / dt))

    def frames_for_export(self, fps: float) -> list[int]:
        """Frame indices for an animation at `fps` that plays at this speed (all frames for "every frame")."""
        if self.speed is None:
            return list(range(len(self.times)))
        step = self.speed / fps  # simulated seconds per animation frame
        targets = np.arange(self.times[0], self.times[-1] + step, step)
        idx = np.searchsorted(self.times, targets, side="right") - 1
        return sorted(set(np.clip(idx, 0, len(self.times) - 1).tolist()) | {len(self.times) - 1})

    def duration_text(self) -> str:
        total = self.times[-1] - self.times[0]
        return f"whole run ≈ {total / self.speed:.0f} s" if self.speed else ""


def show_interactive(hist: SimulationHistory, start: int = -1, speed: float | None = None, **view_kw) -> None:
    """Viewer with a time slider; ←/→ step, space plays/pauses, +/− changes the playback speed."""
    from matplotlib.widgets import Slider

    view = TemperatureView(hist, **view_kw)
    view.fig.subplots_adjust(bottom=0.14)
    n = len(hist)
    s_ax = view.fig.add_axes([0.15, 0.04, 0.6, 0.03])
    slider = Slider(s_ax, "step", 1, n, valinit=(start % n) + 1, valstep=1)
    slider.on_changed(lambda v: (view.draw(int(v) - 1), view.fig.canvas.draw_idle()))

    player = Playback(hist)
    if speed is not None:
        player.speed = speed
    info = view.fig.text(0.80, 0.045, "", fontsize=8, color="0.3")

    def show_speed():
        info.set_text(f"{speed_label(player.speed)} (+/−)  {player.duration_text()}")
        view.fig.canvas.draw_idle()

    timer = view.fig.canvas.new_timer(interval=30)
    playing = {"on": False}

    def tick():
        i = int(slider.val) - 1
        if i >= n - 1:
            playing["on"] = False
            timer.stop()
            return
        j = player.next_frame(i)
        if j != i:
            slider.set_val(j + 1)
            view.fig.canvas.draw()  # draw now, so slow frames make the clock skip ahead

    timer.add_callback(tick)

    def on_key(event):
        if event.key == "right":
            slider.set_val(min(n, slider.val + 1))
        elif event.key == "left":
            slider.set_val(max(1, slider.val - 1))
        elif event.key in ("+", "-", "="):
            k = PLAYBACK_SPEEDS.index(player.speed)
            k = min(k + 1, len(PLAYBACK_SPEEDS) - 1) if event.key in ("+", "=") else max(k - 1, 0)
            player.speed = PLAYBACK_SPEEDS[k]
            player.start(int(slider.val) - 1)
            show_speed()
        elif event.key == " ":
            playing["on"] = not playing["on"]
            if playing["on"]:
                if int(slider.val) >= n:
                    slider.set_val(1)
                player.start(int(slider.val) - 1)
                timer.start()
            else:
                timer.stop()

    view.fig.canvas.mpl_connect("key_press_event", on_key)
    show_speed()
    view.connect_mouse()
    view.draw(int(slider.val) - 1)
    plt.show()
    view.close()


def _offscreen_figure() -> Figure:
    # not registered with pyplot, so saving files works from inside a GUI app too
    fig = Figure(figsize=(13, 6.2))
    FigureCanvasAgg(fig)
    return fig


def save_snapshot(hist: SimulationHistory, path: str | Path, frame: int = -1, dpi: int = 130, **view_kw) -> Path:
    view = TemperatureView(hist, fig=_offscreen_figure(), **view_kw)
    view.draw(frame % len(hist))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    view.fig.savefig(path, dpi=dpi, bbox_inches="tight")
    view.close()
    return path


def save_animation(hist: SimulationHistory, path: str | Path, fps: float = 3.0, dpi: int = 90,
                   frames: list[int] | None = None, **view_kw) -> Path:
    """GIF (Pillow) or MP4 (needs ffmpeg) depending on the extension; `frames` = snapshot indices (default all)."""
    view = TemperatureView(hist, fig=_offscreen_figure(), **view_kw)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.FFMpegWriter(fps=fps) if path.suffix.lower() == ".mp4" else animation.PillowWriter(fps=fps)
    anim = animation.FuncAnimation(view.fig, view.draw, frames=frames if frames is not None else len(hist),
                                   repeat=False, cache_frame_data=False)
    anim.save(path, writer=writer, dpi=dpi)
    view.close()
    return path


def _main() -> None:
    p = argparse.ArgumentParser(description="Visualize temperature field from a saved simulation history.")
    p.add_argument("history", type=Path, help=".npz written by full_simulation.py")
    p.add_argument("--gif", type=Path, help="save animation (.gif or .mp4) instead of opening the viewer")
    p.add_argument("--png", type=Path, help="save a single frame instead of opening the viewer")
    p.add_argument("--frame", type=int, default=-1, help="frame for --png / start frame for the viewer")
    p.add_argument("--fps", type=float, default=None,
                   help="animation frame rate (default: up to 10 matching --speed, else 3)")
    p.add_argument("--speed", type=float, default=None,
                   help="playback speed in × real print time (viewer start speed; with --gif: frames sampled at "
                        "this speed, skipping snapshots)")
    p.add_argument("--subdiv", type=int, default=8, help="sub-quads per longest element edge")
    p.add_argument("--cmap", default="turbo", help="matplotlib colormap (default: turbo without its near-black end)")
    p.add_argument("--gamma", type=float, default=0.5,
                   help="color scale exponent: <1 spreads colors over low temperatures, 1 = linear")
    p.add_argument("--z-scale", type=float, default=None, help="Z exaggeration (auto by default)")
    p.add_argument("--renderer", choices=("auto", "pyvista", "matplotlib"), default="auto",
                   help="3D panel: VTK on the GPU (pyvista, default when installed) or matplotlib (CPU)")
    p.add_argument("--t-range", type=float, nargs=2, metavar=("TMIN", "TMAX"),
                   help="fixed color scale in °C (default: min/max over the whole run)")
    args = p.parse_args()

    hist = SimulationHistory.load(args.history)
    kw = dict(subdiv=args.subdiv, cmap=args.cmap, z_scale=args.z_scale, t_range=args.t_range, gamma=args.gamma,
              renderer=args.renderer)
    if args.png:
        print(f"Saved: {save_snapshot(hist, args.png, frame=args.frame, **kw)}")
    if args.gif:
        fps, frames = args.fps or 3.0, None
        if args.speed:
            player = Playback(hist)
            player.speed = args.speed
            fps = args.fps or player.export_fps()
            frames = player.frames_for_export(fps)
        print(f"Saved: {save_animation(hist, args.gif, fps=fps, frames=frames, **kw)}")
    if not (args.png or args.gif):
        show_interactive(hist, start=args.frame, speed=args.speed, **kw)


if __name__ == "__main__":
    _main()
