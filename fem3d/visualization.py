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


def _cell_keys(cells: np.ndarray, dims: np.ndarray) -> np.ndarray:
    """Unique int64 key per (ex, ey, ez); cells are shifted by 1 so neighbors at -1 stay valid."""
    c = cells + 1
    return (c[:, 2] * dims[1] + c[:, 1]) * dims[0] + c[:, 0]


def exterior_faces(elem_cells: np.ndarray, n_active: int, skip_bed: bool = True) -> list[tuple[int, int]]:
    """(element index, face index) of faces of elements [0, n_active) without an active neighbor."""
    cells = elem_cells[:n_active]
    if not len(cells):
        return []
    dims = cells.max(axis=0) + 3
    keys = np.sort(_cell_keys(cells, dims))
    out_e, out_f = [], []
    for f, d in enumerate(FACE_NEIGHBOR):
        nb = _cell_keys(cells + np.array(d), dims)
        pos = np.minimum(np.searchsorted(keys, nb), len(keys) - 1)
        free = keys[pos] != nb
        if skip_bed and f == 0:
            free &= cells[:, 2] > 0  # bottom faces lying on the bed are never visible
        idx = np.flatnonzero(free)
        out_e.append(idx)
        out_f.append(np.full(len(idx), f))
    e, f = np.concatenate(out_e), np.concatenate(out_f)
    order = np.lexsort((f, e))
    return list(zip(e[order].tolist(), f[order].tolist()))


def interpolated_face_quads(
    hist: SimulationHistory, T: np.ndarray, faces: list[tuple[int, int]], subdiv: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Split each face into sub-quads (count proportional to edge length) and
    bilinearly interpolate T at each sub-quad center.
    Returns quads (Q, 4, 3) and their temperatures (Q,).
    """
    if not faces:
        return np.zeros((0, 4, 3)), np.zeros(0)

    e_idx = np.array([e for e, _ in faces])
    f_idx = np.array([f for _, f in faces])
    corner_ids = hist.elem_nodes[e_idx[:, None], _FACE_NODES[f_idx]]  # (F, 4)
    P = hist.nodes[corner_ids]                                        # (F, 4, 3)
    Tc = T[corner_ids]                                                # (F, 4)

    # keep big meshes drawable: at most ~_MAX_QUADS sub-quads in total
    subdiv = max(1, min(subdiv, int(np.sqrt(_MAX_QUADS / len(faces)))))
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
    ):
        """Pass `fig` to draw into an existing Figure (e.g. embedded in a Tk window)."""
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
        self.ax3d = self.fig.add_subplot(gs[0, 0], projection="3d")
        self.ax2d = self.fig.add_subplot(gs[0, 1])
        cax = self.fig.add_subplot(gs[0, 2])
        self.fig.colorbar(cm.ScalarMappable(norm=self.norm, cmap=self.cmap), cax=cax, label="Temperature [°C]")
        self.ax3d.view_init(elev=28, azim=-60)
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
        if len(quads):
            rgba = _shade(self.cmap(self.norm(self._clip(temps))), quads)
            # edges in the face color hide anti-aliasing seams between sub-quads
            ax.add_collection3d(Poly3DCollection(quads, facecolors=rgba, edgecolors=rgba, linewidths=0.3))
        if self.show_edges and 0 < len(faces) <= _MAX_EDGES:
            e_idx = np.array([e for e, _ in faces])
            f_idx = np.array([f for _, f in faces])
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


def show_interactive(hist: SimulationHistory, start: int = -1, **view_kw) -> None:
    """Viewer with a time slider; ←/→ step, space plays/pauses."""
    from matplotlib.widgets import Slider

    view = TemperatureView(hist, **view_kw)
    view.fig.subplots_adjust(bottom=0.14)
    n = len(hist)
    s_ax = view.fig.add_axes([0.15, 0.04, 0.6, 0.03])
    slider = Slider(s_ax, "step", 1, n, valinit=(start % n) + 1, valstep=1)
    slider.on_changed(lambda v: (view.draw(int(v) - 1), view.fig.canvas.draw_idle()))

    timer = view.fig.canvas.new_timer(interval=400)

    def tick():
        slider.set_val(slider.val % n + 1)

    timer.add_callback(tick)
    playing = {"on": False}

    def on_key(event):
        if event.key == "right":
            slider.set_val(min(n, slider.val + 1))
        elif event.key == "left":
            slider.set_val(max(1, slider.val - 1))
        elif event.key == " ":
            playing["on"] = not playing["on"]
            (timer.start if playing["on"] else timer.stop)()

    view.fig.canvas.mpl_connect("key_press_event", on_key)
    view.draw(int(slider.val) - 1)
    plt.show()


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
    return path


def save_animation(hist: SimulationHistory, path: str | Path, fps: float = 3.0, dpi: int = 90, **view_kw) -> Path:
    """GIF (Pillow) or MP4 (needs ffmpeg) depending on the extension."""
    view = TemperatureView(hist, fig=_offscreen_figure(), **view_kw)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.FFMpegWriter(fps=fps) if path.suffix.lower() == ".mp4" else animation.PillowWriter(fps=fps)
    anim = animation.FuncAnimation(view.fig, view.draw, frames=len(hist), repeat=False)
    anim.save(path, writer=writer, dpi=dpi)
    return path


def _main() -> None:
    p = argparse.ArgumentParser(description="Visualize temperature field from a saved simulation history.")
    p.add_argument("history", type=Path, help=".npz written by full_simulation.py")
    p.add_argument("--gif", type=Path, help="save animation (.gif or .mp4) instead of opening the viewer")
    p.add_argument("--png", type=Path, help="save a single frame instead of opening the viewer")
    p.add_argument("--frame", type=int, default=-1, help="frame for --png / start frame for the viewer")
    p.add_argument("--fps", type=float, default=3.0)
    p.add_argument("--subdiv", type=int, default=8, help="sub-quads per longest element edge")
    p.add_argument("--cmap", default="turbo", help="matplotlib colormap (default: turbo without its near-black end)")
    p.add_argument("--gamma", type=float, default=0.5,
                   help="color scale exponent: <1 spreads colors over low temperatures, 1 = linear")
    p.add_argument("--z-scale", type=float, default=None, help="Z exaggeration (auto by default)")
    p.add_argument("--t-range", type=float, nargs=2, metavar=("TMIN", "TMAX"),
                   help="fixed color scale in °C (default: min/max over the whole run)")
    args = p.parse_args()

    hist = SimulationHistory.load(args.history)
    kw = dict(subdiv=args.subdiv, cmap=args.cmap, z_scale=args.z_scale, t_range=args.t_range, gamma=args.gamma)
    if args.png:
        print(f"Saved: {save_snapshot(hist, args.png, frame=args.frame, **kw)}")
    if args.gif:
        print(f"Saved: {save_animation(hist, args.gif, fps=args.fps, **kw)}")
    if not (args.png or args.gif):
        show_interactive(hist, start=args.frame, **kw)


if __name__ == "__main__":
    _main()
