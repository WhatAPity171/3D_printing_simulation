"""
GPU 3D view of the printed part with PyVista/VTK (optional dependency).

The visible element faces become one VTK surface whose points are the FEM nodes, so the
nodal temperatures are interpolated across every face by the graphics card. VTK renders
off screen and the image is placed in a matplotlib axes, which keeps the rest of the figure
(top view, colorbar, title) and the PNG/GIF export unchanged.
"""
from __future__ import annotations

import warnings

import numpy as np
from matplotlib import colors

from .mes_classes_3d import FACE_NODES
from .simulation_history import SimulationHistory, Snapshot

_FACE_NODES = np.array(FACE_NODES)
_MAX_EDGES = 5_000  # element outlines only on small meshes

_pyvista = None


def pyvista_module():
    """The pyvista module, or None when PyVista/VTK is not installed or cannot render."""
    global _pyvista
    if _pyvista is None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                import pyvista as pv
            _pyvista = pv
        except Exception:
            _pyvista = False
    return _pyvista or None


class PyVistaView3D:
    """Off-screen VTK scene of the active part; geometry is rebuilt only when new elements appear."""

    def __init__(self, hist: SimulationHistory, cmap: colors.Colormap, norm: colors.Normalize,
                 origin: np.ndarray, extent: np.ndarray, z_scale: float, faces_fn):
        pv = pyvista_module()
        self.pv = pv
        self.hist = hist
        self.z_scale = z_scale
        self._faces_fn = faces_fn  # (elem_cells, n_active) -> (element ids, face ids)
        self.clim = (float(norm.vmin), float(norm.vmax))
        # linear VTK lookup table that reproduces the (possibly nonlinear) matplotlib norm
        self.lut = colors.ListedColormap(cmap(norm(np.linspace(*self.clim, 256))))

        self.pl = pv.Plotter(off_screen=True, window_size=(800, 600))
        self.pl.set_background("white")
        self.pl.enable_anti_aliasing("ssaa")

        lx, ly, lz = extent
        self.center = np.array([origin[0] + lx / 2, origin[1] + ly / 2, lz * z_scale / 2])
        self.radius = 0.5 * np.linalg.norm([lx, ly, lz * z_scale])
        bed = pv.Plane(center=(self.center[0], self.center[1], 0.0), direction=(0, 0, 1),
                       i_size=lx, j_size=ly)
        self.pl.add_mesh(bed, color=(0.82, 0.82, 0.86), opacity=0.5, lighting=False)

        self._n_active = -1
        self._used = None   # node indices (into hist.nodes) of the surface points
        self._mesh = None
        self._actor = None
        self._nozzle_actor = None
        self.elev, self.azim, self.zoom = 28.0, -60.0, 1.0

    def set_frame(self, snap: Snapshot, T: np.ndarray) -> None:
        if snap.n_active != self._n_active:
            self._build_surface(snap.n_active)
        if self._mesh is not None:
            self._mesh.point_data["T"][:] = np.clip(T[self._used], *self.clim)
            self._mesh.Modified()
        self._set_nozzle(snap.nozzle)

    def _build_surface(self, n_active: int) -> None:
        pv = self.pv
        e_idx, f_idx = self._faces_fn(self.hist.elem_cells, n_active)
        if self._actor is not None:
            self.pl.remove_actor(self._actor)
            self._actor = self._mesh = None
        self._n_active = n_active
        if not len(e_idx):
            return
        quads = self.hist.elem_nodes[e_idx[:, None], _FACE_NODES[f_idx]]       # (F, 4) node ids
        used, inv = np.unique(quads, return_inverse=True)
        pts = self.hist.nodes[used].astype(float)
        pts[:, 2] *= self.z_scale
        cells = np.column_stack([np.full(len(quads), 4), inv.reshape(-1, 4)]).ravel()
        mesh = pv.PolyData(pts, faces=cells)
        mesh.point_data["T"] = np.zeros(len(used))
        self._used, self._mesh = used, mesh
        edges = len(quads) <= _MAX_EDGES
        self._actor = self.pl.add_mesh(
            mesh, scalars="T", cmap=self.lut, clim=self.clim, interpolate_before_map=True,
            show_scalar_bar=False, show_edges=edges, edge_color=(0.2, 0.2, 0.2), line_width=0.5,
            ambient=0.45, diffuse=0.6, specular=0.0,  # mild shading, colors stay close to the colorbar
        )

    def _set_nozzle(self, nozzle: np.ndarray) -> None:
        if self._nozzle_actor is not None:
            self.pl.remove_actor(self._nozzle_actor)
            self._nozzle_actor = None
        if not np.all(np.isfinite(nozzle)):
            return
        base = np.array([nozzle[0], nozzle[1], nozzle[2] * self.z_scale])
        tip = self.pv.Line(base, base + [0, 0, 0.25 * self.radius])
        self._nozzle_actor = self.pl.add_mesh(tip, color="deepskyblue", line_width=4, lighting=False)

    def set_camera(self, elev: float | None = None, azim: float | None = None, zoom: float | None = None) -> None:
        if elev is not None:
            self.elev = float(np.clip(elev, -89.0, 89.0))
        if azim is not None:
            self.azim = float(azim)
        if zoom is not None:
            self.zoom = float(np.clip(zoom, 0.2, 20.0))

    def render(self, width: int, height: int) -> np.ndarray:
        """RGB image (height, width, 3) of the scene with the current camera."""
        self.pl.window_size = (max(64, int(width)), max(64, int(height)))
        el, az = np.radians(self.elev), np.radians(self.azim)
        direction = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        cam = self.pl.camera
        cam.focal_point = self.center
        cam.position = self.center + direction * 3.2 * self.radius / self.zoom
        cam.up = (0.0, 0.0, 1.0)
        cam.view_angle = 30.0
        self.pl.renderer.ResetCameraClippingRange()
        self.pl.render()
        return self.pl.screenshot(return_img=True)

    def close(self) -> None:
        if self.pl is not None:
            self.pl.close()
            self.pl = None
