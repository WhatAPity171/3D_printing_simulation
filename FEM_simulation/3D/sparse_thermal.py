"""
Sparse thermal FEM model for large structured HEX8 meshes.

Only the cells that the toolpath has activated exist: nodes and elements are created
lazily in activation order, so the build volume can have millions of cells while
memory scales with the printed material only.

All elements are identical boxes (width_x × width_y × width_z), so the element
conductivity/capacity matrices and the six face convection matrices are computed
once. Because elements are only ever added, the global H, C and P are updated
incrementally with each step's new elements (and the faces they cover or expose)
instead of being reassembled.

Per step (implicit Euler, same as the dense solver):
    (H + C/dt) T = (C/dt) T0 + P,   T = T_bed on bed nodes (z = 0)
Convection acts on element faces with no active neighbor, except the bottom face on the bed.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from gauss_legendre import GaussLegendreParams
from mes_classes_3D import FACE_NEIGHBOR, FACE_NODES, GlobalData, Grid, Surface

# opposite face for each face index (bottom<->top, right<->left, front<->back)
_OPPOSITE = [2, 3, 0, 1, 5, 4]
_FACE_NODES = np.array(FACE_NODES)
_HEX_OFFSETS = np.array(  # (dix, diy, diz) of the 8 HEX8 nodes, local order as in mes_classes_3D
    [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
)

# below this many unknowns a direct sparse solve is fast and exact; above, warm-started CG
_DIRECT_SOLVE_MAX = 20_000
_CG_RTOL = 1e-10


def box_element_matrices(wx: float, wy: float, wz: float, glob: GlobalData):
    """
    H (8×8 conduction), C (8×8 capacity) of one box element, and per face
    Hbc (6×8×8) and P (6×8) convection terms, using the same Gauss quadrature as Element.
    """
    univ = glob.elemUniv
    gauss = GaussLegendreParams(glob.npc)
    weights = [wx_ * wy_ * wz_ for wx_ in gauss.weights for wy_ in gauss.weights for wz_ in gauss.weights]
    detJ = wx * wy * wz / 8.0  # box: J = diag(wx/2, wy/2, wz/2)

    H = np.zeros((8, 8))
    C = np.zeros((8, 8))
    for i, w in enumerate(weights):
        grad = np.vstack((univ.dN_dE[i] * 2.0 / wx, univ.dN_dn[i] * 2.0 / wy, univ.dN_dZ[i] * 2.0 / wz))
        H += glob.conductivity * (grad.T @ grad) * detJ * w
        N = univ.N[i].reshape(8, 1)
        C += glob.density * glob.specificHeat * (N @ N.T) * detJ * w

    face_area = [wx * wy, wy * wz, wx * wy, wy * wz, wx * wz, wx * wz]
    Hbc = np.zeros((6, 8, 8))
    P = np.zeros((6, 8))
    for f in range(6):
        surf = Surface(f, glob)
        Hbc[f] = surf.Hbc * face_area[f] / 4.0
        P[f] = surf.P * face_area[f] / 4.0
    return H, C, Hbc, P


class _Growable:
    """Append-only numpy array with amortized O(1) growth."""

    def __init__(self, shape_tail=(), dtype=float, fill=0):
        self._a = np.full((1024, *shape_tail), fill, dtype=dtype)
        self._fill = fill
        self.n = 0

    def extend(self, rows) -> None:
        rows = np.asarray(rows, dtype=self._a.dtype)
        need = self.n + len(rows)
        if need > len(self._a):
            cap = max(need, 2 * len(self._a))
            grown = np.full((cap, *self._a.shape[1:]), self._fill, dtype=self._a.dtype)
            grown[: self.n] = self._a[: self.n]
            self._a = grown
        self._a[self.n:need] = rows
        self.n = need

    @property
    def view(self) -> np.ndarray:
        return self._a[: self.n]


class SparseThermalModel:
    """Active part of a structured HEX8 grid with incrementally assembled sparse H, C, P."""

    def __init__(self, grid: Grid, glob: GlobalData, t_ambient: float, t_bed: float):
        self.grid = grid
        self.wx, self.wy, self.wz = grid.width_x, grid.width_y, grid.width_z
        self.nx, self.ny = int(grid.nx), int(grid.ny)  # node counts (for global node ids)
        self.t_ambient = t_ambient
        self.t_bed = t_bed
        self.He, self.Ce, self.Hbc, self.Pbc = box_element_matrices(self.wx, self.wy, self.wz, glob)

        self._cell_elem: dict[tuple[int, int, int], int] = {}  # cell -> element index
        self._node_index: dict[int, int] = {}                   # global node id -> node index

        self.elem_cells = _Growable((3,), np.int64)
        self.elem_nodes = _Growable((8,), np.int64)
        self.node_xyz = _Growable((3,), float)
        self.T = _Growable((), float, fill=t_ambient)
        self.fixed = _Growable((), bool, fill=False)  # Dirichlet (bed) nodes

        self.H = sp.csr_matrix((0, 0))
        self.C = sp.csr_matrix((0, 0))
        self.P = _Growable((), float)

        self._pending: list[int] = []  # elements activated since the last assembly

    # --- topology -----------------------------------------------------------
    @property
    def n_elems(self) -> int:
        return self.elem_nodes.n

    @property
    def n_nodes(self) -> int:
        return self.T.n

    def is_active(self, cell: tuple[int, int, int]) -> bool:
        return cell in self._cell_elem

    def activate(self, cell: tuple[int, int, int], T_new: float) -> bool:
        """Activate a cell and set its 8 nodes to T_new (like apply_extrusion_temperature). False if already active."""
        if cell in self._cell_elem:
            return False
        ex, ey, ez = cell
        ids = []
        for dix, diy, diz in _HEX_OFFSETS:
            ix, iy, iz = ex + dix, ey + diy, ez + diz
            gid = (iz * self.ny + iy) * self.nx + ix
            k = self._node_index.get(gid)
            if k is None:
                k = self.n_nodes
                self._node_index[gid] = k
                self.node_xyz.extend([(ix * self.wx, iy * self.wy, iz * self.wz)])
                self.T.extend([T_new])
                self.fixed.extend([iz == 0])
                self.P.extend([0.0])
            else:
                self.T.view[k] = T_new
            ids.append(k)
        self._cell_elem[cell] = self.n_elems
        self._pending.append(self.n_elems)
        self.elem_cells.extend([cell])
        self.elem_nodes.extend([ids])
        return True

    # --- assembly -----------------------------------------------------------
    def _assemble_pending(self) -> None:
        """Add H, C of new elements, convection on faces they expose, minus faces they cover."""
        if not self._pending:
            return
        new = np.array(self._pending)
        new_set = set(self._pending)
        self._pending.clear()
        conn = self.elem_nodes.view

        rows, cols, h_vals, c_vals = [], [], [], []
        c_new = conn[new]
        rows.append(np.repeat(c_new, 8, axis=1).ravel())
        cols.append(np.tile(c_new, (1, 8)).ravel())
        h_vals.append(np.broadcast_to(self.He.ravel(), (len(new), 64)).ravel())
        c_vals.append(np.broadcast_to(self.Ce.ravel(), (len(new), 64)).ravel())

        faces: list[tuple[int, int, float]] = []  # (element, face, +1 add / -1 remove)
        for e in new:
            ex, ey, ez = self.elem_cells.view[e]
            for f, (dx, dy, dz) in enumerate(FACE_NEIGHBOR):
                if f == 0 and ez == 0:
                    continue  # bed contact: Dirichlet, no convection
                nb = self._cell_elem.get((ex + dx, ey + dy, ez + dz))
                if nb is None:
                    faces.append((e, f, 1.0))
                elif nb not in new_set:  # an older neighbor's face is now internal
                    faces.append((nb, _OPPOSITE[f], -1.0))

        if faces:
            fe, fi, sg = (np.array(v) for v in zip(*faces))
            loc = _FACE_NODES[fi]                            # (F, 4) local node ids
            gl = np.take_along_axis(conn[fe], loc, axis=1)   # (F, 4) node indices
            sub = self.Hbc[fi[:, None, None], loc[:, :, None], loc[:, None, :]]  # (F, 4, 4)
            rows.append(np.repeat(gl, 4, axis=1).ravel())
            cols.append(np.tile(gl, (1, 4)).ravel())
            h_vals.append((sub * sg[:, None, None]).ravel())
            c_vals.append(np.zeros(sub.size))
            p_sub = np.take_along_axis(self.Pbc[fi], loc, axis=1) * sg[:, None]
            np.add.at(self.P.view, gl.ravel(), p_sub.ravel())

        n = self.n_nodes
        r, c = np.concatenate(rows), np.concatenate(cols)
        dH = sp.csr_matrix((np.concatenate(h_vals), (r, c)), shape=(n, n))
        dC = sp.csr_matrix((np.concatenate(c_vals), (r, c)), shape=(n, n))
        self.H.resize((n, n))
        self.C.resize((n, n))
        self.H = (self.H + dH).tocsr()
        self.C = (self.C + dC).tocsr()

    # --- time step ----------------------------------------------------------
    def step(self, dt: float) -> np.ndarray:
        """Advance by dt (implicit Euler) and return nodal temperatures of all active nodes."""
        self._assemble_pending()
        T0 = self.T.view
        fixed = self.fixed.view

        A = (self.H + self.C * (1.0 / dt)).tocsr()
        b = self.C @ T0 * (1.0 / dt) + self.P.view

        # eliminate bed nodes: A_ff x_f = b_f - A_fd T_bed
        x_fixed = np.where(fixed, self.t_bed, 0.0)
        free = np.flatnonzero(~fixed)
        rhs = (b - A @ x_fixed)[free]
        A_ff = A[free][:, free]

        if len(free) <= _DIRECT_SOLVE_MAX:
            x_free = spla.spsolve(A_ff.tocsc(), rhs)
        else:
            diag = A_ff.diagonal()
            M = sp.diags(1.0 / diag)
            x_free, info = spla.cg(A_ff, rhs, x0=T0[free], rtol=_CG_RTOL, maxiter=5000, M=M)
            if info != 0:
                raise RuntimeError(f"CG did not converge (info={info}, n={len(free)})")

        T = np.where(fixed, self.t_bed, 0.0)
        T[free] = x_free
        self.T.view[:] = T
        return T

    # --- export ---------------------------------------------------------------
    def nodes_of(self, elem_ids) -> np.ndarray:
        return np.unique(self.elem_nodes.view[np.asarray(elem_ids, dtype=np.int64)])

    def memory_mb(self) -> float:
        mats = sum(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes for m in (self.H, self.C))
        return mats / 1e6
