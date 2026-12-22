"""
Sparse thermal FEM model for large structured HEX8 meshes.

Only the cells that the toolpath has activated exist: nodes and elements are created
lazily in activation order, so the build volume can have millions of cells while
memory scales with the printed material only.

All elements are identical boxes (width_x × width_y × width_z), so the element
conductivity/capacity matrices and the six face convection matrices are computed
once. Because elements are only ever added, the global matrices are updated
incrementally with each step's new elements (and the faces they cover or expose)
instead of being reassembled.

Per step (implicit Euler, same as the dense solver):
    (H + C/dt) T = (C/dt) T0 + P,   T = T_bed on bed nodes (z = 0)
Convection acts on element faces with no active neighbor, except the bottom face on the bed.

Memory layout:
- cell -> element and grid node -> node lookups are int32 arrays over the whole grid,
  allocated with np.zeros so the OS only backs the pages that get touched;
- only the reduced system is stored: H_ff, C_ff (free × free) and the coupling
  H_fd, C_fd (free × bed nodes); bed rows are never needed;
- (H + C/dt) is never formed for large systems on the CPU: CG applies H and C separately.

GPU (optional, CuPy): once the system exceeds _GPU_MIN_UNKNOWNS, H_ff and C_ff move to the
GPU for good (the CPU copies are dropped) and each step only uploads the small per-step
deltas. The right-hand side and CG run on the GPU; A = H + C/dt is formed only when it
fits in free VRAM, otherwise CG applies H and C separately. CuPy's memory pool is emptied
after every step, because matrix sizes change each step and cached blocks would otherwise
pile up (on Windows the overflow spills into system RAM).
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .gauss_legendre import GaussLegendreParams
from .mes_classes_3d import FACE_NEIGHBOR, FACE_NODES, GlobalData, Grid, Surface

# opposite face for each face index (bottom<->top, right<->left, front<->back)
_OPPOSITE = np.array([2, 3, 0, 1, 5, 4])
_FACE_NODES = np.array(FACE_NODES)
_FACE_NEIGHBOR = np.array(FACE_NEIGHBOR)
_HEX_OFFSETS = np.array(  # (dix, diy, diz) of the 8 HEX8 nodes, local order as in mes_classes_3d
    [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
)

# below this many unknowns a direct sparse solve is fast and exact; above, warm-started CG
# (3D fill-in makes the direct solve slow quickly: 0.6 s at 9.6k unknowns vs 0.01 s for CG)
_DIRECT_SOLVE_MAX = 1_000
_CG_RTOL = 1e-10
# GPU CG pays off above roughly this many unknowns (measured on an RTX 2060 SUPER)
_GPU_MIN_UNKNOWNS = 100_000

_cupy = None


def gpu_modules():
    """(cupy, cupyx.scipy.sparse, cupyx.scipy.sparse.linalg) or None if CuPy/GPU is not usable."""
    global _cupy
    if _cupy is None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # "CUDA path could not be detected" with pip CUDA libs
                import cupy as cp
                import cupyx.scipy.sparse as csp
                import cupyx.scipy.sparse.linalg as cla
            cp.cuda.runtime.getDeviceCount()
            _cupy = (cp, csp, cla)
        except Exception:
            _cupy = False
    return _cupy or None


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
            cap = max(need, int(1.5 * len(self._a)))
            grown = np.full((cap, *self._a.shape[1:]), self._fill, dtype=self._a.dtype)
            grown[: self.n] = self._a[: self.n]
            self._a = grown
        self._a[self.n:need] = rows
        self.n = need

    @property
    def view(self) -> np.ndarray:
        return self._a[: self.n]

    @property
    def nbytes(self) -> int:
        return self._a.nbytes


def _grow(m: sp.csr_matrix, shape: tuple[int, int]) -> sp.csr_matrix:
    m.resize(shape)
    return m


def _grow_gpu(m, shape: tuple[int, int]):
    """Pad a square cupyx CSR matrix with empty rows/columns (new nodes)."""
    cp, csp, _ = gpu_modules()
    extra = shape[0] - m.shape[0]
    if extra <= 0:
        return m
    indptr = cp.concatenate([m.indptr, cp.full(extra, m.indptr[-1], dtype=m.indptr.dtype)])
    return csp.csr_matrix((m.data, m.indices, indptr), shape=shape)


def _gpu_nbytes(m) -> int:
    return int(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes)


class SparseThermalModel:
    """Active part of a structured HEX8 grid with an incrementally assembled reduced system."""

    def __init__(self, grid: Grid, glob: GlobalData, t_ambient: float, t_bed: float, device: str = "auto"):
        """device: "cpu", "gpu" (CuPy, error if unavailable) or "auto" (GPU when available)."""
        self.grid = grid
        self.wx, self.wy, self.wz = grid.width_x, grid.width_y, grid.width_z
        self.nx, self.ny, self.nz = int(grid.nx), int(grid.ny), int(grid.nz)  # node counts
        self.t_ambient = t_ambient
        self.t_bed = t_bed
        self.He, self.Ce, self.Hbc, self.Pbc = box_element_matrices(self.wx, self.wy, self.wz, glob)

        # index + 1 of the element / node at each grid cell / grid node, 0 = not active
        self._cell_map = np.zeros((self.nx - 1) * (self.ny - 1) * (self.nz - 1), dtype=np.int32)
        self._node_map = np.zeros(self.nx * self.ny * self.nz, dtype=np.int32)

        self.elem_cells = _Growable((3,), np.int32)
        self.elem_nodes = _Growable((8,), np.int32)
        self.node_xyz = _Growable((3,), np.float32)
        self.T = _Growable((), float, fill=t_ambient)
        self.fixed = _Growable((), bool, fill=False)   # Dirichlet (bed) nodes
        self.dof = _Growable((), np.int32)             # index among free or among fixed nodes
        self.free_nodes = _Growable((), np.int32)      # free dof -> node
        self.fixed_nodes = _Growable((), np.int32)     # fixed dof -> node

        self.H_ff = sp.csr_matrix((0, 0))
        self.C_ff = sp.csr_matrix((0, 0))
        self.H_fd = sp.csr_matrix((0, 0))
        self.C_fd = sp.csr_matrix((0, 0))
        self.P_f = _Growable((), float)

        self._assembled = 0  # elements [0, _assembled) are in the matrices

        device = device.lower()
        if device not in ("auto", "cpu", "gpu"):
            raise ValueError(f"device must be auto/cpu/gpu, got {device!r}")
        if device == "gpu" and gpu_modules() is None:
            raise RuntimeError("SOLVER_DEVICE gpu requested, but CuPy / CUDA GPU is not available.")
        self.use_gpu = device != "cpu" and gpu_modules() is not None
        self._gH = self._gC = None  # H_ff, C_ff on the GPU after the switch (CPU copies are dropped)

        # cumulative timings and CG iterations, for reporting
        self.stats = {"assemble_s": 0.0, "solve_s": 0.0, "cg_iters": 0, "last_iters": 0}

    # --- topology -----------------------------------------------------------
    @property
    def n_elems(self) -> int:
        return self.elem_nodes.n

    @property
    def n_nodes(self) -> int:
        return self.T.n

    def _cell_id(self, cells: np.ndarray) -> np.ndarray:
        c = cells.astype(np.int64)
        return (c[:, 2] * (self.ny - 1) + c[:, 1]) * (self.nx - 1) + c[:, 0]

    def activate_cells(self, cells, T_new) -> np.ndarray:
        """
        Activate cells in the given order; each new element sets its 8 nodes to its T_new
        (a later element wins on shared nodes, like apply_extrusion_temperature).
        Returns the indices of the newly created elements.
        """
        cells = np.asarray(cells, dtype=np.int64).reshape(-1, 3)
        T_new = np.asarray(T_new, dtype=float)
        if not len(cells):
            return np.zeros(0, dtype=np.int64)
        gid = self._cell_id(cells)
        _, first = np.unique(gid, return_index=True)
        first.sort()                                   # first occurrence, in path order
        first = first[self._cell_map[gid[first]] == 0]
        if not len(first):
            return np.zeros(0, dtype=np.int64)
        new_cells, new_T, new_gid = cells[first], T_new[first], gid[first]

        e0, m = self.n_elems, len(first)
        self._cell_map[new_gid] = np.arange(e0 + 1, e0 + m + 1, dtype=np.int32)

        # grid nodes of the new elements; create the ones not seen yet, in first-use order
        nidx = new_cells[:, None, :] + _HEX_OFFSETS[None, :, :]                  # (m, 8, 3)
        ngid = ((nidx[..., 2] * self.ny + nidx[..., 1]) * self.nx + nidx[..., 0]).ravel()
        unseen = ngid[self._node_map[ngid] == 0]
        if len(unseen):
            _, f = np.unique(unseen, return_index=True)
            created = unseen[np.sort(f)]
            n0, k = self.n_nodes, len(created)
            self._node_map[created] = np.arange(n0 + 1, n0 + k + 1, dtype=np.int32)
            iz, rem = np.divmod(created, self.nx * self.ny)
            iy, ix = np.divmod(rem, self.nx)
            is_fixed = iz == 0
            dof = np.empty(k, dtype=np.int32)
            dof[is_fixed] = self.fixed_nodes.n + np.arange(is_fixed.sum())
            dof[~is_fixed] = self.free_nodes.n + np.arange((~is_fixed).sum())
            nodes = np.arange(n0, n0 + k, dtype=np.int32)
            self.node_xyz.extend(np.stack([ix * self.wx, iy * self.wy, iz * self.wz], axis=1))
            self.T.extend(np.full(k, self.t_ambient))
            self.fixed.extend(is_fixed)
            self.dof.extend(dof)
            self.fixed_nodes.extend(nodes[is_fixed])
            self.free_nodes.extend(nodes[~is_fixed])
            self.P_f.extend(np.zeros((~is_fixed).sum()))

        conn = (self._node_map[ngid] - 1).reshape(m, 8)
        self.elem_cells.extend(new_cells)
        self.elem_nodes.extend(conn)

        # nodal temperature: the last new element touching a node wins
        flat, vals = conn.ravel(), np.repeat(new_T, 8)
        _, last_rev = np.unique(flat[::-1], return_index=True)
        last = len(flat) - 1 - last_rev
        self.T.view[flat[last]] = vals[last]
        return np.arange(e0, e0 + m)

    # --- assembly -----------------------------------------------------------
    def _assemble_new(self) -> None:
        """Add H, C of new elements, convection on faces they expose, minus faces they cover."""
        e_first, e_end = self._assembled, self.n_elems
        if e_first == e_end:
            return
        t0 = time.perf_counter()
        self._assembled = e_end
        conn = self.elem_nodes.view
        new = np.arange(e_first, e_end)
        m = len(new)

        rows = [np.repeat(conn[new], 8, axis=1).ravel()]
        cols = [np.tile(conn[new], (1, 8)).ravel()]
        h_vals = [np.broadcast_to(self.He.ravel(), (m, 64)).ravel()]
        c_vals = [np.broadcast_to(self.Ce.ravel(), (m, 64)).ravel()]

        # faces: +Hbc where the neighbor cell is empty, -Hbc on older neighbors that got covered
        cells = self.elem_cells.view[new].astype(np.int64)
        fe, fi, sg = [], [], []
        for f in range(6):
            nb = cells + _FACE_NEIGHBOR[f]
            inside = np.all((nb >= 0) & (nb < [self.nx - 1, self.ny - 1, self.nz - 1]), axis=1)
            nb_elem = np.full(m, -1, dtype=np.int64)
            nb_elem[inside] = self._cell_map[self._cell_id(nb[inside])].astype(np.int64) - 1
            exposed = nb_elem < 0
            if f == 0:
                exposed &= cells[:, 2] > 0  # bed contact: Dirichlet, no convection
            covered = (nb_elem >= 0) & (nb_elem < e_first)
            fe += [new[exposed], nb_elem[covered]]
            fi += [np.full(exposed.sum(), f), np.full(covered.sum(), _OPPOSITE[f])]
            sg += [np.ones(exposed.sum()), -np.ones(covered.sum())]
        fe, fi, sg = np.concatenate(fe), np.concatenate(fi), np.concatenate(sg)
        if len(fe):
            loc = _FACE_NODES[fi]                            # (F, 4) local node ids
            gl = np.take_along_axis(conn[fe], loc, axis=1)   # (F, 4) node indices
            sub = self.Hbc[fi[:, None, None], loc[:, :, None], loc[:, None, :]] * sg[:, None, None]
            rows.append(np.repeat(gl, 4, axis=1).ravel())
            cols.append(np.tile(gl, (1, 4)).ravel())
            h_vals.append(sub.ravel())
            c_vals.append(np.zeros(sub.size))
            p = (np.take_along_axis(self.Pbc[fi], loc, axis=1) * sg[:, None]).ravel()
            pr = gl.ravel()
            keep = ~self.fixed.view[pr]
            np.add.at(self.P_f.view, self.dof.view[pr[keep]], p[keep])

        r, c = np.concatenate(rows), np.concatenate(cols)
        h, cv = np.concatenate(h_vals), np.concatenate(c_vals)
        del rows, cols, h_vals, c_vals
        fixed, dof = self.fixed.view, self.dof.view
        rf, cf = fixed[r], fixed[c]
        nf, nd = self.free_nodes.n, self.fixed_nodes.n

        ff = ~rf & ~cf
        fd = ~rf & cf
        ri, ci = dof[r], dof[c]
        dH = sp.csr_matrix((h[ff], (ri[ff], ci[ff])), shape=(nf, nf))
        dC = sp.csr_matrix((cv[ff], (ri[ff], ci[ff])), shape=(nf, nf))
        if self._gH is not None:  # matrices live on the GPU: send only the deltas
            cp, csp, _ = gpu_modules()
            self._gH = _grow_gpu(self._gH, (nf, nf)) + csp.csr_matrix(dH)
            self._gC = _grow_gpu(self._gC, (nf, nf)) + csp.csr_matrix(dC)
            cp.get_default_memory_pool().free_all_blocks()
        else:
            self.H_ff = _grow(self.H_ff, (nf, nf)) + dH
            self.C_ff = _grow(self.C_ff, (nf, nf)) + dC
        self.H_fd = _grow(self.H_fd, (nf, nd)) + sp.csr_matrix((h[fd], (ri[fd], ci[fd])), shape=(nf, nd))
        self.C_fd = _grow(self.C_fd, (nf, nd)) + sp.csr_matrix((cv[fd], (ri[fd], ci[fd])), shape=(nf, nd))
        self.stats["assemble_s"] += time.perf_counter() - t0

    # --- time step ----------------------------------------------------------
    def step(self, dt: float) -> np.ndarray:
        """Advance by dt (implicit Euler) and return nodal temperatures of all active nodes."""
        self._assemble_new()
        T = self.T.view
        free, fixed = self.free_nodes.view, self.fixed_nodes.view
        inv_dt = 1.0 / dt
        n = len(free)
        if self.use_gpu and self._gH is None and n >= _GPU_MIN_UNKNOWNS:
            self._move_to_gpu()

        # (H_ff + C_ff/dt) x = C_ff/dt T0_f + P_f - H_fd T_bed + C_fd/dt (T0_d - T_bed)
        Tf0 = T[free]
        rest = self.P_f.view.copy()  # everything except the C_ff term (small, on the CPU)
        if len(fixed):
            rest -= self.H_fd @ np.full(len(fixed), self.t_bed)
            rest += (self.C_fd @ (T[fixed] - self.t_bed)) * inv_dt

        t0 = time.perf_counter()
        iters = 0
        if self._gH is not None:
            x, iters = self._cg_gpu(rest, Tf0, inv_dt)
        elif n <= _DIRECT_SOLVE_MAX:
            rhs = (self.C_ff @ Tf0) * inv_dt + rest
            x = spla.spsolve((self.H_ff + self.C_ff * inv_dt).tocsc(), rhs) if n else rhs
        else:
            H, C = self.H_ff, self.C_ff
            rhs = (C @ Tf0) * inv_dt + rest
            count = [0]  # matvecs ~ iterations (a CG callback slows scipy down a lot)

            def matvec(v):
                count[0] += 1
                return H @ v + (C @ v) * inv_dt

            A = spla.LinearOperator((n, n), matvec=matvec, dtype=float)
            M = sp.diags(1.0 / (H.diagonal() + C.diagonal() * inv_dt))
            x, info = spla.cg(A, rhs, x0=Tf0, rtol=_CG_RTOL, maxiter=5000, M=M)
            if info != 0:
                raise RuntimeError(f"CG did not converge (info={info}, n={n})")
            iters = count[0]
        self.stats["solve_s"] += time.perf_counter() - t0
        self.stats["cg_iters"] += iters
        self.stats["last_iters"] = iters

        T[free] = x
        T[fixed] = self.t_bed
        return T

    def _move_to_gpu(self) -> None:
        """Upload H_ff, C_ff once; from now on only deltas are sent and the CPU copies are freed."""
        cp, csp, _ = gpu_modules()
        self._gH = csp.csr_matrix(self.H_ff)
        self._gC = csp.csr_matrix(self.C_ff)
        self.H_ff = self.C_ff = None

    def _cg_gpu(self, rest: np.ndarray, x0: np.ndarray, inv_dt: float) -> tuple[np.ndarray, int]:
        cp, csp, cla = gpu_modules()
        H, C = self._gH, self._gC
        x0_g = cp.asarray(x0)
        rhs = C @ x0_g
        rhs *= inv_dt
        rhs += cp.asarray(rest)
        M = csp.diags(1.0 / (H.diagonal() + C.diagonal() * inv_dt))

        # A = H + C/dt needs room for a scaled C and the sum; otherwise apply H and C separately
        free_vram, _ = cp.cuda.runtime.memGetInfo()
        A = H + C * inv_dt if free_vram > 2.5 * _gpu_nbytes(C) else None
        count = [0]

        def matvec(v):
            count[0] += 1
            if A is not None:
                return A @ v
            y = C @ v
            y *= inv_dt
            y += H @ v
            return y

        op = cla.LinearOperator(H.shape, matvec=matvec, dtype=H.dtype)
        x, info = cla.cg(op, rhs, x0=x0_g, rtol=_CG_RTOL, maxiter=5000, M=M)
        if info != 0:
            raise RuntimeError(f"GPU CG did not converge (info={info}, n={H.shape[0]})")
        x = cp.asnumpy(x)
        A = M = op = rhs = x0_g = None  # release device arrays (A is also held by the matvec closure)
        cp.get_default_memory_pool().free_all_blocks()
        return x, count[0]

    def gpu_mb(self) -> float:
        """Device memory held by the GPU copies of H_ff and C_ff, in MB."""
        if self._gH is None:
            return 0.0
        return (_gpu_nbytes(self._gH) + _gpu_nbytes(self._gC)) / 1e6

    # --- export ---------------------------------------------------------------
    def nodes_of(self, elem_ids) -> np.ndarray:
        return np.unique(self.elem_nodes.view[np.asarray(elem_ids, dtype=np.int64)])

    def memory_mb(self) -> float:
        """Matrices + per-node/per-element arrays (allocated capacity), in MB."""
        mats = sum(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes
                   for m in (self.H_ff, self.C_ff, self.H_fd, self.C_fd) if m is not None)
        arrays = sum(g.nbytes for g in (self.elem_cells, self.elem_nodes, self.node_xyz, self.T, self.fixed,
                                        self.dof, self.free_nodes, self.fixed_nodes, self.P_f))
        return (mats + arrays) / 1e6
