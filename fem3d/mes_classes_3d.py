from .gauss_legendre import *
import numpy as np

# Node numbering for the HEX8 element (locally ξ,η,ζ ∈ [-1,1]):
#        8 ------- 7
#       /|        /|
#      / |       / |
#     5 ------- 6  |
#     |  4 -----|--3
#     | /       | /
#     |/        |/
#     1 ------- 2
# 1:(-1,-1,-1) 2:(1,-1,-1) 3:(1,1,-1) 4:(-1,1,-1)
# 5:(-1,-1, 1) 6:(1,-1, 1) 7:(1,1, 1) 8:(-1,1, 1)
HEX_SIGNS = [
    (-1, -1, -1),
    ( 1, -1, -1),
    ( 1,  1, -1),
    (-1,  1, -1),
    (-1, -1,  1),
    ( 1, -1,  1),
    ( 1,  1,  1),
    (-1,  1,  1),
]

# 0-based node indices on the faces (CCW order looking outward)
FACE_NODES = [
    [0, 1, 2, 3],  # 0 bottom  ζ = -1 → neighbor ez-1
    [1, 2, 6, 5],  # 1 right  ξ = +1 → neighbor ex+1
    [4, 5, 6, 7],  # 2 top  ζ = +1 → neighbor ez+1
    [0, 3, 7, 4],  # 3 left   ξ = -1 → neighbor ex-1
    [0, 1, 5, 4],  # 4 front  η = -1 → neighbor ey-1
    [3, 2, 6, 7],  # 5 back    η = +1 → neighbor ey+1
]

# neighbor cell offset (dex, dey, dez) for each face
FACE_NEIGHBOR = [
    (0, 0, -1),
    (1, 0, 0),
    (0, 0, 1),
    (-1, 0, 0),
    (0, -1, 0),
    (0, 1, 0),
]


class Node:
    def __init__(self, i=0, x=0.0, y=0.0, z=0.0):
        self.i = i
        self.x = x
        self.y = y
        self.z = z

    def print_node(self):
        print(f"Node {self.i}: ({self.x}, {self.y}, {self.z})")


class GlobalData:
    def __init__(self, npc):
        self.simulationTime = 0
        self.simulationTimeStep = 0
        self.conductivity = 0.0
        self.alpha = 0.0
        self.Tot = 0.0
        self.specificHeat = 0.0
        self.density = 0.0
        self.nNode = 0
        self.nElem = 0
        self.npc = npc
        self.MatrixH = np.zeros((self.nNode, self.nNode))
        self.MatrixC = np.zeros((self.nNode, self.nNode))
        self.BC = []
        self.P = np.zeros(1)
        self.elemUniv = ElemUniv(self.npc)






class ElemUniv:
    # Universal element HEX8 in the local [-1,1]^3 system

    def __init__(self, npc):
        self.npc = npc ** 3
        self.n_edge = npc
        self.params = GaussLegendreParams(self.n_edge)

        self.points = np.array(
            [
                (xi, yi, zi)
                for xi in self.params.points
                for yi in self.params.points
                for zi in self.params.points
            ],
            dtype=float,
        )

        self.N = np.zeros((self.npc, 8))
        self.dN_dE = np.zeros((self.npc, 8))   # dN/dξ
        self.dN_dn = np.zeros((self.npc, 8))   # dN/dη
        self.dN_dZ = np.zeros((self.npc, 8))   # dN/dζ

        for i, (ksi, eta, zeta) in enumerate(self.points):
            for j, (sx, sy, sz) in enumerate(HEX_SIGNS):
                self.N[i, j] = 0.125 * (1 + sx * ksi) * (1 + sy * eta) * (1 + sz * zeta)
                self.dN_dE[i, j] = 0.125 * sx * (1 + sy * eta) * (1 + sz * zeta)
                self.dN_dn[i, j] = 0.125 * sy * (1 + sx * ksi) * (1 + sz * zeta)
                self.dN_dZ[i, j] = 0.125 * sz * (1 + sx * ksi) * (1 + sy * eta)


class Surface:
    # Hbc and P integration on the face of the HEX8 element

    def __init__(self, wall, glob: GlobalData):
        self.npc = glob.npc
        n_surf = self.npc ** 2
        self.N = np.zeros((n_surf, 8))
        params = GaussLegendreParams(self.npc)
        self.Hbc = np.zeros((8, 8))
        self.P = np.zeros(8)
        self.weights = []

        points = []
        # Gauss points on the face in (ξ,η,ζ)
        if wall == 0:  # bottom ζ = -1
            for a in params.points:
                for b in params.points:
                    points.append((a, b, -1.0))
        elif wall == 1:  # right ξ = +1
            for a in params.points:
                for b in params.points:
                    points.append((1.0, a, b))
        elif wall == 2:  # top ζ = +1
            for a in params.points:
                for b in params.points:
                    points.append((a, b, 1.0))
        elif wall == 3:  # left ξ = -1
            for a in params.points:
                for b in params.points:
                    points.append((-1.0, a, b))
        elif wall == 4:  # front η = -1
            for a in params.points:
                for b in params.points:
                    points.append((a, -1.0, b))
        elif wall == 5:  # back η = +1
            for a in params.points:
                for b in params.points:
                    points.append((a, 1.0, b))

        # weights for the 2D integration on the face
        self.weights = [
            wx * wy
            for wx in params.weights
            for wy in params.weights
        ]

        for i, (ksi, eta, zeta) in enumerate(points):
            for j, (sx, sy, sz) in enumerate(HEX_SIGNS):
                self.N[i, j] = 0.125 * (1 + sx * ksi) * (1 + sy * eta) * (1 + sz * zeta)

        for i, row in enumerate(self.N):
            tempHbc = row.reshape(-1, 1) @ row.reshape(1, -1)
            tempHbc *= glob.alpha * self.weights[i]
            self.Hbc += tempHbc
            self.P += row * glob.alpha * glob.Tot * self.weights[i]


class Grid:
    def __init__(self):
        self.nNode = 0
        self.nElem = 0
        self.nodes = []
        self.elems = []
        self.BC = []
        # structured mesh metadata (set by MeshGenerator)
        self.width_x = 0.0
        self.width_y = 0.0
        self.width_z = 0.0
        self.full_width_x = 0.0
        self.full_width_y = 0.0
        self.full_width_z = 0.0
        self.nx = 0  # node counts
        self.ny = 0
        self.nz = 0

    def _n_elems(self):
        return int(self.nx) - 1, int(self.ny) - 1, int(self.nz) - 1

    def element_index(self, ex, ey, ez):
        nex, ney, _ = self._n_elems()
        return ez * (ney * nex) + ey * nex + ex

    def find_element(self, x, y, z):
        nex, ney, nez = self._n_elems()
        if nex <= 0 or ney <= 0 or nez <= 0:
            return None
        if (
            x < 0.0 or y < 0.0 or z < 0.0
            or x > self.full_width_x
            or y > self.full_width_y
            or z > self.full_width_z
        ):
            return None

        ex = int(x / self.width_x)
        ey = int(y / self.width_y)
        ez = int(z / self.width_z)
        if ex >= nex:
            ex = nex - 1
        if ey >= ney:
            ey = ney - 1
        if ez >= nez:
            ez = nez - 1
        return self.elems[self.element_index(ex, ey, ez)]

    def _clamp_cell(self, ex, ey, ez, nex, ney, nez):
        ex = max(0, min(int(ex), nex - 1))
        ey = max(0, min(int(ey), ney - 1))
        ez = max(0, min(int(ez), nez - 1))
        return ex, ey, ez

    @staticmethod
    def _clip_segment_to_box(x0, y0, z0, x1, y1, z1, xmax, ymax, zmax):
        """Clip segment to axis-aligned box [0, xmax]×[0, ymax]×[0, zmax]. Returns endpoints or None."""
        t_enter, t_exit = 0.0, 1.0
        for p0, p1, lo, hi in (
            (x0, x1, 0.0, xmax),
            (y0, y1, 0.0, ymax),
            (z0, z1, 0.0, zmax),
        ):
            dp = p1 - p0
            if abs(dp) < 1e-15:
                if p0 < lo or p0 > hi:
                    return None
                continue
            t0 = (lo - p0) / dp
            t1 = (hi - p0) / dp
            if t0 > t1:
                t0, t1 = t1, t0
            t_enter = max(t_enter, t0)
            t_exit = min(t_exit, t1)
            if t_enter > t_exit:
                return None
        return (
            x0 + t_enter * (x1 - x0),
            y0 + t_enter * (y1 - y0),
            z0 + t_enter * (z1 - z0),
            x0 + t_exit * (x1 - x0),
            y0 + t_exit * (y1 - y0),
            z0 + t_exit * (z1 - z0),
        )

    def find_elements_along_segment(self, x0, y0, z0, x1, y1, z1):
        """
        All HEX8 elements whose axis-aligned cells are intersected by the segment (mm).
        Uses 3D grid traversal (DDA); order follows the segment from start to end.
        """
        return [
            self.elems[self.element_index(ex, ey, ez)]
            for ex, ey, ez in self.find_cells_along_segment(x0, y0, z0, x1, y1, z1)
        ]

    def find_cells_along_segment(self, x0, y0, z0, x1, y1, z1):
        """
        Like find_elements_along_segment, but returns (ex, ey, ez) cell indices and needs
        only the grid metadata (no Node/Element objects), so it works on huge meshes.
        """
        nex, ney, nez = self._n_elems()
        wx, wy, wz = self.width_x, self.width_y, self.width_z
        if nex <= 0 or ney <= 0 or nez <= 0 or wx <= 0 or wy <= 0 or wz <= 0:
            return []

        clipped = self._clip_segment_to_box(
            x0, y0, z0, x1, y1, z1,
            self.full_width_x, self.full_width_y, self.full_width_z,
        )
        if clipped is None:
            return []
        x0, y0, z0, x1, y1, z1 = clipped

        dx = x1 - x0
        dy = y1 - y0
        dz = z1 - z0
        if abs(dx) + abs(dy) + abs(dz) < 1e-15:
            return [self._clamp_cell(x0 / wx, y0 / wy, z0 / wz, nex, ney, nez)]

        ex, ey, ez = self._clamp_cell(x0 / wx, y0 / wy, z0 / wz, nex, ney, nez)
        ex_end, ey_end, ez_end = self._clamp_cell(x1 / wx, y1 / wy, z1 / wz, nex, ney, nez)

        def _axis_setup(p0, p1, cell, w, c_end):
            dp = p1 - p0
            if dp > 0.0:
                step = 1
                t_delta = w / dp
                t_max = ((cell + 1) * w - p0) / dp
            elif dp < 0.0:
                step = -1
                t_delta = w / (-dp)
                t_max = (cell * w - p0) / dp
            else:
                step = 0
                t_delta = float("inf")
                t_max = float("inf")
            return step, t_delta, t_max, c_end

        step_x, t_delta_x, t_max_x, _ = _axis_setup(x0, x1, ex, wx, ex_end)
        step_y, t_delta_y, t_max_y, _ = _axis_setup(y0, y1, ey, wy, ey_end)
        step_z, t_delta_z, t_max_z, _ = _axis_setup(z0, z1, ez, wz, ez_end)

        seen = set()
        out = []
        max_steps = nex + ney + nez + 8
        for _ in range(max_steps):
            key = (ex, ey, ez)
            if key not in seen:
                seen.add(key)
                out.append(key)
            if ex == ex_end and ey == ey_end and ez == ez_end:
                break
            if t_max_x <= t_max_y and t_max_x <= t_max_z:
                ex += step_x
                t_max_x += t_delta_x
            elif t_max_y <= t_max_z:
                ey += step_y
                t_max_y += t_delta_y
            else:
                ez += step_z
                t_max_z += t_delta_z
        return out

    def compute_boundary_conditions(self, active_elements=None, glob=None):
        if active_elements is None:
            active_elements = [e for e in self.elems if e.is_active()]

        cell_map = {(e.ex, e.ey, e.ez): e for e in active_elements}
        bc_nodes = set()

        for elem in active_elements:
            for local_ids, (dex, dey, dez) in zip(FACE_NODES, FACE_NEIGHBOR):
                neighbor_key = (elem.ex + dex, elem.ey + dey, elem.ez + dez)
                if neighbor_key not in cell_map:
                    for li in local_ids:
                        bc_nodes.add(elem.ID[li])

        self.BC = sorted(bc_nodes)
        if glob is not None:
            glob.BC = self.BC
        return self.BC

    def write_abaqus(self, path, active_only=True):
        from pathlib import Path

        elements = (
            [e for e in self.elems if e.is_active()]
            if active_only
            else list(self.elems)
        )
        if not elements:
            raise ValueError("No elements to write (none are active).")

        bc_out = self.compute_boundary_conditions(elements)

        path = Path(path)
        with path.open("w", encoding="utf-8") as f:
            f.write(f"Nodes number {self.nNode}\n")
            f.write(f"Elements number {len(elements)}\n")
            f.write("*Node\n")
            for n in self.nodes:
                f.write(f" {n.i}, {n.x}, {n.y}, {n.z}\n")
            f.write("*Element, type=DC3D8\n")
            for e in elements:
                ids = ", ".join(str(nid) for nid in e.ID)
                f.write(f" {e.i}, {ids}\n")
            f.write("*BC\n")
            f.write(", ".join(str(nid) for nid in bc_out) + "\n")
        return bc_out

    def print_grid(self):
        print(f"Grid size: {self.nNode} nodes, {self.nElem} elements, BC={len(self.BC)}")
        for node in self.nodes:
            node.print_node()
        for elem in self.elems:
            elem.print_element()
        if self.BC:
            print("BC nodes:", self.BC)

    def attach_glob(self, glob: "GlobalData"):
        for elem in self.elems:
            elem.attach_glob(glob)


def update_grid(self: GlobalData, g: Grid):
    self.nNode = g.nNode
    self.nElem = g.nElem
    self.MatrixH = np.zeros((self.nNode, self.nNode))
    self.MatrixC = np.zeros((self.nNode, self.nNode))
    self.P = np.zeros(self.nNode)
    for elem in g.elems:
        elem.attach_glob(self)
    self.BC = g.BC
    self.BC = sorted(self.BC)

GlobalData.update_grid = update_grid


class Jakobian:
    def __init__(self):
        self.J = np.zeros((3, 3))
        self.J1 = np.zeros((3, 3))
        self.detJ = 0.0

    def obliczDet(self):
        self.detJ = np.linalg.det(self.J)

    def obliczJ1(self):
        if abs(self.detJ) < 1e-12:
            raise ValueError("DetJ za blisko zera.")
        self.J1 = np.linalg.inv(self.J)


class Element:
    def __init__(self, glob: GlobalData = None, i=0, ID=None, ex=0, ey=0, ez=0, active=False):
        self.i = i
        self.ID = list(ID) if ID is not None else []
        self.ex = ex
        self.ey = ey
        self.ez = ez
        self.active = active
        self.glob = None
        self.npc = 0
        self.Jakobian = []
        self.H = np.zeros((8, 8))
        self.P = np.zeros(8)
        self.C = np.zeros((8, 8))
        if glob is not None:
            self.attach_glob(glob)

    def attach_glob(self, glob: GlobalData):
        self.glob = glob
        self.npc = glob.npc ** 3
        self.Jakobian = [Jakobian() for _ in range(self.npc)]
        self.H = np.zeros((8, 8))
        self.P = np.zeros(8)
        self.C = np.zeros((8, 8))

    def activate(self):
        self.active = True

    def deactivate(self):
        self.active = False

    def is_active(self):
        return self.active

    def print_element(self):
        print(f"Element {self.i}: {self.ID} cell=({self.ex},{self.ey},{self.ez}) active={self.active}")

    def obliczJakobiany(self, grid):
        if self.glob is None:
            raise ValueError("Element has no GlobalData — call attach_glob first.")
        mapping = {n.i: n for n in grid.nodes}
        nodes = [mapping[i] for i in self.ID]
        univ = self.glob.elemUniv

        for i in range(self.npc):
            J = np.zeros((3, 3))
            for j in range(8):
                J[0, 0] += univ.dN_dE[i][j] * nodes[j].x  # dx/dξ
                J[0, 1] += univ.dN_dE[i][j] * nodes[j].y  # dy/dξ
                J[0, 2] += univ.dN_dE[i][j] * nodes[j].z  # dz/dξ

                J[1, 0] += univ.dN_dn[i][j] * nodes[j].x  # dx/dη
                J[1, 1] += univ.dN_dn[i][j] * nodes[j].y  # dy/dη
                J[1, 2] += univ.dN_dn[i][j] * nodes[j].z  # dz/dη

                J[2, 0] += univ.dN_dZ[i][j] * nodes[j].x  # dx/dζ
                J[2, 1] += univ.dN_dZ[i][j] * nodes[j].y  # dy/dζ
                J[2, 2] += univ.dN_dZ[i][j] * nodes[j].z  # dz/dζ

            self.Jakobian[i].J = J
            self.Jakobian[i].obliczDet()
            self.Jakobian[i].obliczJ1()

    def _detJ_sciany(self, wall, grid):
        # Surface Jacobian ||∂r/∂a × ∂r/∂b|| for the rectangular wall
        ids = FACE_NODES[wall]
        n0 = grid.nodes[self.ID[ids[0]] - 1]
        n1 = grid.nodes[self.ID[ids[1]] - 1]
        n3 = grid.nodes[self.ID[ids[3]] - 1]

        a = np.array([n1.x - n0.x, n1.y - n0.y, n1.z - n0.z])
        b = np.array([n3.x - n0.x, n3.y - n0.y, n3.z - n0.z])
        # local parameters of the wall ∈ [-1,1]^2 → scaling /2 on each direction
        return np.linalg.norm(np.cross(a, b)) / 4.0

    def obliczHbc(self, glob: GlobalData, grid: Grid):
        Hbc = np.zeros((8, 8))
        for wall in range(6):
            if wall == 0 and self.ez == 0:
                continue # bed contact doesn't use convection
            face_ids = [self.ID[k] for k in FACE_NODES[wall]]
            if all(nid in glob.BC for nid in face_ids):
                surf = Surface(wall, glob)
                detJ = self._detJ_sciany(wall, grid)
                Hbc += surf.Hbc * detJ
                self.P += surf.P * detJ
        return Hbc

    def obliczH(self, glob: GlobalData, grid: Grid):
        conductivity = glob.conductivity
        univ = glob.elemUniv
        gauss = GaussLegendreParams(glob.npc)
        weights = np.array(
            [
                wx * wy * wz
                for wx in gauss.weights
                for wy in gauss.weights
                for wz in gauss.weights
            ]
        )

        for i, jak in enumerate(self.Jakobian):
            grad_local = np.vstack((univ.dN_dE[i], univ.dN_dn[i], univ.dN_dZ[i]))
            grad_global = jak.J1 @ grad_local  # 3×8 → dN/dx, dN/dy, dN/dz

            dNx = grad_global[0, :].reshape(-1, 1)
            dNy = grad_global[1, :].reshape(-1, 1)
            dNz = grad_global[2, :].reshape(-1, 1)
            B = dNx @ dNx.T + dNy @ dNy.T + dNz @ dNz.T
            self.H += B * jak.detJ * weights[i] * conductivity

            N = univ.N[i].reshape(8, 1)
            self.C += glob.density * glob.specificHeat * (N @ N.T) * jak.detJ * weights[i]

        self.H += self.obliczHbc(glob, grid)

        for (i, j), value in np.ndenumerate(self.H):
            glob.MatrixH[self.ID[i] - 1, self.ID[j] - 1] += value
        for (i, j), value in np.ndenumerate(self.C):
            glob.MatrixC[self.ID[i] - 1, self.ID[j] - 1] += value

    def dodajP(self, glob: GlobalData):
        for i in range(8):
            glob.P[self.ID[i] - 1] += self.P[i]


def obliczT(matrixH, vectorP):
    return -np.linalg.solve(matrixH, -vectorP)


def obliczTkroku(H, C, P, t0, dt):
    A = H + C / dt
    b = (C / dt) @ t0 - P
    return np.linalg.solve(A, b)


def obliczeniaWKroku(glob: GlobalData, g: Grid):
    for elem in g.elems:
        if not elem.is_active():
            continue
        elem.obliczJakobiany(g)
        elem.obliczH(glob, g)
        elem.dodajP(glob)
