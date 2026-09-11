from gauss_legendre import *
import numpy as np

# Numeracja węzłów HEX8 (lokalnie ξ,η,ζ ∈ [-1,1]):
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

# Indeksy 0-based węzłów na ścianach (kolejność CCW patrząc z zewnątrz)
FACE_NODES = [
    [0, 1, 2, 3],  # 0 dolna  ζ = -1
    [1, 2, 6, 5],  # 1 prawa  ξ = +1
    [4, 5, 6, 7],  # 2 górna  ζ = +1
    [0, 3, 7, 4],  # 3 lewa   ξ = -1
    [0, 1, 5, 4],  # 4 przód  η = -1
    [3, 2, 6, 7],  # 5 tył    η = +1
]


class Node:
    def __init__(self, i=0, x=0.0, y=0.0, z=0.0):
        self.i = i
        self.x = x
        self.y = y
        self.z = z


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
    """Element uniwersalny HEX8 w układzie lokalnym [-1,1]^3."""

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
    """Całkowanie Hbc i P na ścianie HEX8 (kwadrat w lokalnych 2D)."""

    def __init__(self, wall, glob: GlobalData):
        self.npc = glob.npc
        n_surf = self.npc ** 2
        self.N = np.zeros((n_surf, 8))
        params = GaussLegendreParams(self.npc)
        self.Hbc = np.zeros((8, 8))
        self.P = np.zeros(8)
        self.weights = []

        points = []
        # punkty Gaussa na ścianie w (ξ,η,ζ)
        if wall == 0:  # dolna ζ = -1
            for a in params.points:
                for b in params.points:
                    points.append((a, b, -1.0))
        elif wall == 1:  # prawa ξ = +1
            for a in params.points:
                for b in params.points:
                    points.append((1.0, a, b))
        elif wall == 2:  # górna ζ = +1
            for a in params.points:
                for b in params.points:
                    points.append((a, b, 1.0))
        elif wall == 3:  # lewa ξ = -1
            for a in params.points:
                for b in params.points:
                    points.append((-1.0, a, b))
        elif wall == 4:  # przód η = -1
            for a in params.points:
                for b in params.points:
                    points.append((a, -1.0, b))
        elif wall == 5:  # tył η = +1
            for a in params.points:
                for b in params.points:
                    points.append((a, 1.0, b))

        # wagi 2D: iloczyn wag w obu kierunkach na ścianie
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
    def __init__(self, glob: GlobalData):
        self.npc = glob.npc ** 3
        self.ID = []
        self.Jakobian = [Jakobian() for _ in range(self.npc)]
        self.H = np.zeros((8, 8))
        self.P = np.zeros(8)
        self.C = np.zeros((8, 8))
        self.glob = glob

    def obliczJakobiany(self, grid):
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
        """Jakobian powierzchniowy ||∂r/∂a × ∂r/∂b|| dla prostopadłościennej ściany."""
        ids = FACE_NODES[wall]
        n0 = grid.nodes[self.ID[ids[0]] - 1]
        n1 = grid.nodes[self.ID[ids[1]] - 1]
        n3 = grid.nodes[self.ID[ids[3]] - 1]

        a = np.array([n1.x - n0.x, n1.y - n0.y, n1.z - n0.z])
        b = np.array([n3.x - n0.x, n3.y - n0.y, n3.z - n0.z])
        # parametry lokalne ściany ∈ [-1,1]^2 → skalowanie /2 na każdy kierunek
        return np.linalg.norm(np.cross(a, b)) / 4.0

    def obliczHbc(self, glob: GlobalData, grid: Grid):
        Hbc = np.zeros((8, 8))
        for wall in range(6):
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
        elem.obliczJakobiany(g)
        elem.obliczH(glob, g)
        elem.dodajP(glob)
