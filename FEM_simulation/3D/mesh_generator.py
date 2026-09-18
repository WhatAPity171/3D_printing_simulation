import numpy as np
from pathlib import Path

# Local node indices on the faces of the HEX8 element
FACE_NODES = [
    [0, 1, 2, 3],  # 0 bottom  ζ- → neighbor ez-1
    [1, 2, 6, 5],  # 1 right  ξ+ → neighbor ex+1
    [4, 5, 6, 7],  # 2 top  ζ+ → neighbor ez+1
    [0, 3, 7, 4],  # 3 left   ξ- → neighbor ex-1
    [0, 1, 5, 4],  # 4 front  η- → neighbor ey-1
    [3, 2, 6, 7],  # 5 back    η+ → neighbor ey+1
]

# offset of the neighbor (dex, dey, dez) for each face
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


class Element:
    def __init__(self, i=0, nodes=None, ex=0, ey=0, ez=0):
        self.i = i
        self.nodes = nodes if nodes is not None else []
        self.ex = ex
        self.ey = ey
        self.ez = ez
        self.active = False

    def activate(self):
        self.active = True

    def deactivate(self):
        self.active = False

    def is_active(self):
        return self.active

    def print_element(self):
        print(f"Element {self.i}: {self.nodes} active={self.active}")


class Grid:
    def __init__(self):
        self.nodes = []
        self.nNode = 0
        self.elements = []
        self.nElement = 0
        self.BC = []

    def print_grid(self):
        print(f"Grid size: {self.nNode} nodes, {self.nElement} elements, BC={len(self.BC)}")

class MeshGenerator:
    def __init__(self, filename: str):
        self.filename = filename
        self.width_x = 0.0  # width of the singular element in x direction
        self.width_y = 0.0
        self.width_z = 0.0  # height of the element, as a multiple of one filament layer
        self.full_width_x = 0.0  # full width of the domain in x direction
        self.full_width_y = 0.0
        self.full_width_z = 0.0
        self.nx = 0
        self.ny = 0
        self.nz = 0
        self.grid = Grid()
        self.nodes = []
        self.read_data()

    def read_data(self):
        key_map = {
            "XWIDTH": "width_x",
            "YWIDTH": "width_y",
            "ZWIDTH": "width_z",
            "FULLX": "full_width_x",
            "FULLY": "full_width_y",
            "FULLZ": "full_width_z",
        }
        with open(self.filename, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                key, value = line.split()
                attr = key_map.get(key.upper())
                if attr is not None:
                    setattr(self, attr, float(value))

        if self.width_x <= 0 or self.width_y <= 0 or self.width_z <= 0:
            raise ValueError("Element widths must be positive.")

        self.nx = int(self.full_width_x / self.width_x) + 1
        self.ny = int(self.full_width_y / self.width_y) + 1
        self.nz = int(self.full_width_z / self.width_z) + 1

    def generate_nodes(self):
        self.nodes = [0] * int(self.nx * self.ny * self.nz)
        i = 1
        for iz in range(int(self.nz)):
            for iy in range(int(self.ny)):
                for ix in range(int(self.nx)):
                    new_node = Node(i, ix * self.width_x, iy * self.width_y, iz * self.width_z)
                    self.grid.nodes.append(new_node)
                    self.grid.nNode += 1
                    self.nodes[ix * int(self.ny) * int(self.nz) + iy * int(self.nz) + iz] = i
                    i += 1

    def _node_id(self, ix, iy, iz):
        return self.nodes[ix * int(self.ny) * int(self.nz) + iy * int(self.nz) + iz]

    def generate_elements(self):
        i = 1
        for iz in range(int(self.nz - 1)):
            for iy in range(int(self.ny - 1)):
                for ix in range(int(self.nx - 1)):
                    # same as HEX_SIGNS in MES_Classes_3D.py
                    node_ids = [
                        self._node_id(ix,     iy,     iz),
                        self._node_id(ix + 1, iy,     iz),
                        self._node_id(ix + 1, iy + 1, iz),
                        self._node_id(ix,     iy + 1, iz),
                        self._node_id(ix,     iy,     iz + 1),
                        self._node_id(ix + 1, iy,     iz + 1),
                        self._node_id(ix + 1, iy + 1, iz + 1),
                        self._node_id(ix,     iy + 1, iz + 1),
                    ]
                    new_element = Element(i, node_ids, ex=ix, ey=iy, ez=iz)
                    self.grid.elements.append(new_element)
                    self.grid.nElement += 1
                    i += 1

    def generate_mesh(self):
        self.generate_nodes()
        self.generate_elements()

    def compute_boundary_conditions(self, active_elements=None):
        if active_elements is None:
            active_elements = [e for e in self.grid.elements if e.is_active()]

        cell_map = {(e.ex, e.ey, e.ez): e for e in active_elements}
        bc_nodes = set()

        for elem in active_elements:
            for local_ids, (dex, dey, dez) in zip(FACE_NODES, FACE_NEIGHBOR):
                neighbor_key = (elem.ex + dex, elem.ey + dey, elem.ez + dez)
                if neighbor_key not in cell_map:
                    for li in local_ids:
                        bc_nodes.add(elem.nodes[li])

        self.grid.BC = sorted(bc_nodes)
        return self.grid.BC

    def write_abaqus(self, path, active_only=True):
        elements = (
            [e for e in self.grid.elements if e.is_active()]
            if active_only
            else list(self.grid.elements)
        )
        if not elements:
            raise ValueError("No elements to write (none are active).")

        bc_out = self.compute_boundary_conditions(elements)

        path = Path(path)
        with path.open("w", encoding="utf-8") as f:
            f.write(f"Nodes number {self.grid.nNode}\n")
            f.write(f"Elements number {len(elements)}\n")
            f.write("*Node\n")
            for n in self.grid.nodes:
                f.write(f" {n.i}, {n.x}, {n.y}, {n.z}\n")
            f.write("*Element, type=DC3D8\n")
            for e in elements:
                ids = ", ".join(str(nid) for nid in e.nodes)
                f.write(f" {e.i}, {ids}\n")
            f.write("*BC\n")
            f.write(", ".join(str(nid) for nid in bc_out) + "\n")

        return bc_out

    def print_mesh(self):
        self.grid.print_grid()
        for node in self.grid.nodes:
            node.print_node()
        for element in self.grid.elements:
            element.print_element()
        if self.grid.BC:
            print("BC nodes:", self.grid.BC)


BASE_DIR = Path(__file__).resolve().parent

if __name__ == "__main__":
    mesh_generator = MeshGenerator(BASE_DIR / "mesh.txt")
    print(f"Grid size: {mesh_generator.nx} x {mesh_generator.ny} x {mesh_generator.nz}")
    mesh_generator.generate_mesh()

    for i, element in enumerate(mesh_generator.grid.elements):
        if(i < 5):
            element.activate()


    bc = mesh_generator.compute_boundary_conditions()
    print(f"BC nodes ({len(bc)}): {bc}")

    out_path = BASE_DIR / "mesh_out.txt"
    mesh_generator.write_abaqus(out_path)
    print(f"Saved: {out_path}")
    mesh_generator.print_mesh()
