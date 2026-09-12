import numpy as np

class Node:
    def __init__(self, i=0, x=0.0, y=0.0, z=0.0):
        self.i = i
        self.x = x
        self.y = y
        self.z = z
    def print_node(self):
        print(f"Node {self.i}: ({self.x}, {self.y}, {self.z})")

class Element:
    def __init__(self, i=0, nodes=[]):
        self.i = i
        self.nodes = nodes # list of nodes indices
    def print_element(self):
        print(f"Element {self.i}: {self.nodes}")

class Grid:
    def __init__(self):
        self.nodes = []
        self.nNode = 0
        self.elements = []
        self.nElement = 0
    def print_grid(self):
        print(f"Grid size: {self.nNode} nodes, {self.nElement} elements")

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

        # liczba węzłów = liczba elementów + 1 w każdym kierunku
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
                    new_element = Element(i, node_ids)
                    self.grid.elements.append(new_element)
                    self.grid.nElement += 1
                    i += 1

    def generate_mesh(self):
        self.generate_nodes()
        self.generate_elements()

    def print_mesh(self):
        self.grid.print_grid()
        for node in self.grid.nodes:
            node.print_node()
        for element in self.grid.elements:
            element.print_element()


from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

if __name__ == "__main__":
    mesh_generator = MeshGenerator(BASE_DIR / "mesh.txt")
    print(f"Grid size: {mesh_generator.nx} x {mesh_generator.ny} x {mesh_generator.nz}")
    mesh_generator.generate_mesh()
    mesh_generator.print_mesh()