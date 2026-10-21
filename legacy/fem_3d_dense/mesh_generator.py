import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root, for the fem3d package

from fem3d.mes_classes_3d import Node, Element, Grid


class MeshGenerator:
    """Builds a structured HEX8 mesh from mesh.txt into a Grid."""

    def __init__(self, grid : Grid = None, filename: str = None):
        if filename is not None:
            self.filename = filename
            self.read_data()
        if grid is not None:
            self.grid = grid
            self.width_x = grid.width_x
            self.width_y = grid.width_y
            self.width_z = grid.width_z
            self.full_width_x = grid.full_width_x
            self.full_width_y = grid.full_width_y
            self.full_width_z = grid.full_width_z
            self.nx = grid.nx
            self.ny = grid.ny
            self.nz = grid.nz
            self.generate_mesh()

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

        self.nx = int(self.full_width_x / self.width_x + 1e-9) + 1
        self.ny = int(self.full_width_y / self.width_y + 1e-9) + 1
        self.nz = int(self.full_width_z / self.width_z + 1e-9) + 1

    def _sync_grid_meta(self):
        g = self.grid
        g.width_x = self.width_x
        g.width_y = self.width_y
        g.width_z = self.width_z
        g.full_width_x = self.full_width_x
        g.full_width_y = self.full_width_y
        g.full_width_z = self.full_width_z
        g.nx = self.nx
        g.ny = self.ny
        g.nz = self.nz

    def _node_index(self, ix, iy, iz):
        return iz * (self.ny * self.nx) + iy * self.nx + ix

    def _node_id(self, ix, iy, iz):
        return self._node_index(ix, iy, iz) + 1

    def generate_nodes(self):
        i = 1
        for iz in range(self.nz):
            for iy in range(self.ny):
                for ix in range(self.nx):
                    self.grid.nodes.append(
                        Node(i, ix * self.width_x, iy * self.width_y, iz * self.width_z)
                    )
                    self.grid.nNode += 1
                    i += 1

    def generate_elements(self):
        i = 1
        for iz in range(self.nz - 1):
            for iy in range(self.ny - 1):
                for ix in range(self.nx - 1):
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
                    self.grid.elems.append(
                        Element(i=i, ID=node_ids, ex=ix, ey=iy, ez=iz, active=False)
                    )
                    self.grid.nElem += 1
                    i += 1

    def generate_mesh(self):
        self._sync_grid_meta()
        self.generate_nodes()
        self.generate_elements()
        return self.grid


BASE_DIR = Path(__file__).resolve().parent

if __name__ == "__main__":
    mesh_generator = MeshGenerator(BASE_DIR / "mesh.txt")
    print(f"Grid size: {mesh_generator.nx} x {mesh_generator.ny} x {mesh_generator.nz}")
    grid = mesh_generator.generate_mesh()

    for i, element in enumerate(grid.elems):
        if i < 5:
            element.activate()

    tip = grid.find_element(0.25, 0.25, 0.25)
    if tip is not None:
        tip.activate()
        print(f"Tip in element {tip.i} cell=({tip.ex},{tip.ey},{tip.ez})")

    bc = grid.compute_boundary_conditions()
    print(f"BC nodes ({len(bc)}): {bc}")

    out_path = BASE_DIR / "mesh_out.txt"
    grid.write_abaqus(out_path)
    print(f"Saved: {out_path}")
    grid.print_grid()
