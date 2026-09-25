from pathlib import Path

from mes_classes_3D import Grid, GlobalData, Node, Element
from mesh_generator import MeshGenerator


_SETTINGS_FILE = "simulation_settings.txt"
_BASE_DIR = Path(__file__).resolve().parent
_SETTINGS_PATH = _BASE_DIR / _SETTINGS_FILE
_GCODE_FILE = "gcode.txt"
_GCODE_PATH = _BASE_DIR / _GCODE_FILE
_MESH_FILE = "mesh_out.txt"
_MESH_PATH = _BASE_DIR / _MESH_FILE


def read_settings(grid: Grid, glob: GlobalData):
    with open(_SETTINGS_PATH, "r") as file:
        for line in file:
            line = line.strip()
            if line.startswith("INTEGRATION_POINTS"):
                glob.npc = int(line.split(" ")[1])
            elif line.startswith("SIMULATION_TIME"):
                glob.simulationTime = float(line.split(" ")[1])
            elif line.startswith("CONDUCTIVITY"):
                glob.conductivity = float(line.split(" ")[1])
            elif line.startswith("ALPHA"):
                glob.alpha = float(line.split(" ")[1])
            elif line.startswith("AMBIENT_TEMPERATURE"):
                glob.Tot = float(line.split(" ")[1])
            elif line.startswith("DENSITY"):
                glob.density = float(line.split(" ")[1])
            elif line.startswith("SPECIFIC_HEAT"):
                glob.specificHeat = float(line.split(" ")[1])
            elif line.startswith("XWIDTH"):
                grid.width_x = float(line.split(" ")[1])
            elif line.startswith("YWIDTH"):
                grid.width_y = float(line.split(" ")[1])
            elif line.startswith("ZWIDTH"):
                grid.width_z = float(line.split(" ")[1])
            elif line.startswith("FULLX"):
                grid.full_width_x = float(line.split(" ")[1])
            elif line.startswith("FULLY"):
                grid.full_width_y = float(line.split(" ")[1])
            elif line.startswith("FULLZ"):
                grid.full_width_z = float(line.split(" ")[1])

    if grid.width_x > 0 and grid.full_width_x > 0:
        grid.nx = int(grid.full_width_x / grid.width_x) + 1
    if grid.width_y > 0 and grid.full_width_y > 0:
        grid.ny = int(grid.full_width_y / grid.width_y) + 1
    if grid.width_z > 0 and grid.full_width_z > 0:
        grid.nz = int(grid.full_width_z / grid.width_z) + 1


def read_mesh(path, grid: Grid, active: bool = False):
    path = Path(path)
    try:
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except FileNotFoundError:
        print(f"Error: Cannot open mesh file {path}")
        return False

    n_node = 0
    n_elem = 0
    grid.nodes = []
    grid.elems = []
    grid.BC = []

    i = 0
    while i < len(lines):
        line = lines[i]

        if line.startswith("Nodes number"):
            n_node = int(line.split()[-1])
            grid.nNode = n_node

        elif line.startswith("Elements number"):
            n_elem = int(line.split()[-1])
            grid.nElem = n_elem

        elif line.startswith("*Node"):
            grid.nodes = []
            for _ in range(n_node):
                i += 1
                parts = [p.strip() for p in lines[i].split(",")]
                nid, x, y, z = parts[0], parts[1], parts[2], parts[3]
                grid.nodes.append(Node(int(nid), float(x), float(y), float(z)))

        elif line.startswith("*Element"):
            grid.elems = []
            for _ in range(n_elem):
                i += 1
                parts = [p.strip() for p in lines[i].split(",") if p.strip()]
                eid = int(parts[0])
                ids = [int(p) for p in parts[1:9]]
                grid.elems.append(
                    Element(None, i=eid, ID=ids, active=active)
                )

        elif line.startswith("*BC"):
            i += 1
            if i < len(lines):
                parts = [p.strip() for p in lines[i].split(",") if p.strip()]
                grid.BC = [int(p) for p in parts]

        i += 1

    grid.nNode = len(grid.nodes) if grid.nodes else n_node
    grid.nElem = len(grid.elems) if grid.elems else n_elem

    return True


def full_simulation():
    grid_full = Grid()
    glob = GlobalData(2)
    read_settings(grid_full, glob)


    mesh_generator = MeshGenerator(grid_full)
    grid_full.print_grid()

    #### it generates the mesh correctly, other stuff to add later

    #read_mesh(_MESH_PATH, grid_full)


if __name__ == "__main__":
    full_simulation()



