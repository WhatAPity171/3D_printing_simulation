import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root, for the fem3d package

from read_data_3D import reading_data
from fem3d.mes_classes_3d import *
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

def reset_matrices(glob: GlobalData, g: Grid):
    glob.MatrixH[:, :] = 0.0
    glob.MatrixC[:, :] = 0.0
    glob.P[:] = 0.0
    for elem in g.elems:
        elem.H[:, :] = 0.0
        elem.C[:, :] = 0.0
        elem.P[:] = 0.0


def main():
    npc = 2
    glob = GlobalData(npc)
    g = Grid()

    #filename = BASE_DIR / "Test1_2_2_2.txt"
    filename = BASE_DIR / "Test2_3_3_3.txt"

    if not reading_data(filename, glob, g):
        return

    deltaT = glob.simulationTimeStep
    time = deltaT

    if glob.initialTemp.size == 1:
        t0 = np.full(g.nNode, float(glob.initialTemp[0]))
    elif glob.initialTemp.size == g.nNode:
        t0 = glob.initialTemp.copy()
    else:
        t0 = np.full(g.nNode, float(glob.initialTemp[0]))

    printStructure = False
    if printStructure:
        print("File Name", filename)
        print(f"Number of nodes: {glob.nNode}")
        print(f"Number of elements: {g.nElem}\n")
        for i, elem in enumerate(g.elems, start=1):
            print(f"Element {i}:")
            print("  Node IDs:", " ".join(map(str, elem.ID)))
            for node_id in elem.ID:
                n = g.nodes[node_id - 1]
                print(f"    Node {node_id}: ({n.x}, {n.y}, {n.z})")
            print()
        print("Boundary condition nodes:", glob.BC)

    print(f"Siatka: {g.nNode} węzłów, {g.nElem} elementów HEX8")
    print(f"T0 min/max: {np.min(t0):.2f} / {np.max(t0):.2f}\n")

    while time <= glob.simulationTime:
        reset_matrices(glob, g)
        obliczeniaWKroku(glob, g)
        temperatura = obliczTkroku(glob.MatrixH, glob.MatrixC, -glob.P, t0, deltaT)

        print(f"Temperatura w czasie t = {time}")
        print(f"MIN: {np.min(temperatura):.2f}  MAX: {np.max(temperatura):.2f}")

        t0 = temperatura
        time += deltaT


if __name__ == "__main__":
    main()
