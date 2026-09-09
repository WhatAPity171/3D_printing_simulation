from read_data import *
from MES_Classes import *
import matplotlib.pyplot as plt
import pandas as pd
def main():
    npc = 2
    glob = GlobalData(npc)
    g = Grid()
    #filename = "Test2_4_4_MixGrid.txt"
    #filename = "Test1_4_4.txt"
    #filename = "Test3_31_31_kwadrat.txt"
    filename = "wlasnyPlik.txt"
    if not reading_data(filename, glob, g):
        return
    deltaT = glob.simulationTimeStep
    time = deltaT
    
    T_init = glob.initialTemp
    t0 = np.full(g.nNode, T_init)
    Dirchlet3(t0, 60)
    #t0 = glob.initialTemp
    printStructure = False #zmienic na true jak chce wypisac co wczytal (za duzo linijek przy 31x31 zeby na kazdym wypisywac)
    if printStructure:
        print("File Name ", filename)
        print(f"Number of nodes: {glob.nNode}")
        print(f"Number of elements: {g.nElem}\n")
    
        for i, elem in enumerate(g.elems, start=1):
            print(f"Element {i}:")
            print("  Node IDs:", " ".join(map(str, elem.ID)))
            print("  Node coordinates:")
            for node_id in elem.ID:
                n = g.nodes[node_id - 1]
                print(f"    Node {node_id}: ({n.x}, {n.y})")
            print()
        print("Boundary condition nodes:", glob.BC)

    while(time <= glob.simulationTime):
        obliczeniaWKroku(glob,g)
        temperatura = obliczTkroku(glob.MatrixH, glob.MatrixC, -glob.P, t0, deltaT)
        Dirchlet3(temperatura, 60)
        print("Temperatura w czasie t = ", time)
        print(f"MIN: {np.min(temperatura):.2f} MAX: {np.max(temperatura):.2f}")
        t0 = temperatura
        
        grid_size = 31
        T_matrix = temperatura.reshape((grid_size, grid_size))
        plt.figure(figsize=(8, 6))
        img = plt.imshow(T_matrix, cmap='inferno',vmin= 10, vmax= 60, origin='lower', extent=[0, 31, 0, 31])
        cbar = plt.colorbar(img)
        cbar.set_label('Temperatura [°C]')
        plt.title(f'Rozkład temperatury w siatce {grid_size}x{grid_size}, w czasie {time}')
        plt.xlabel('Węzły X')
        plt.ylabel('Węzły Y')
        
        plt.show()

        time += deltaT

if __name__ == "__main__":
    main()
