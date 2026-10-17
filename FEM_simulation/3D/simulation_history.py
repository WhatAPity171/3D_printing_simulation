from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from mes_classes_3D import Grid


@dataclass
class Snapshot:
    """Nodal temperatures + active element mask after one thermal step."""

    time: float
    T: np.ndarray            # (nNode,)  °C
    active: np.ndarray       # (nElem,)  bool
    kind: str = ""           # "extrusion" / "travel"
    nozzle: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))  # last tip position (mm)


@dataclass
class SimulationHistory:
    """
    Mesh geometry + time series of snapshots, independent of Grid/Element objects,
    so results can be saved to .npz and visualized later without re-running the solver.
    """

    nodes: np.ndarray        # (nNode, 3) x, y, z in mm
    elem_nodes: np.ndarray   # (nElem, 8) 0-based node indices, HEX8 local order
    elem_cells: np.ndarray   # (nElem, 3) structured cell index (ex, ey, ez)
    t_ambient: float = 20.0
    t_extrude: float = 210.0
    t_bed: float = 60.0
    snapshots: list[Snapshot] = field(default_factory=list)

    @classmethod
    def from_grid(cls, grid: Grid, t_ambient: float, t_extrude: float, t_bed: float) -> SimulationHistory:
        nodes = np.array([(n.x, n.y, n.z) for n in grid.nodes], dtype=float)
        elem_nodes = np.array([[nid - 1 for nid in e.ID] for e in grid.elems], dtype=np.int64)
        elem_cells = np.array([(e.ex, e.ey, e.ez) for e in grid.elems], dtype=np.int64)
        return cls(nodes, elem_nodes, elem_cells, t_ambient, t_extrude, t_bed)

    def record(self, time: float, T: np.ndarray, grid: Grid, kind: str = "", nozzle=None) -> None:
        active = np.array([e.is_active() for e in grid.elems], dtype=bool)
        noz = np.full(3, np.nan) if nozzle is None else np.asarray(nozzle, dtype=float)
        self.snapshots.append(Snapshot(float(time), np.array(T, dtype=float), active, kind, noz))

    def __len__(self) -> int:
        return len(self.snapshots)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        s = self.snapshots
        np.savez_compressed(
            path,
            nodes=self.nodes,
            elem_nodes=self.elem_nodes,
            elem_cells=self.elem_cells,
            params=np.array([self.t_ambient, self.t_extrude, self.t_bed]),
            times=np.array([x.time for x in s]),
            T=np.array([x.T for x in s]).reshape(len(s), len(self.nodes)),
            active=np.array([x.active for x in s]).reshape(len(s), len(self.elem_nodes)),
            kinds=np.array([x.kind for x in s], dtype=str),
            nozzle=np.array([x.nozzle for x in s]).reshape(len(s), 3),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> SimulationHistory:
        with np.load(path) as d:
            t_amb, t_ext, t_bed = (float(v) for v in d["params"])
            hist = cls(d["nodes"], d["elem_nodes"], d["elem_cells"], t_amb, t_ext, t_bed)
            for i in range(len(d["times"])):
                hist.snapshots.append(
                    Snapshot(float(d["times"][i]), d["T"][i], d["active"][i], str(d["kinds"][i]), d["nozzle"][i])
                )
        return hist
