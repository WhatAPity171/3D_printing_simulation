from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_FORMAT_VERSION = 2


@dataclass
class Snapshot:
    """Nodal temperatures after one thermal step.

    Elements and nodes are numbered in activation order, so the active part at this
    moment is simply elements [0, n_active) and nodes [0, len(T)).
    """

    time: float
    T: np.ndarray            # (n_nodes at this time,) °C, float32
    n_active: int            # active elements = the first n_active of SimulationHistory.elem_nodes
    kind: str = ""           # "extrusion" / "travel" / "end"
    nozzle: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))  # last tip position (mm)


@dataclass
class SimulationHistory:
    """
    Geometry of every element that was activated during the run + time series of snapshots,
    independent of the solver, so results can be saved to .npz and visualized later.
    Only printed material is stored, which keeps it small even on huge build volumes.
    """

    t_ambient: float = 20.0
    t_extrude: float = 210.0
    t_bed: float = 60.0
    nodes: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))                  # (N, 3) mm
    elem_nodes: np.ndarray = field(default_factory=lambda: np.zeros((0, 8), np.int64))  # (E, 8) node indices
    elem_cells: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.int64))  # (E, 3) cell (ex, ey, ez)
    snapshots: list[Snapshot] = field(default_factory=list)

    def record(self, time: float, model, kind: str = "", nozzle=None) -> None:
        """Store the current state of a SparseThermalModel."""
        # geometry is append-only, so views of the latest arrays cover every earlier snapshot
        self.nodes = model.node_xyz.view
        self.elem_nodes = model.elem_nodes.view
        self.elem_cells = model.elem_cells.view
        noz = np.full(3, np.nan) if nozzle is None else np.asarray(nozzle, dtype=float)
        self.snapshots.append(
            Snapshot(float(time), model.T.view.astype(np.float32), model.n_elems, kind, noz)
        )

    def __len__(self) -> int:
        return len(self.snapshots)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        s = self.snapshots
        sizes = np.array([len(x.T) for x in s], dtype=np.int64)
        np.savez_compressed(
            path,
            version=_FORMAT_VERSION,
            nodes=self.nodes,
            elem_nodes=self.elem_nodes,
            elem_cells=self.elem_cells,
            params=np.array([self.t_ambient, self.t_extrude, self.t_bed]),
            times=np.array([x.time for x in s]),
            T=np.concatenate([x.T for x in s]) if s else np.zeros(0, np.float32),
            T_offsets=np.concatenate([[0], np.cumsum(sizes)]),
            n_active=np.array([x.n_active for x in s], dtype=np.int64),
            kinds=np.array([x.kind for x in s], dtype=str),
            nozzle=np.array([x.nozzle for x in s]).reshape(len(s), 3),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> SimulationHistory:
        with np.load(path) as d:
            if "version" not in d or int(d["version"]) != _FORMAT_VERSION:
                raise ValueError(f"{path}: old results format, re-run the simulation to regenerate it.")
            t_amb, t_ext, t_bed = (float(v) for v in d["params"])
            hist = cls(t_amb, t_ext, t_bed, d["nodes"], d["elem_nodes"], d["elem_cells"])
            T, off = d["T"], d["T_offsets"]
            for i in range(len(d["times"])):
                hist.snapshots.append(Snapshot(
                    float(d["times"][i]), T[off[i]:off[i + 1]], int(d["n_active"][i]), str(d["kinds"][i]), d["nozzle"][i]
                ))
        return hist
