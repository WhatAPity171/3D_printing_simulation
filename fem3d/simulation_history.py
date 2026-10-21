from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# v3: nodal temperatures live in a raw float32 sidecar file (<name>.T.f32) next to the .npz
_FORMAT_VERSION = 3


def temperature_file(path: str | Path) -> Path:
    return Path(path).with_suffix(".T.f32")


@dataclass
class Snapshot:
    """Nodal temperatures after one thermal step.

    Elements and nodes are numbered in activation order, so the active part at this
    moment is simply elements [0, n_active) and nodes [0, n_nodes).
    T is read from disk on every access when the history was streamed/loaded,
    so keep a local reference while drawing one frame.
    """

    time: float
    n_active: int            # active elements = the first n_active of SimulationHistory.elem_nodes
    n_nodes: int             # active nodes = the first n_nodes
    t_min: float             # min / max nodal temperature of the active part, °C
    t_max: float
    kind: str = ""           # "extrusion" / "travel" / "end"
    nozzle: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))  # last tip position (mm)
    _T: np.ndarray | None = field(default=None, repr=False)
    _source: tuple[Path, int] | None = field(default=None, repr=False)  # (file, offset in values)

    @property
    def T(self) -> np.ndarray:
        """(n_nodes,) °C, float32."""
        if self._T is not None:
            return self._T
        path, offset = self._source
        return np.fromfile(path, dtype=np.float32, count=self.n_nodes, offset=4 * offset)


@dataclass
class SimulationHistory:
    """
    Geometry of every element that was activated during the run + time series of snapshots,
    independent of the solver, so results can be saved and visualized later.
    Only printed material is stored. With `stream_to`, each snapshot's temperatures go
    straight to disk, so a long run does not keep its history in RAM.
    """

    t_ambient: float = 20.0
    t_extrude: float = 210.0
    t_bed: float = 60.0
    nodes: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))   # (N, 3) mm
    elem_nodes: np.ndarray = field(default_factory=lambda: np.zeros((0, 8), np.int32))  # (E, 8) node indices
    elem_cells: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.int32))  # (E, 3) cell (ex, ey, ez)
    snapshots: list[Snapshot] = field(default_factory=list)
    stream_to: Path | None = None

    def __post_init__(self):
        self._sink = None
        self._written = 0  # values written to the sidecar file

    def record(self, time: float, model, kind: str = "", nozzle=None) -> None:
        """Store the current state of a SparseThermalModel."""
        # geometry is append-only, so views of the latest arrays cover every earlier snapshot
        self.nodes = model.node_xyz.view
        self.elem_nodes = model.elem_nodes.view
        self.elem_cells = model.elem_cells.view
        noz = np.full(3, np.nan) if nozzle is None else np.asarray(nozzle, dtype=float)
        T = model.T.view.astype(np.float32)
        snap = Snapshot(float(time), model.n_elems, len(T), float(T.min()), float(T.max()), kind, noz)
        if self.stream_to is not None:
            if self._sink is None:
                self.stream_to = Path(self.stream_to)
                self.stream_to.parent.mkdir(parents=True, exist_ok=True)
                self._sink = open(temperature_file(self.stream_to), "wb")
            T.tofile(self._sink)
            snap._source = (temperature_file(self.stream_to), self._written)
            self._written += len(T)
        else:
            snap._T = T
        self.snapshots.append(snap)

    def __len__(self) -> int:
        return len(self.snapshots)

    def checkpoint(self) -> Path | None:
        """
        While streaming: flush the temperature file and write the metadata .npz for every
        snapshot recorded so far, so an interrupted run can still be loaded.
        Uncompressed (fast); the final save() compresses.
        """
        if self._sink is None:
            return None
        self._sink.flush()
        os.fsync(self._sink.fileno())
        self._write_meta(self.stream_to, compressed=False)
        return self.stream_to

    def save(self, path: str | Path | None = None) -> Path:
        """Write geometry + snapshot metadata (.npz) and, if not streamed, the temperature file."""
        if self._sink is not None:
            self._sink.close()
            self._sink = None
        path = Path(path) if path is not None else self.stream_to
        if path is None:
            raise ValueError("No path given and history was not streamed.")
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.stream_to is None or Path(path) != Path(self.stream_to):
            with open(temperature_file(path), "wb") as f:
                for x in self.snapshots:
                    x.T.tofile(f)
        self._write_meta(path, compressed=True)
        return path

    def _write_meta(self, path: Path, compressed: bool) -> None:
        """Write the .npz via a temporary file + rename, so a crash never leaves a broken file."""
        s = self.snapshots
        tmp = Path(str(path) + ".tmp")
        with open(tmp, "wb") as f:
            (np.savez_compressed if compressed else np.savez)(
                f,
                version=_FORMAT_VERSION,
                nodes=self.nodes,
                elem_nodes=self.elem_nodes,
                elem_cells=self.elem_cells,
                params=np.array([self.t_ambient, self.t_extrude, self.t_bed]),
                times=np.array([x.time for x in s]),
                n_active=np.array([x.n_active for x in s], dtype=np.int64),
                n_nodes=np.array([x.n_nodes for x in s], dtype=np.int64),
                t_range=np.array([(x.t_min, x.t_max) for x in s]).reshape(len(s), 2),
                kinds=np.array([x.kind for x in s], dtype=str),
                nozzle=np.array([x.nozzle for x in s]).reshape(len(s), 3),
            )
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str | Path) -> SimulationHistory:
        path = Path(path)
        with np.load(path) as d:
            if "version" not in d or int(d["version"]) != _FORMAT_VERSION:
                raise ValueError(f"{path}: old results format, re-run the simulation to regenerate it.")
            t_amb, t_ext, t_bed = (float(v) for v in d["params"])
            hist = cls(t_amb, t_ext, t_bed, d["nodes"], d["elem_nodes"], d["elem_cells"])
            tfile = temperature_file(path)
            sizes = d["n_nodes"]
            offsets = np.concatenate([[0], np.cumsum(sizes)])
            for i in range(len(d["times"])):
                lo, hi = d["t_range"][i]
                hist.snapshots.append(Snapshot(
                    float(d["times"][i]), int(d["n_active"][i]), int(sizes[i]), float(lo), float(hi),
                    str(d["kinds"][i]), d["nozzle"][i], _source=(tfile, int(offsets[i])),
                ))
        return hist
