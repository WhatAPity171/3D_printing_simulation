
from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


# token: letter + number (X10.5, F1200, E-0.2, ...)
_TOKEN_RE = re.compile(r"([A-Za-z])([+-]?(?:\d+\.?\d*|\.\d+))")

# arc linearization (G2/G3): max chord deviation and max chord length in mm
ARC_CHORD_TOL_MM = 0.05
ARC_MAX_SEG_MM = 1.0


@dataclass
class ToolpathSegment:
    """One linear move in mm (G0/G1, or one chord of a G2/G3 arc)."""

    x0: float
    y0: float
    z0: float
    x1: float
    y1: float
    z1: float
    feedrate_mm_min: float
    extruding: bool
    e0: float
    e1: float
    line_no: int
    T_extrude: float = 210.0
    raw: str = ""

    @property
    def length_mm(self) -> float:
        dx = self.x1 - self.x0
        dy = self.y1 - self.y0
        dz = self.z1 - self.z0
        return (dx * dx + dy * dy + dz * dz) ** 0.5

    @property
    def duration_s(self) -> float:
        if self.feedrate_mm_min <= 0.0 or self.length_mm <= 0.0:
            return 0.0
        return self.length_mm / (self.feedrate_mm_min / 60.0)

    def point_at(self, t: float) -> tuple[float, float, float]:
        """Position at local time t in [0, duration_s]."""
        dur = self.duration_s
        if dur <= 0.0:
            return self.x1, self.y1, self.z1
        a = max(0.0, min(1.0, t / dur))
        return (
            self.x0 + a * (self.x1 - self.x0),
            self.y0 + a * (self.y1 - self.y0),
            self.z0 + a * (self.z1 - self.z0),
        )


@dataclass
class ExtrusionBatch:
    """Extrusion moves grouped for one thermal step (real print time in duration_s)."""

    segments: list[ToolpathSegment]
    duration_s: float


@dataclass
class ProcessStep:
    """One thermal step: extrusion (deposition) or travel (cooling only), in file order."""

    extruding: bool
    segments: list[ToolpathSegment]
    duration_s: float

    @property
    def kind(self) -> str:
        return "extrusion" if self.extruding else "travel"


class GCodeTranslation:

    def __init__(
        self,
        filename: str | Path,
        *,
        initial_hotend_temp: float = 210.0,
    ):
        self.filename = Path(filename)
        self.segments: list[ToolpathSegment] = []
        self.warnings: list[str] = []

        # modal state
        self.absolute_xyz = True
        self.absolute_e = True
        self.unit_scale = 1.0  # mm; G20 -> 25.4
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.e = 0.0
        self.f = 1200.0  # mm/min default

        self.T_extrude = float(initial_hotend_temp)

        self.parse()

    def parse(self) -> list[ToolpathSegment]:
        self.segments.clear()
        self.warnings.clear()

        text = self.filename.read_text(encoding="utf-8", errors="replace")
        for line_no, raw in enumerate(text.splitlines(), start=1):
            self._parse_line(raw, line_no)
        return self.segments

    def _parse_line(self, raw: str, line_no: int) -> None:
        # strip ; comments and parenthetical comments
        line = raw.split(";", 1)[0]
        line = re.sub(r"\(.*?\)", "", line).strip()
        if not line:
            return
        tokens: dict[str, float] = {}
        for m in _TOKEN_RE.finditer(line):
            key = m.group(1).upper()
            value = float(m.group(2))
            tokens[key] = value
        if not tokens:
            return

        # unit / positioning modes
        if "G" in tokens:
            g = int(tokens["G"])
            if g == 20:
                self.unit_scale = 25.4  # inch -> mm
                return
            if g == 21:
                self.unit_scale = 1.0
                return
            if g == 90:
                self.absolute_xyz = True
                return
            if g == 91:
                self.absolute_xyz = False
                return
            if g == 92:
                if "E" in tokens:
                    self.e = tokens["E"] * self.unit_scale
                if "X" in tokens:
                    self.x = tokens["X"] * self.unit_scale
                if "Y" in tokens:
                    self.y = tokens["Y"] * self.unit_scale
                if "Z" in tokens:
                    self.z = tokens["Z"] * self.unit_scale
                return
            if g in (0, 1):
                self._parse_move(tokens, line_no, raw, travel=(g == 0))
                return
            if g in (2, 3):
                self._parse_arc(tokens, line_no, raw, clockwise=(g == 2))
                return
            # other G-codes ignored for v1 (G28, G29, ...)
            return

        if "M" in tokens:
            m = int(tokens["M"])
            if m == 82:
                self.absolute_e = True
            elif m == 83:
                self.absolute_e = False
            elif m in (104, 109): #No way to predict how long is the heating going to take for these, so we just replace the temperature 
                if "S" in tokens:
                    self.T_extrude = tokens["S"]
            # M140/M190... ignored — Bed temperature is rarely changed during printing, we set value in simulation_settings.txt
            return

        # bare axis words without G → treat as G1 (Prusa sometimes relies on modal G1)
        if any(k in tokens for k in ("X", "Y", "Z", "E", "F")):
            self._parse_move(tokens, line_no, raw, travel=False)

    def _parse_move(self, tokens: dict, line_no: int, raw: str, travel: bool) -> None:
        if "F" in tokens:
            self.f = tokens["F"] * self.unit_scale  # mm/min

        x0, y0, z0, e0 = self.x, self.y, self.z, self.e

        def axis(name: str, current: float) -> float:
            if name not in tokens:
                return current
            val = tokens[name] * self.unit_scale
            if name == "E":
                return val if self.absolute_e else current + val
            return val if self.absolute_xyz else current + val

        x1 = axis("X", x0)
        y1 = axis("Y", y0)
        z1 = axis("Z", z0)
        e1 = axis("E", e0)

        moved = abs(x1 - x0) + abs(y1 - y0) + abs(z1 - z0) > 1e-12
        # deposition only when filament is pushed AND the nozzle moves in XYZ
        extruding = (not travel) and (e1 > e0 + 1e-9) and moved
        if moved:
            self.segments.append(
                ToolpathSegment(
                    x0=x0, y0=y0, z0=z0,
                    x1=x1, y1=y1, z1=z1,
                    feedrate_mm_min=self.f,
                    extruding=extruding,
                    e0=e0, e1=e1,
                    line_no=line_no,
                    raw=raw.strip(),
                    T_extrude=self.T_extrude,
                )
            )

        self.x, self.y, self.z, self.e = x1, y1, z1, e1

    def _parse_arc(self, tokens: dict, line_no: int, raw: str, clockwise: bool) -> None:
        """G2 (CW) / G3 (CCW) arc in the XY plane, split into linear segments."""
        if "I" not in tokens and "J" not in tokens and "R" not in tokens:
            # no arc geometry -> behaves like a linear move
            self._parse_move(tokens, line_no, raw, travel=False)
            return
        if "F" in tokens:
            self.f = tokens["F"] * self.unit_scale  # mm/min

        x0, y0, z0, e0 = self.x, self.y, self.z, self.e

        def axis(name: str, current: float) -> float:
            if name not in tokens:
                return current
            val = tokens[name] * self.unit_scale
            if name == "E":
                return val if self.absolute_e else current + val
            return val if self.absolute_xyz else current + val

        x1 = axis("X", x0)
        y1 = axis("Y", y0)
        z1 = axis("Z", z0)
        e1 = axis("E", e0)

        # arc centre: I/J are always relative to the start point
        if "I" in tokens or "J" in tokens:
            cx = x0 + tokens.get("I", 0.0) * self.unit_scale
            cy = y0 + tokens.get("J", 0.0) * self.unit_scale
        else:
            r = tokens["R"] * self.unit_scale
            dx, dy = x1 - x0, y1 - y0
            d = math.hypot(dx, dy)
            if d < 1e-12 or abs(r) < 1e-12:
                self.warnings.append(f"L{line_no}: R-form arc with zero chord/radius ignored")
                self.x, self.y, self.z, self.e = x1, y1, z1, e1
                return
            h = math.sqrt(max(0.0, r * r - d * d / 4.0))
            # R > 0: short arc (<= 180 deg), R < 0: long arc
            sign = 1.0 if clockwise == (r < 0.0) else -1.0
            cx = (x0 + x1) / 2.0 - sign * h * dy / d
            cy = (y0 + y1) / 2.0 + sign * h * dx / d

        radius = math.hypot(x0 - cx, y0 - cy)
        if radius < 1e-9:
            self.warnings.append(f"L{line_no}: arc with zero radius treated as linear move")
            self.x, self.y, self.z, self.e = x0, y0, z0, e0
            self._parse_move(tokens, line_no, raw, travel=False)
            return

        a0 = math.atan2(y0 - cy, x0 - cx)
        a1 = math.atan2(y1 - cy, x1 - cx)
        sweep = a1 - a0
        if clockwise:
            if sweep >= -1e-9:
                sweep -= 2.0 * math.pi
        elif sweep <= 1e-9:
            sweep += 2.0 * math.pi
        # end == start -> full circle (handled by the wrap above)

        # angular step limited by chord tolerance and max chord length
        if ARC_CHORD_TOL_MM < radius:
            d_tol = 2.0 * math.acos(1.0 - ARC_CHORD_TOL_MM / radius)
        else:
            d_tol = math.pi
        d_len = 2.0 * math.asin(min(1.0, ARC_MAX_SEG_MM / (2.0 * radius)))
        n = max(1, math.ceil(abs(sweep) / min(d_tol, d_len)))

        extruding = e1 > e0 + 1e-9
        px, py, pz, pe = x0, y0, z0, e0
        for i in range(1, n + 1):
            if i == n:
                qx, qy, qz, qe = x1, y1, z1, e1
            else:
                a = i / n
                ang = a0 + a * sweep
                qx = cx + radius * math.cos(ang)
                qy = cy + radius * math.sin(ang)
                qz = z0 + a * (z1 - z0)
                qe = e0 + a * (e1 - e0)
            if abs(qx - px) + abs(qy - py) + abs(qz - pz) > 1e-12:
                self.segments.append(
                    ToolpathSegment(
                        x0=px, y0=py, z0=pz,
                        x1=qx, y1=qy, z1=qz,
                        feedrate_mm_min=self.f,
                        extruding=extruding,
                        e0=pe, e1=qe,
                        line_no=line_no,
                        raw=raw.strip(),
                        T_extrude=self.T_extrude,
                    )
                )
            px, py, pz, pe = qx, qy, qz, qe

        self.x, self.y, self.z, self.e = x1, y1, z1, e1

    # --- helpers for the FEM loop ---

    def extrusion_segments(self) -> list[ToolpathSegment]:
        return [s for s in self.segments if s.extruding]

    def travel_segments(self) -> list[ToolpathSegment]:
        return [s for s in self.segments if not s.extruding]

    def total_extrusion_time_s(self) -> float:
        return sum(s.duration_s for s in self.extrusion_segments())

    def total_travel_time_s(self) -> float:
        return sum(s.duration_s for s in self.travel_segments())

    def iter_process_steps(self, dt_target: float, merge_travel: bool = False) -> Iterator[ProcessStep]:
        """
        Walk moves in G-code order. Yields extrusion and travel steps for thermal solves.

        Extrusion runs are split when accumulated print time >= dt_target. Travel runs
        split the same way; a switch extrusion<->travel flushes the pending partial batch.

        merge_travel=True: moves are batched by time only, so short travels join the
        neighboring extrusion in one step (far fewer, longer steps). A step is
        "extrusion" if it contains any extruding move; only those deposit material.
        """
        if dt_target <= 0.0:
            raise ValueError("dt_target must be positive")

        if merge_travel:
            buf: list[ToolpathSegment] = []
            t = 0.0
            for seg in self.segments:
                buf.append(seg)
                t += seg.duration_s
                if t >= dt_target:
                    yield ProcessStep(any(s.extruding for s in buf), buf, t)
                    buf, t = [], 0.0
            if buf:
                yield ProcessStep(any(s.extruding for s in buf), buf, t)
            return

        ext_buf: list[ToolpathSegment] = []
        ext_t = 0.0
        trv_buf: list[ToolpathSegment] = []
        trv_t = 0.0

        def flush_ext() -> ProcessStep | None:
            nonlocal ext_buf, ext_t
            if not ext_buf:
                return None
            step = ProcessStep(True, list(ext_buf), ext_t)
            ext_buf, ext_t = [], 0.0
            return step

        def flush_trv() -> ProcessStep | None:
            nonlocal trv_buf, trv_t
            if not trv_buf:
                return None
            step = ProcessStep(False, list(trv_buf), trv_t)
            trv_buf, trv_t = [], 0.0
            return step

        for seg in self.segments:
            if seg.extruding:
                pending = flush_trv()
                if pending is not None:
                    yield pending
                ext_buf.append(seg)
                ext_t += seg.duration_s
                if ext_t >= dt_target:
                    pending = flush_ext()
                    if pending is not None:
                        yield pending
            else:
                pending = flush_ext()
                if pending is not None:
                    yield pending
                trv_buf.append(seg)
                trv_t += seg.duration_s
                if trv_t >= dt_target:
                    pending = flush_trv()
                    if pending is not None:
                        yield pending

        pending = flush_ext()
        if pending is not None:
            yield pending
        pending = flush_trv()
        if pending is not None:
            yield pending

    def iter_extrusion_batches(self, dt_target: float) -> Iterator[ExtrusionBatch]:
        """
        Group extrusion segments until accumulated duration_s >= dt_target, then yield.
        """
        if dt_target <= 0.0:
            raise ValueError("dt_target must be positive")

        batch: list[ToolpathSegment] = []
        accum = 0.0

        for seg in self.extrusion_segments():
            batch.append(seg)
            accum += seg.duration_s
            if accum >= dt_target:
                yield ExtrusionBatch(list(batch), accum)
                batch = []
                accum = 0.0

        if batch:
            yield ExtrusionBatch(list(batch), accum)

    def sample_extrusion_points(self, step_mm: float = 0.5) -> list[tuple[float, float, float]]:
        if step_mm <= 0.0:
            raise ValueError("step_mm must be positive")

        points: list[tuple[float, float, float]] = []
        for seg in self.extrusion_segments():
            length = seg.length_mm
            if length <= 1e-12:
                points.append((seg.x1, seg.y1, seg.z1))
                continue
            n = max(1, int(length / step_mm))
            for i in range(0, n + 1):
                a = i / n
                pt = (
                        seg.x0 + a * (seg.x1 - seg.x0),
                        seg.y0 + a * (seg.y1 - seg.y0),
                        seg.z0 + a * (seg.z1 - seg.z0),
                    )
                if pt not in points:
                    points.append(pt)
        return points

    def summary(self) -> str:
        n_all = len(self.segments)
        n_ext = len(self.extrusion_segments())
        n_trv = len(self.travel_segments())
        t_ext = self.total_extrusion_time_s()
        t_trv = self.total_travel_time_s()
        return (
            f"{self.filename.name}: {n_all} moves, {n_ext} extrusion ({t_ext:.2f} s), "
            f"{n_trv} travel ({t_trv:.2f} s), total {t_ext + t_trv:.2f} s"
        )


BASE_DIR = Path(__file__).resolve().parent


if __name__ == "__main__":
    path = BASE_DIR / "test_square_prusa.gcode"
    gct = GCodeTranslation(path)
    print(gct.summary())
    print()
    for s in gct.segments:
        kind = "EXT" if s.extruding else "TRAVEL"
        print(
            f"L{s.line_no:3d} [{kind:6s}] "
            f"({s.x0:6.2f},{s.y0:6.2f},{s.z0:5.2f}) -> "
            f"({s.x1:6.2f},{s.y1:6.2f},{s.z1:5.2f}) "
            f"F={s.feedrate_mm_min:.0f} E {s.e0:.3f}->{s.e1:.3f} "
            f"L={s.length_mm:.2f} mm  dt={s.duration_s:.3f} s"
        )
    print()
    pts = gct.sample_extrusion_points(step_mm=1.0)
    print(f"Sampled extrusion points (step=1 mm): {len(pts)}")
    for p in pts[:12]:
        print(f"  {p}")
    if len(pts) > 12:
        print(f"  ... ({len(pts) - 12} more)")
    print()
    for i, step in enumerate(gct.iter_process_steps(dt_target=2.0), start=1):
        print(
            f"Step {i} [{step.kind:9s}]: {len(step.segments)} segment(s), "
            f"duration={step.duration_s:.3f} s"
        )
