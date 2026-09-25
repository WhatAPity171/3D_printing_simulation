"""
Parse Prusa-style G-code into a toolpath of motion segments (mm, seconds).

Pipeline:
  .gcode -> GCodeTranslation.segments -> FEM advances along segments by dt
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


# token: letter + number (X10.5, F1200, E-0.2, ...)
_TOKEN_RE = re.compile(r"([A-Za-z])([+-]?(?:\d+\.?\d*|\.\d+))")


@dataclass
class ToolpathSegment:
    """One linear move (G0/G1) in mm."""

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


class GCodeTranslation:

    def __init__(self, filename: str | Path):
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
            # other G-codes ignored for v1 (G28, G29, ...)
            return

        if "M" in tokens:
            m = int(tokens["M"])
            if m == 82:
                self.absolute_e = True
            elif m == 83:
                self.absolute_e = False
            # M104/M109/M140/... ignored in v1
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
                )
            )

        self.x, self.y, self.z, self.e = x1, y1, z1, e1

    # --- helpers for the FEM loop ---

    def extrusion_segments(self) -> list[ToolpathSegment]:
        return [s for s in self.segments if s.extruding]

    def total_extrusion_time_s(self) -> float:
        return sum(s.duration_s for s in self.extrusion_segments())

    def sample_extrusion_points(self, step_mm: float = 0.5) -> list[tuple[float, float, float]]:
        """
        Dense XYZ samples along extrusion moves only (mm).
        Useful as a drop-in for MOCK_EXTRUDER_PATH (after unit conversion).
        """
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
        t_ext = self.total_extrusion_time_s()
        return (
            f"{self.filename.name}: {n_all} moves, {n_ext} extrusion, "
            f"extrusion time {t_ext:.2f} s"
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
