"""Checks for G2/G3 arc parsing in g_code_translation (run with pytest or python)."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

from fem3d.g_code_translation import ARC_CHORD_TOL_MM, ARC_MAX_SEG_MM, GCodeTranslation


def _parse(text: str) -> GCodeTranslation:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "arc.gcode"
        path.write_text(text, encoding="utf-8")
        return GCodeTranslation(path)


def _check_on_circle(segments: list, cx: float, cy: float, r: float) -> None:
    for s in segments:
        for x, y in ((s.x0, s.y0), (s.x1, s.y1)):
            assert abs(math.hypot(x - cx, y - cy) - r) < 1e-6
        # chord midpoint must stay within the chord tolerance of the arc
        mx, my = (s.x0 + s.x1) / 2.0, (s.y0 + s.y1) / 2.0
        assert r - math.hypot(mx - cx, my - cy) <= ARC_CHORD_TOL_MM + 1e-9
        assert s.length_mm <= ARC_MAX_SEG_MM + 1e-9


def _close_to_arc(length: float, arc_length: float, r: float) -> bool:
    # chords are slightly shorter than the arc: relative deficit ~ tol / (3 r)
    deficit = arc_length - length
    return -1e-9 <= deficit <= (ARC_CHORD_TOL_MM / (3.0 * r) + 1e-3) * arc_length


def _check_chain(gct: GCodeTranslation) -> None:
    for a, b in zip(gct.segments, gct.segments[1:]):
        assert (a.x1, a.y1, a.z1, a.e1) == (b.x0, b.y0, b.z0, b.e0)


def test_quarter_arc_ccw():
    r = 10.0
    gct = _parse(
        "G90\nM82\nG92 E0\nG1 X10 Y0 Z0.2 F1200\n"
        "G3 X0 Y10 I-10 J0 E2.0\n"
    )
    arc = [s for s in gct.segments if s.line_no == 5]
    assert len(arc) > 1
    assert all(s.extruding for s in arc)
    _check_on_circle(arc, 0.0, 0.0, r)
    length = sum(s.length_mm for s in arc)
    assert _close_to_arc(length, math.pi * r / 2.0, r)
    assert arc[0].e0 == 0.0 and abs(arc[-1].e1 - 2.0) < 1e-12
    # E spread proportionally to length
    for s in arc:
        assert abs((s.e1 - s.e0) / s.length_mm - 2.0 / length) < 1e-3
    # CCW from +X to +Y passes through the first quadrant
    assert all(s.x1 >= -1e-9 and s.y1 >= -1e-9 for s in arc)
    assert (gct.x, gct.y, gct.e) == (0.0, 10.0, 2.0)


def test_quarter_arc_cw_relative_e():
    r = 5.0
    gct = _parse(
        "G90\nM83\nG1 X5 Y0 F600\n"
        "G2 X0 Y-5 I-5 J0 E0.5\n"
        "G1 X0 Y-10 E0.1\n"
    )
    arc = [s for s in gct.segments if s.line_no == 4]
    _check_on_circle(arc, 0.0, 0.0, r)
    for s in arc:
        assert s.y1 <= 1e-9 and s.x1 >= -1e-9  # fourth quadrant
    assert _close_to_arc(sum(s.length_mm for s in arc), math.pi * r / 2.0, r)
    assert abs(sum(s.e1 - s.e0 for s in arc) - 0.5) < 1e-12
    # the next G1 starts at the arc end point
    nxt = gct.segments[-1]
    assert (nxt.x0, nxt.y0) == (0.0, -5.0)
    assert abs(nxt.e1 - 0.6) < 1e-12


def test_full_circle():
    r = 3.0
    gct = _parse(
        "G90\nM82\nG92 E0\nG1 X13 Y20 F1200\n"
        "G3 X13 Y20 I-3 J0 E1.5\n"
    )
    arc = [s for s in gct.segments if s.line_no == 5]
    _check_on_circle(arc, 10.0, 20.0, r)
    assert _close_to_arc(sum(s.length_mm for s in arc), 2.0 * math.pi * r, r)
    assert abs(arc[-1].e1 - 1.5) < 1e-12
    assert (arc[-1].x1, arc[-1].y1) == (13.0, 20.0)
    _check_chain(gct)


def test_helical_and_relative_xyz():
    gct = _parse(
        "G91\nM83\n"
        "G3 X0 Y0 I-2 J0 Z1.0 E0.4 F600\n"
    )
    arc = gct.segments
    assert abs(arc[-1].z1 - 1.0) < 1e-12
    for s in arc:
        assert abs(math.hypot(s.x1 + 2.0, s.y1) - 2.0) < 1e-6
    # Z rises linearly with arc length
    dz = [s.z1 - s.z0 for s in arc]
    assert max(dz) - min(dz) < 1e-12
    _check_chain(gct)


def test_r_form():
    # short CW arc (R > 0) from (0,0) to (2,0) with centre (1,-1)
    r = math.sqrt(2.0)
    gct = _parse(f"G90\nG2 X2 Y0 R{r:.9f} F600\n")
    for s in gct.segments:
        assert abs(math.hypot(s.x1 - 1.0, s.y1 + 1.0) - r) < 1e-6
        assert s.y1 >= -1e-9
        assert not s.extruding
    assert _close_to_arc(sum(s.length_mm for s in gct.segments), r * math.pi / 2.0, r)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: OK")
