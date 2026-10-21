"""Checks for splitting G-code moves into thermal process steps (run with pytest or python)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fem3d.g_code_translation import GCodeTranslation

# F600 = 10 mm/s: each 10 mm move takes 1 s, each 5 mm travel 0.5 s
_GCODE = """G90
M83
G92 X0 Y0 Z0.2 E0
G1 X10 E1 F600
G1 X20 E1
G0 X25
G1 X35 E1
G0 X40
G0 X45
G1 X55 E1
"""


def _parse(text: str) -> GCodeTranslation:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "steps.gcode"
        path.write_text(text, encoding="utf-8")
        return GCodeTranslation(path)


def _summary(steps) -> list[tuple[str, int, float]]:
    return [(s.kind, len(s.segments), round(s.duration_s, 6)) for s in steps]


def test_separate_travel_steps():
    g = _parse(_GCODE)
    steps = list(g.iter_process_steps(2.0))
    assert _summary(steps) == [
        ("extrusion", 2, 2.0),
        ("travel", 1, 0.5),
        ("extrusion", 1, 1.0),
        ("travel", 2, 1.0),
        ("extrusion", 1, 1.0),
    ]


def test_merged_travel_steps():
    g = _parse(_GCODE)
    steps = list(g.iter_process_steps(2.0, merge_travel=True))
    assert _summary(steps) == [
        ("extrusion", 2, 2.0),
        ("extrusion", 3, 2.0),  # travel 0.5 + extrusion 1.0 + travel 0.5
        ("extrusion", 2, 1.5),  # travel 0.5 + extrusion 1.0
    ]
    # every move is kept, in order, and total time is unchanged
    merged = [seg for s in steps for seg in s.segments]
    assert merged == g.segments
    assert abs(sum(s.duration_s for s in steps) - sum(s.duration_s for s in g.segments)) < 1e-9
    # all but the last step reach the target duration
    assert all(s.duration_s >= 2.0 - 1e-9 for s in steps[:-1])


def test_merged_pure_travel_stays_travel():
    g = _parse("G90\nM83\nG92 X0 Y0 Z0.2 E0\nG0 X30 F600\nG1 X40 E1\n")
    steps = list(g.iter_process_steps(2.0, merge_travel=True))
    assert _summary(steps) == [("travel", 1, 3.0), ("extrusion", 1, 1.0)]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: ok")
