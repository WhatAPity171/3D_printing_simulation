"""Checks for the viewer's real-time playback clock (run with pytest)."""

from __future__ import annotations

import time
from types import SimpleNamespace

from fem3d.visualization import Playback, default_speed


def _hist(times):
    return SimpleNamespace(snapshots=[SimpleNamespace(time=t) for t in times])


def test_default_speed_plays_run_in_about_30_s():
    assert default_speed(_hist([10.0 * k for k in range(500)])) == 120  # 4990 s / 30 s ≈ 166× -> closest listed
    assert default_speed(_hist([1.0, 9.0])) == 10                      # short run: slowest listed speed


def test_export_frames_follow_speed():
    p = Playback(_hist([10.0 * k for k in range(101)]))  # 0..1000 s, a snapshot every 10 s
    p.speed = 300                                         # 30 s of print per frame at 10 fps
    frames = p.frames_for_export(fps=10)
    assert frames[0] == 0 and frames[-1] == 100
    assert all(b - a == 3 for a, b in zip(frames, frames[1:-1]))
    p.speed = None
    assert p.frames_for_export(fps=10) == list(range(101))


def test_next_frame_skips_when_drawing_is_slow():
    p = Playback(_hist([10.0 * k for k in range(101)]))
    p.speed = 1000                       # 100 s of print per wall-clock second
    p.start(0)
    assert p.next_frame(0) == 0          # too early for the next snapshot
    time.sleep(0.25)                     # a "slow frame": about 25 s of print passed
    assert p.next_frame(0) >= 2          # skips ahead instead of showing every frame
    p.speed = None
    assert p.next_frame(5) == 6
