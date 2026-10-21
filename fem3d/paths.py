"""Project folders, so every module and entry point uses the same layout."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"            # simulation settings (*.txt)
GCODE_DIR = ROOT / "gcode"              # input G-code
RESULTS_DIR = ROOT / "output" / "results"  # simulation histories (.npz + .T.f32), logs
RENDERS_DIR = ROOT / "output" / "renders"  # exported GIF / MP4 / PNG

DEFAULT_SETTINGS = CONFIG_DIR / "simulation_settings.txt"
DEFAULT_GCODE = GCODE_DIR / "test_square_prusa.gcode"


def find_gcode(path: str | Path) -> Path:
    """Accept a path as given, or a bare file name from the gcode/ folder."""
    path = Path(path)
    if not path.exists() and (GCODE_DIR / path).exists():
        return GCODE_DIR / path
    return path
