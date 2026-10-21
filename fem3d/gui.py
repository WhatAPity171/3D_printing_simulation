"""
Main window: choose a .gcode file (and settings), run the thermal FEM simulation
in the background, then browse the temperature field in an embedded viewer.

    python main.py          (from the repository root)
    python -m fem3d
"""
from __future__ import annotations

import contextlib
import queue
import re
import threading
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from .full_simulation import full_simulation  # noqa: E402
from .paths import DEFAULT_GCODE, DEFAULT_SETTINGS, RENDERS_DIR, RESULTS_DIR  # noqa: E402
from .simulation_history import SimulationHistory  # noqa: E402
from .visualization import (  # noqa: E402
    PLAYBACK_SPEEDS,
    Playback,
    TemperatureView,
    save_animation,
    save_snapshot,
    speed_label,
)
_STEP_RE = re.compile(r"^--- step (\d+)/(\d+)")


class _QueueWriter:
    """File-like object that forwards print() output from the worker thread to the GUI."""

    def __init__(self, q: queue.Queue):
        self.q = q

    def write(self, text: str) -> int:
        if text:
            self.q.put(("log", text))
        return len(text)

    def flush(self) -> None:
        pass


class ViewerWindow(tk.Toplevel):
    """Embedded TemperatureView with a step slider, play/pause and export buttons."""

    def __init__(self, master: tk.Misc, hist: SimulationHistory, title: str):
        super().__init__(master)
        self.title(f"Temperature field — {title}")
        self.geometry("1350x780")
        self.hist = hist
        self.n = len(hist)
        self._play_job: str | None = None

        fig = Figure(figsize=(13, 6.2))
        self.canvas = FigureCanvasTkAgg(fig, master=self)
        self.view = TemperatureView(hist, fig=fig)
        self.view.connect_mouse()

        controls = ttk.Frame(self, padding=(8, 4))
        controls.pack(side=tk.BOTTOM, fill=tk.X)
        self.play_btn = ttk.Button(controls, text="▶ Play", width=9, command=self.toggle_play)
        self.play_btn.pack(side=tk.LEFT)
        ttk.Button(controls, text="◀", width=3, command=lambda: self.goto(self.idx - 1)).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(controls, text="▶", width=3, command=lambda: self.goto(self.idx + 1)).pack(side=tk.LEFT)

        self.slider = ttk.Scale(controls, from_=1, to=self.n, orient=tk.HORIZONTAL,
                                command=lambda v: self.goto(int(round(float(v))) - 1))
        self.slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10)
        self.step_lbl = ttk.Label(controls, width=12)
        self.step_lbl.pack(side=tk.LEFT)

        # playback speed relative to the real print time; slow-to-draw frames are skipped
        self.player = Playback(hist)
        ttk.Label(controls, text="Speed:").pack(side=tk.LEFT, padx=(10, 2))
        self.speed_box = ttk.Combobox(controls, state="readonly", width=17,
                                      values=[speed_label(s) for s in PLAYBACK_SPEEDS])
        self.speed_box.current(PLAYBACK_SPEEDS.index(self.player.speed))
        self.speed_box.bind("<<ComboboxSelected>>", lambda e: self._set_speed())
        self.speed_box.pack(side=tk.LEFT)
        self.speed_lbl = ttk.Label(controls, width=18, foreground="gray30")
        self.speed_lbl.pack(side=tk.LEFT, padx=(4, 0))
        self.speed_lbl.config(text=self.player.duration_text())

        ttk.Button(controls, text="Save PNG…", command=self.save_png).pack(side=tk.LEFT, padx=(10, 0))
        ttk.Button(controls, text="Save GIF…", command=self.save_gif).pack(side=tk.LEFT, padx=(4, 0))

        NavigationToolbar2Tk(self.canvas, self).update()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.bind("<Left>", lambda e: self.goto(self.idx - 1))
        self.bind("<Right>", lambda e: self.goto(self.idx + 1))
        self.bind("<space>", lambda e: self.toggle_play())
        self.protocol("WM_DELETE_WINDOW", self.close)

        self.idx = -1
        self.goto(self.n - 1)

    def goto(self, idx: int, now: bool = False) -> None:
        idx = max(0, min(self.n - 1, idx))
        if idx == self.idx:
            return
        self.idx = idx
        self.slider.set(idx + 1)
        self.step_lbl.config(text=f"step {idx + 1}/{self.n}")
        self.view.draw(idx)
        if now:
            self.canvas.draw()  # during playback: draw before the next tick, so the clock can skip ahead
        else:
            self.canvas.draw_idle()
        if self._play_job and not now:  # moved by hand while playing: continue from here
            self.player.start(idx)

    def _set_speed(self) -> None:
        self.player.speed = PLAYBACK_SPEEDS[self.speed_box.current()]
        self.speed_lbl.config(text=self.player.duration_text())
        self.player.start(max(self.idx, 0))

    def toggle_play(self) -> None:
        if self._play_job:
            self.after_cancel(self._play_job)
            self._play_job = None
            self.play_btn.config(text="▶ Play")
            return
        if self.idx >= self.n - 1:
            self.goto(0)
        self.play_btn.config(text="⏸ Pause")
        self.player.start(self.idx)
        self._play_job = self.after(1, self._tick)

    def _tick(self) -> None:
        if self.idx >= self.n - 1:
            self._play_job = None
            self.play_btn.config(text="▶ Play")
            return
        nxt = self.player.next_frame(self.idx)
        if nxt != self.idx:
            self.goto(nxt, now=True)
        self._play_job = self.after(15, self._tick)

    def save_png(self) -> None:
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".png", initialdir=RENDERS_DIR,
                                            filetypes=[("PNG image", "*.png")])
        if path:
            save_snapshot(self.hist, path, frame=self.idx)

    def save_gif(self) -> None:
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".gif", initialdir=RENDERS_DIR,
                                            filetypes=[("GIF animation", "*.gif"), ("MP4 video (ffmpeg)", "*.mp4")])
        if not path:
            return
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            fps = self.player.export_fps()
            save_animation(self.hist, path, fps=fps, frames=self.player.frames_for_export(fps))
        except Exception as exc:  # e.g. ffmpeg missing for .mp4
            messagebox.showerror("Save failed", str(exc), parent=self)
        finally:
            self.config(cursor="")

    def close(self) -> None:
        if self._play_job:
            self.after_cancel(self._play_job)
        self.view.close()
        self.destroy()


class MainWindow(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("FEM 3D printing — thermal simulation")
        self.geometry("820x560")
        self.minsize(640, 420)

        self.q: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self.history: SimulationHistory | None = None

        self.gcode_var = tk.StringVar(value=str(DEFAULT_GCODE))
        self.settings_var = tk.StringVar(value=str(DEFAULT_SETTINGS))
        self.auto_open_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Choose a G-code file and press Run.")

        frm = ttk.Frame(self, padding=10)
        frm.pack(fill=tk.BOTH, expand=True)
        frm.columnconfigure(1, weight=1)

        ttk.Label(frm, text="G-code:").grid(row=0, column=0, sticky="w")
        ttk.Entry(frm, textvariable=self.gcode_var).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(frm, text="Browse…", command=self.pick_gcode).grid(row=0, column=2)

        ttk.Label(frm, text="Settings:").grid(row=1, column=0, sticky="w", pady=(4, 0))
        ttk.Entry(frm, textvariable=self.settings_var).grid(row=1, column=1, sticky="ew", padx=6, pady=(4, 0))
        ttk.Button(frm, text="Browse…", command=self.pick_settings).grid(row=1, column=2, pady=(4, 0))

        btns = ttk.Frame(frm)
        btns.grid(row=2, column=0, columnspan=3, sticky="ew", pady=8)
        self.run_btn = ttk.Button(btns, text="Run simulation", command=self.run)
        self.run_btn.pack(side=tk.LEFT)
        self.viz_btn = ttk.Button(btns, text="Show visualization", command=self.open_viewer, state=tk.DISABLED)
        self.viz_btn.pack(side=tk.LEFT, padx=6)
        ttk.Button(btns, text="Load results (.npz)…", command=self.load_results).pack(side=tk.LEFT)
        ttk.Checkbutton(btns, text="Open visualization when done", variable=self.auto_open_var).pack(side=tk.RIGHT)

        self.progress = ttk.Progressbar(frm, mode="determinate")
        self.progress.grid(row=3, column=0, columnspan=3, sticky="ew")
        ttk.Label(frm, textvariable=self.status_var).grid(row=4, column=0, columnspan=3, sticky="w", pady=(4, 6))

        log_frame = ttk.Frame(frm)
        log_frame.grid(row=5, column=0, columnspan=3, sticky="nsew")
        frm.rowconfigure(5, weight=1)
        self.log = tk.Text(log_frame, wrap=tk.NONE, height=20, font=("Consolas", 9), state=tk.DISABLED)
        sb = ttk.Scrollbar(log_frame, command=self.log.yview)
        self.log.config(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        RENDERS_DIR.mkdir(parents=True, exist_ok=True)
        self.after(100, self._poll_queue)

    # --- file pickers -------------------------------------------------------
    def pick_gcode(self) -> None:
        path = filedialog.askopenfilename(
            parent=self, title="Choose G-code", initialdir=Path(self.gcode_var.get()).parent,
            filetypes=[("G-code", "*.gcode *.gco *.g"), ("All files", "*.*")],
        )
        if path:
            self.gcode_var.set(path)

    def pick_settings(self) -> None:
        path = filedialog.askopenfilename(
            parent=self, title="Choose simulation settings", initialdir=Path(self.settings_var.get()).parent,
            filetypes=[("Text", "*.txt"), ("All files", "*.*")],
        )
        if path:
            self.settings_var.set(path)

    def load_results(self) -> None:
        path = filedialog.askopenfilename(parent=self, title="Load simulation history", initialdir=RESULTS_DIR,
                                          filetypes=[("Simulation history", "*.npz")])
        if not path:
            return
        try:
            self.history = SimulationHistory.load(path)
        except Exception as exc:
            messagebox.showerror("Load failed", str(exc), parent=self)
            return
        self.viz_btn.config(state=tk.NORMAL if len(self.history) else tk.DISABLED)
        self.status_var.set(f"Loaded {len(self.history)} snapshots from {Path(path).name}")
        self.open_viewer(Path(path).stem)

    # --- simulation ---------------------------------------------------------
    def run(self) -> None:
        gcode = Path(self.gcode_var.get())
        settings = Path(self.settings_var.get())
        for p, what in ((gcode, "G-code"), (settings, "Settings")):
            if not p.is_file():
                messagebox.showerror("File not found", f"{what} file does not exist:\n{p}", parent=self)
                return

        self.run_btn.config(state=tk.DISABLED)
        self.viz_btn.config(state=tk.DISABLED)
        self.progress.config(value=0, maximum=1)
        self.log.config(state=tk.NORMAL)
        self.log.delete("1.0", tk.END)
        self.log.config(state=tk.DISABLED)
        self.status_var.set(f"Running simulation for {gcode.name}…")

        history_path = RESULTS_DIR / f"{gcode.stem}.npz"
        self.worker = threading.Thread(target=self._worker, args=(gcode, settings, history_path), daemon=True)
        self.worker.start()

    def _worker(self, gcode: Path, settings: Path, history_path: Path) -> None:
        try:
            with contextlib.redirect_stdout(_QueueWriter(self.q)):
                *_, history = full_simulation(gcode, settings_path=settings, history_path=history_path)
            self.q.put(("done", (history, gcode.name)))
        except Exception:
            self.q.put(("error", traceback.format_exc()))

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "log":
                    self._append_log(payload)
                elif kind == "done":
                    self._on_done(*payload)
                elif kind == "error":
                    self._append_log(payload)
                    self.status_var.set("Simulation failed — see log.")
                    self.run_btn.config(state=tk.NORMAL)
                    messagebox.showerror("Simulation failed", payload.strip().splitlines()[-1], parent=self)
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def _append_log(self, text: str) -> None:
        for line in text.splitlines():
            m = _STEP_RE.match(line)
            if m:
                i, n = int(m.group(1)), int(m.group(2))
                self.progress.config(maximum=n, value=i)
                self.status_var.set(f"Step {i}/{n}")
        self.log.config(state=tk.NORMAL)
        self.log.insert(tk.END, text)
        self.log.see(tk.END)
        self.log.config(state=tk.DISABLED)

    def _on_done(self, history: SimulationHistory, name: str) -> None:
        self.history = history
        self.run_btn.config(state=tk.NORMAL)
        self.progress.config(value=self.progress["maximum"])
        if not len(history):
            self.status_var.set("Done, but no thermal steps were recorded (nothing was printed inside the mesh?).")
            return
        self.viz_btn.config(state=tk.NORMAL)
        self.status_var.set(f"Done: {len(history)} snapshots, t = {history.snapshots[-1].time:.2f} s "
                            f"— saved to output/results/{Path(name).stem}.npz")
        if self.auto_open_var.get():
            self.open_viewer(name)

    def open_viewer(self, title: str | None = None) -> None:
        if self.history is None or not len(self.history):
            return
        ViewerWindow(self, self.history, title or Path(self.gcode_var.get()).name)


if __name__ == "__main__":
    MainWindow().mainloop()
