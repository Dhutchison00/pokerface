"""Native OS folder picker dialog for choosing the solver_v2 data folder.

Prints the chosen folder as JSON on stdout: {"path": "..."} (or {"cancelled": true}).
Run standalone:  python -m preflop_hud.folder_select [--initial PATH]
"""
from __future__ import annotations

import json
import os
import sys


def select_folder(initial_dir: str | None = None) -> str | None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except Exception:
        pass

    init = initial_dir if (initial_dir and os.path.isdir(initial_dir)) else os.path.expanduser("~")
    chosen = filedialog.askdirectory(
        parent=root,
        title="Select folder containing extracted poker solver data",
        initialdir=init,
        mustexist=True,
    )
    root.destroy()
    return os.path.normpath(chosen) if chosen else None


if __name__ == "__main__":
    init_arg = None
    if "--initial" in sys.argv:
        idx = sys.argv.index("--initial")
        if idx + 1 < len(sys.argv):
            init_arg = sys.argv[idx + 1]
    folder = select_folder(init_arg)
    sys.stdout.write(json.dumps({"path": folder} if folder else {"cancelled": True}))
    sys.stdout.flush()
