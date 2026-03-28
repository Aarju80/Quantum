"""
main.py — Application Entry Point
====================================

Launches the Tkinter-based Quantum-Inspired Task Scheduling Simulator.

Usage
-----
    python main.py

Author : Mini-Project Team
Course : B.Tech (CSE) — Fog Computing & Scheduling
"""

import tkinter as tk
from gui import SchedulerApp


def main() -> None:
    """Create the root window and start the application."""
    root = tk.Tk()

    # Centre the window on screen
    window_width, window_height = 1100, 720
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    x = (screen_w - window_width) // 2
    y = (screen_h - window_height) // 2
    root.geometry(f"{window_width}x{window_height}+{x}+{y}")

    app = SchedulerApp(root)  # noqa: F841  — reference kept by Tk mainloop
    root.mainloop()


if __name__ == "__main__":
    main()