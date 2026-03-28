"""
gui.py — Enhanced Tkinter Graphical User Interface
=====================================================

Provides a premium, dark-themed application window for the
UQSGS v2 task scheduling simulator.

Features:
  • Tabbed interface (Results | Charts | Dashboard)
  • Embedded dual charts (Bar + Pie) in a dedicated Charts tab
  • Live stat-card dashboard with colour-coded KPIs
  • Gradient-style header with quantum branding
  • Hover-animated buttons with rounded feel
  • Professional colour palette and typography

Author : Mini-Project Team
Course : B.Tech (CSE) — Fog Computing & Scheduling
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
from typing import List, Optional

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from fog_nodes import FogEnvironment
from tasks import Task, TaskGenerator
from scheduler import (
    QuantumInspiredScheduler,
    run_parallel_algorithms,
    ALGORITHM_ORDER,
    prepare_tasks_for_environment,
)
from game_theory import GameTheoryScheduler


# ═══════════════════════════════════════════════════════════════════
# COLOUR PALETTE  (Dark-mode, high-contrast, professional)
# ═══════════════════════════════════════════════════════════════════

# Backgrounds
BG_ROOT      = "#0f0f1a"      # Deepest background
BG_PANEL     = "#171728"      # Panels / sidebar
BG_CARD      = "#1f1f35"      # Cards
BG_INPUT     = "#282845"      # Input fields
BG_OUTPUT    = "#10101e"      # Output / console

# Foregrounds
FG_PRIMARY   = "#eaeaff"      # Main text
FG_SECONDARY = "#9595bb"      # Labels / subtitles
FG_DIM       = "#6565a0"      # Muted text

# Accents
ACCENT       = "#7c5cfc"      # Primary purple
ACCENT_GLOW  = "#9b80fc"      # Hover purple
ACCENT_SOFT  = "#3d2d8a"      # Subtle purple tint

GREEN        = "#00c9a7"      # Success / run
GREEN_GLOW   = "#33ffd6"
AMBER        = "#ffb347"      # Warning / mid-load
RED          = "#ff5c5c"      # Danger / reset
RED_GLOW     = "#ff8a8a"
CYAN         = "#4fc3f7"      # Info accent
TEAL         = "#26a69a"

# Chart colours
CHART_BG     = "#14142a"
CHART_GRID   = "#2a2a4a"
BAR_CAP      = "#2c2c50"      # Capacity bar
BAR_LOAD     = "#7c5cfc"      # Load bar
PIE_COLOURS  = ["#7c5cfc", "#00c9a7", "#ff5c5c", "#ffb347",
                "#4fc3f7", "#e040fb", "#ff7043", "#66bb6a",
                "#fdd835", "#ab47bc", "#26c6da", "#d4e157"]

# Fonts
FONT_TITLE   = ("Segoe UI", 16, "bold")
FONT_SUB     = ("Segoe UI", 11)
FONT_LABEL   = ("Segoe UI", 10)
FONT_BOLD    = ("Segoe UI", 10, "bold")
FONT_BTN     = ("Segoe UI", 10, "bold")
FONT_MONO    = ("Consolas", 9)
FONT_STAT_N  = ("Segoe UI", 22, "bold")   # Big stat number
FONT_STAT_L  = ("Segoe UI", 8)            # Stat label


# ═══════════════════════════════════════════════════════════════════
# HOVER HELPER — button colour animation
# ═══════════════════════════════════════════════════════════════════

def _bind_hover(btn: tk.Button, normal: str, hover: str) -> None:
    """Bind mouse enter/leave to swap button background colours."""
    btn.bind("<Enter>", lambda _: btn.configure(bg=hover))
    btn.bind("<Leave>", lambda _: btn.configure(bg=normal))


# ═══════════════════════════════════════════════════════════════════
# SchedulerApp
# ═══════════════════════════════════════════════════════════════════

class SchedulerApp:
    """Premium Tkinter application for the UQSGS v2 fog scheduler."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("UQSGS v2 Task Scheduling in Fog Computing")
        self.root.configure(bg=BG_ROOT)
        self.root.minsize(1100, 750)

        # State
        self.environment: Optional[FogEnvironment] = None
        self.tasks: List[Task] = []
        self.scheduler: Optional[QuantumInspiredScheduler] = None
        self.gt_scheduler: Optional[GameTheoryScheduler] = None
        self.comparison_results: Optional[dict] = None

        # Configure ttk style for Notebook tabs
        self._configure_styles()
        self._build_ui()

    # ═══════════════════════════════════════════════════════════════
    # TTK STYLES
    # ═══════════════════════════════════════════════════════════════

    def _configure_styles(self) -> None:
        """Set up ttk styles for the Notebook and tabs."""
        style = ttk.Style()
        style.theme_use("clam")

        # Notebook body
        style.configure("Dark.TNotebook", background=BG_ROOT, borderwidth=0)
        style.configure(
            "Dark.TNotebook.Tab",
            background=BG_CARD,
            foreground=FG_SECONDARY,
            padding=[14, 6],
            font=FONT_BOLD,
        )
        style.map(
            "Dark.TNotebook.Tab",
            background=[("selected", ACCENT_SOFT), ("!selected", BG_CARD)],
            foreground=[("selected", FG_PRIMARY), ("!selected", FG_SECONDARY)],
        )

    # ═══════════════════════════════════════════════════════════════
    # BUILD UI
    # ═══════════════════════════════════════════════════════════════

    def _build_ui(self) -> None:
        """Construct the entire interface."""

        # ── HEADER ────────────────────────────────────────────────
        header = tk.Frame(self.root, bg=ACCENT, height=56)
        header.pack(fill=tk.X)
        header.pack_propagate(False)

        # Gradient stripe below header
        stripe = tk.Frame(self.root, bg=ACCENT_SOFT, height=3)
        stripe.pack(fill=tk.X)

        tk.Label(
            header,
            text="UQSGS Task Scheduling in Fog Computing",
            font=FONT_TITLE, bg=ACCENT, fg="white", anchor=tk.W,
        ).pack(side=tk.LEFT, padx=16)

        tk.Label(
            header,
            text="B.Tech Mini Project  ",
            font=FONT_SUB, bg=ACCENT, fg="#d0c0ff", anchor=tk.E,
        ).pack(side=tk.RIGHT, padx=16)

        # ── BODY ─────────────────────────────────────────────────
        body = tk.Frame(self.root, bg=BG_ROOT)
        body.pack(fill=tk.BOTH, expand=True, padx=0, pady=0)

        # Left sidebar — controls
        sidebar = tk.Frame(body, bg=BG_PANEL, width=290)
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        sidebar.pack_propagate(False)

        self._build_sidebar(sidebar)

        # Right content — tabbed area
        content = tk.Frame(body, bg=BG_ROOT)
        content.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(2, 0))

        self.notebook = ttk.Notebook(content, style="Dark.TNotebook")
        self.notebook.pack(fill=tk.BOTH, expand=True)

        # Tab 1: Console Output
        tab_console = tk.Frame(self.notebook, bg=BG_OUTPUT)
        self.notebook.add(tab_console, text="  📋  Console Output  ")
        self._build_console_tab(tab_console)

        # Tab 2: Charts
        tab_charts = tk.Frame(self.notebook, bg=BG_ROOT)
        self.notebook.add(tab_charts, text="  📊  Charts  ")
        self.chart_tab = tab_charts

        # Tab 3: Dashboard
        tab_dash = tk.Frame(self.notebook, bg=BG_ROOT)
        self.notebook.add(tab_dash, text="  📈  Dashboard  ")
        self.dash_tab = tab_dash

        # Tab 4: Comparison
        tab_compare = tk.Frame(self.notebook, bg=BG_ROOT)
        self.notebook.add(tab_compare, text="  🧪  Comparison  ")
        self.compare_tab = tab_compare
        self._build_comparison_tab()

        # Tab 5: Game Theory (sub-notebook: Console | Charts | Nash)
        tab_gt = tk.Frame(self.notebook, bg=BG_ROOT)
        self.notebook.add(tab_gt, text="  🎮  Game Theory  ")
        self._build_game_theory_tab(tab_gt)

        # ── STATUS BAR ───────────────────────────────────────────
        status_frame = tk.Frame(self.root, bg="#0a0a15", height=28)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        status_frame.pack_propagate(False)

        self.status_var = tk.StringVar(
            value="● Ready — configure parameters and click Generate Tasks"
        )
        tk.Label(
            status_frame, textvariable=self.status_var,
            font=("Segoe UI", 9), bg="#0a0a15", fg=FG_DIM,
            anchor=tk.W, padx=12,
        ).pack(fill=tk.X, expand=True)

    # ── SIDEBAR ──────────────────────────────────────────────────

    def _build_sidebar(self, parent: tk.Frame) -> None:
        """Build the left sidebar with parameters, buttons, and branding."""

        # Section title
        tk.Label(
            parent, text="PARAMETERS",
            font=("Segoe UI", 9, "bold"), bg=BG_PANEL, fg=FG_DIM,
            anchor=tk.W,
        ).pack(fill=tk.X, padx=16, pady=(16, 4))

        sep = tk.Frame(parent, bg=ACCENT_SOFT, height=1)
        sep.pack(fill=tk.X, padx=16, pady=(0, 8))

        # Parameter fields
        self._spin_vars: dict[str, tk.IntVar] = {}
        params = [
            ("Fog Nodes",      "num_nodes",  5,  1,  50),
            ("Min Capacity",   "cap_min",   50, 10, 500),
            ("Max Capacity",   "cap_max",  150, 20,1000),
            ("Tasks",          "num_tasks",  15,  1, 200),
            ("Min Task Size",  "task_min",   5,  1, 100),
            ("Max Task Size",  "task_max",  30,  2, 200),
        ]

        for label_text, key, default, lo, hi in params:
            row = tk.Frame(parent, bg=BG_PANEL)
            row.pack(fill=tk.X, padx=16, pady=3)

            tk.Label(
                row, text=label_text, font=FONT_LABEL,
                bg=BG_PANEL, fg=FG_SECONDARY, anchor=tk.W, width=14,
            ).pack(side=tk.LEFT)

            var = tk.IntVar(value=default)
            self._spin_vars[key] = var
            spin = tk.Spinbox(
                row, from_=lo, to=hi, textvariable=var, width=7,
                font=FONT_LABEL, bg=BG_INPUT, fg=FG_PRIMARY,
                buttonbackground=BG_CARD, relief=tk.FLAT,
                insertbackground=FG_PRIMARY, highlightthickness=1,
                highlightcolor=ACCENT, highlightbackground=BG_INPUT,
            )
            spin.pack(side=tk.RIGHT)

        # ── Buttons ──────────────────────────────────────────────

        tk.Label(
            parent, text="ACTIONS",
            font=("Segoe UI", 9, "bold"), bg=BG_PANEL, fg=FG_DIM,
            anchor=tk.W,
        ).pack(fill=tk.X, padx=16, pady=(20, 4))

        sep2 = tk.Frame(parent, bg=ACCENT_SOFT, height=1)
        sep2.pack(fill=tk.X, padx=16, pady=(0, 8))

        buttons = [
            ("⚡  Generate Tasks",  ACCENT,   ACCENT_GLOW, self._on_generate),
            ("▶   Run All Algorithms", GREEN, GREEN_GLOW, self._on_schedule),
            ("📊  Show Charts",     CYAN,     "#80d8ff",   self._on_graph),
            ("🎮  Game Theory",     "#e040fb", "#ea80fc",  self._on_game_theory),
            ("🔄  Reset All",       RED,      RED_GLOW,    self._on_reset),
        ]

        for text, bg_col, hover_col, cmd in buttons:
            btn = tk.Button(
                parent, text=text, font=FONT_BTN,
                bg=bg_col, fg="white",
                activebackground=hover_col, activeforeground="white",
                relief=tk.FLAT, cursor="hand2", command=cmd,
                pady=7,
            )
            btn.pack(fill=tk.X, padx=16, pady=3)
            _bind_hover(btn, bg_col, hover_col)

        # ── Branding at bottom of sidebar ────────────────────────
        spacer = tk.Frame(parent, bg=BG_PANEL)
        spacer.pack(fill=tk.BOTH, expand=True)

        tk.Label(
            parent, text="Fog Computing Simulator\nUQSGS v2",
            font=("Segoe UI", 8), bg=BG_PANEL, fg=FG_DIM,
            justify=tk.CENTER,
        ).pack(pady=(0, 12))

    # ── CONSOLE TAB ──────────────────────────────────────────────

    def _build_console_tab(self, parent: tk.Frame) -> None:
        """Build the scrollable console output area."""
        self.output = scrolledtext.ScrolledText(
            parent, wrap=tk.WORD, font=FONT_MONO,
            bg=BG_OUTPUT, fg="#c8d6e5", insertbackground=FG_PRIMARY,
            relief=tk.FLAT, bd=0, padx=12, pady=10,
            selectbackground=ACCENT_SOFT, selectforeground=FG_PRIMARY,
        )
        self.output.pack(fill=tk.BOTH, expand=True)

        # Tag for coloured text
        self.output.tag_configure("header",  foreground=ACCENT_GLOW, font=("Consolas", 9, "bold"))
        self.output.tag_configure("success", foreground=GREEN)
        self.output.tag_configure("warn",    foreground=AMBER)
        self.output.tag_configure("info",    foreground=CYAN)

        self._print_welcome()

    # ═══════════════════════════════════════════════════════════════
    # OUTPUT HELPERS
    # ═══════════════════════════════════════════════════════════════

    def _print(self, text: str, tag: str = "") -> None:
        """Append text to the console output."""
        self.output.configure(state=tk.NORMAL)
        if tag:
            self.output.insert(tk.END, text + "\n", tag)
        else:
            self.output.insert(tk.END, text + "\n")
        self.output.see(tk.END)
        self.output.configure(state=tk.DISABLED)

    def _clear_output(self) -> None:
        self.output.configure(state=tk.NORMAL)
        self.output.delete("1.0", tk.END)

    def _print_welcome(self) -> None:
        self._print("╔══════════════════════════════════════════════════════╗", "header")
        self._print("║   UQSGS v2 Task Scheduling Simulator                ║", "header")
        self._print("║   B.Tech Mini Project — Fog Computing               ║", "header")
        self._print("╚══════════════════════════════════════════════════════╝", "header")
        self._print("")
        self._print("  ➊  Set parameters in the sidebar", "info")
        self._print("  ➋  Click  ⚡ Generate Tasks", "info")
        self._print("  ➌  Click  ▶  Run All Algorithms", "info")
        self._print("  ➍  Click  📊 Show Charts", "info")
        self._print("  ➎  Click  🔄 Reset All  to start over", "info")
        self._print("")

    # ═══════════════════════════════════════════════════════════════
    # DASHBOARD — stat cards
    # ═══════════════════════════════════════════════════════════════

    def _build_dashboard(self) -> None:
        """Populate the Dashboard tab with KPI cards and a node table."""
        for w in self.dash_tab.winfo_children():
            w.destroy()

        if self.scheduler is None:
            tk.Label(
                self.dash_tab,
                text="Run the scheduler first to see the dashboard.",
                font=FONT_SUB, bg=BG_ROOT, fg=FG_DIM,
            ).pack(expand=True)
            return

        stats = self.scheduler.statistics()
        nodes = self.environment.nodes

        # ── KPI cards row ─────────────────────────────────────────
        cards_frame = tk.Frame(self.dash_tab, bg=BG_ROOT)
        cards_frame.pack(fill=tk.X, padx=16, pady=(16, 8))

        kpis = [
            ("Total Tasks",     str(int(stats["total_tasks"])),   ACCENT),
            ("Total Load",      f"{stats['total_load']:.0f}",     CYAN),
            ("Avg Usage",       f"{stats['avg_load_pct']:.1f}%",  GREEN),
            ("Max Usage",       f"{stats['max_load_pct']:.1f}%",  AMBER),
            ("Min Usage",       f"{stats['min_load_pct']:.1f}%",  TEAL),
            ("Std Deviation",   f"{stats['load_std_dev']:.1f}%",  RED),
        ]

        for i, (label, value, colour) in enumerate(kpis):
            card = tk.Frame(cards_frame, bg=BG_CARD, padx=12, pady=10,
                            highlightbackground=colour, highlightthickness=2)
            card.grid(row=0, column=i, padx=6, sticky="nsew")
            cards_frame.grid_columnconfigure(i, weight=1)

            tk.Label(
                card, text=value, font=FONT_STAT_N,
                bg=BG_CARD, fg=colour,
            ).pack()
            tk.Label(
                card, text=label, font=FONT_STAT_L,
                bg=BG_CARD, fg=FG_SECONDARY,
            ).pack()

        # ── Node detail table ─────────────────────────────────────
        tk.Label(
            self.dash_tab, text="NODE DETAILS",
            font=("Segoe UI", 9, "bold"), bg=BG_ROOT, fg=FG_DIM,
            anchor=tk.W,
        ).pack(fill=tk.X, padx=20, pady=(14, 4))

        table_frame = tk.Frame(self.dash_tab, bg=BG_CARD)
        table_frame.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 16))

        # Header row
        headers = ["Node", "Capacity", "Load", "Usage %", "Tasks", "Load Bar"]
        for j, h in enumerate(headers):
            tk.Label(
                table_frame, text=h, font=FONT_BOLD,
                bg=ACCENT_SOFT, fg=FG_PRIMARY, padx=10, pady=5,
            ).grid(row=0, column=j, sticky="nsew")
            table_frame.grid_columnconfigure(j, weight=1 if j == 5 else 0)

        # Data rows
        for i, node in enumerate(nodes):
            bg = BG_CARD if i % 2 == 0 else BG_PANEL
            pct = node.load_percentage

            # Colour-code usage
            if pct > 80:
                pct_fg = RED
            elif pct > 50:
                pct_fg = AMBER
            else:
                pct_fg = GREEN

            vals = [
                (f"Node {node.node_id}", FG_PRIMARY),
                (f"{node.total_capacity:.0f}", FG_PRIMARY),
                (f"{node.current_load:.1f}", FG_PRIMARY),
                (f"{pct:.1f}%", pct_fg),
                (str(len(node.assigned_tasks)), FG_PRIMARY),
            ]

            for j, (txt, fg) in enumerate(vals):
                tk.Label(
                    table_frame, text=txt, font=FONT_LABEL,
                    bg=bg, fg=fg, padx=10, pady=4,
                ).grid(row=i + 1, column=j, sticky="nsew")

            # Mini load bar
            bar_container = tk.Frame(table_frame, bg=bg, padx=6, pady=6)
            bar_container.grid(row=i + 1, column=5, sticky="nsew")

            bar_bg = tk.Frame(bar_container, bg="#2a2a4a", height=14)
            bar_bg.pack(fill=tk.X)
            bar_bg.update_idletasks()

            fill_width = max(pct / 100.0, 0.02)  # Minimum visible sliver
            bar_fill = tk.Frame(bar_bg, bg=pct_fg, height=14)
            bar_fill.place(relwidth=fill_width, relheight=1.0)

    def _build_comparison_tab(self) -> None:
        """Render cross-algorithm comparison tables and charts."""
        for w in self.compare_tab.winfo_children():
            w.destroy()

        if not self.comparison_results:
            tk.Label(
                self.compare_tab,
                text="Run all algorithms to see the comparison table and charts.",
                font=FONT_SUB, bg=BG_ROOT, fg=FG_DIM,
            ).pack(expand=True)
            return

        results = self.comparison_results
        ranking = sorted(
            ((name, results[name]["stats"]) for name in ALGORITHM_ORDER),
            key=lambda item: item[1]["best_fitness"],
        )

        tk.Label(
            self.compare_tab, text="ALGORITHM COMPARISON",
            font=("Segoe UI", 9, "bold"), bg=BG_ROOT, fg=FG_DIM, anchor=tk.W,
        ).pack(fill=tk.X, padx=20, pady=(16, 4))

        table_frame = tk.Frame(self.compare_tab, bg=BG_CARD)
        table_frame.pack(fill=tk.X, padx=16, pady=(0, 12))

        headers = [
            "Rank", "Algorithm", "Fitness", "SLA %", "Viol",
            "Makespan", "P95 Comp", "Load Std %", "Avg Usage %", "Time (s)"
        ]
        for j, header in enumerate(headers):
            tk.Label(
                table_frame, text=header, font=FONT_BOLD,
                bg=ACCENT_SOFT, fg=FG_PRIMARY, padx=8, pady=5,
            ).grid(row=0, column=j, sticky="nsew")
            table_frame.grid_columnconfigure(j, weight=1)

        for i, (name, stats) in enumerate(ranking, start=1):
            bg = BG_CARD if i % 2 == 1 else BG_PANEL
            values = [
                str(i),
                name,
                f"{stats['best_fitness']:.4f}",
                f"{stats['sla_violation_rate'] * 100:.1f}",
                str(int(stats['sla_violations'])),
                f"{stats['makespan']:.3f}",
                f"{stats['completion_p95']:.3f}",
                f"{stats['load_std_dev']:.2f}",
                f"{stats['avg_load_pct']:.1f}",
                f"{stats['time']:.2f}",
            ]
            for j, value in enumerate(values):
                fg = GREEN if (j == 0 and i == 1) else FG_PRIMARY
                tk.Label(
                    table_frame, text=value, font=FONT_LABEL,
                    bg=bg, fg=fg, padx=8, pady=4,
                ).grid(row=i, column=j, sticky="nsew")

        fig = Figure(figsize=(11, 6), dpi=95, facecolor=BG_ROOT)
        fig.subplots_adjust(wspace=0.28, hspace=0.38, left=0.07, right=0.97, top=0.92, bottom=0.10)

        names = [name for name, _ in ranking]
        fitness = [ranking[i][1]["best_fitness"] for i in range(len(ranking))]
        makespan = [ranking[i][1]["makespan"] for i in range(len(ranking))]
        energy = [ranking[i][1]["energy"] for i in range(len(ranking))]
        sla = [ranking[i][1]["sla_violation_rate"] * 100 for i in range(len(ranking))]
        comp_p95 = [ranking[i][1]["completion_p95"] for i in range(len(ranking))]

        ax1 = fig.add_subplot(2, 2, 1)
        ax1.set_facecolor(CHART_BG)
        bars = ax1.bar(names, fitness, color=PIE_COLOURS[:len(names)], zorder=2)
        ax1.set_title("Best Fitness", color=FG_PRIMARY, fontsize=10, fontweight="bold")
        ax1.tick_params(colors=FG_DIM, labelsize=7)
        ax1.yaxis.grid(True, color=CHART_GRID, alpha=0.5)
        ax1.set_axisbelow(True)
        for bar, val in zip(bars, fitness):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}",
                     ha="center", va="bottom", fontsize=7, color=FG_PRIMARY)

        ax2 = fig.add_subplot(2, 2, 2)
        ax2.set_facecolor(CHART_BG)
        x = np.arange(len(names))
        ax2.plot(x, makespan, marker="o", linewidth=2, color=CYAN, label="Makespan")
        ax2.plot(x, comp_p95, marker="s", linewidth=2, color=AMBER, label="P95 Completion")
        ax2.set_xticks(x)
        ax2.set_xticklabels(names, fontsize=7, color=FG_SECONDARY)
        ax2.set_title("Makespan vs Completion", color=FG_PRIMARY, fontsize=10, fontweight="bold")
        ax2.tick_params(colors=FG_DIM, labelsize=7)
        ax2.yaxis.grid(True, color=CHART_GRID, alpha=0.5)
        ax2.legend(fontsize=7, facecolor=BG_CARD, edgecolor=FG_DIM, labelcolor=FG_PRIMARY)

        ax3 = fig.add_subplot(2, 2, 3)
        ax3.set_facecolor(CHART_BG)
        ax3.bar(names, sla, color=RED, zorder=2)
        ax3.set_title("SLA Violation Rate (%)", color=FG_PRIMARY, fontsize=10, fontweight="bold")
        ax3.tick_params(colors=FG_DIM, labelsize=7)
        ax3.yaxis.grid(True, color=CHART_GRID, alpha=0.5)
        ax3.set_axisbelow(True)

        ax4 = fig.add_subplot(2, 2, 4)
        ax4.set_facecolor(CHART_BG)
        for name in ALGORITHM_ORDER:
            conv = results[name]["convergence"]
            if conv:
                ax4.plot(range(1, len(conv) + 1), conv, linewidth=1.6, label=name)
        ax4.set_title("Iteration Convergence", color=FG_PRIMARY, fontsize=10, fontweight="bold")
        ax4.tick_params(colors=FG_DIM, labelsize=7)
        ax4.yaxis.grid(True, color=CHART_GRID, alpha=0.5)
        ax4.set_axisbelow(True)
        if any(results[name]["convergence"] for name in ALGORITHM_ORDER):
            ax4.legend(fontsize=6, facecolor=BG_CARD, edgecolor=FG_DIM, labelcolor=FG_PRIMARY, ncol=2)

        canvas = FigureCanvasTkAgg(fig, master=self.compare_tab)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        plt.close(fig)

    # ═══════════════════════════════════════════════════════════════
    # CHARTS
    # ═══════════════════════════════════════════════════════════════

    def _build_charts(self) -> None:
        """Build dual charts (bar + pie) in the Charts tab."""
        for w in self.chart_tab.winfo_children():
            w.destroy()

        if self.environment is None:
            tk.Label(
                self.chart_tab,
                text="Generate tasks and run the scheduler first.",
                font=FONT_SUB, bg=BG_ROOT, fg=FG_DIM,
            ).pack(expand=True)
            return

        nodes = self.environment.nodes
        node_ids = [f"N{n.node_id}" for n in nodes]
        loads = [n.current_load for n in nodes]
        capacities = [n.total_capacity for n in nodes]
        percentages = [n.load_percentage for n in nodes]

        # ── Create figure with 2 subplots ─────────────────────────
        fig = Figure(figsize=(10, 4.5), dpi=100, facecolor=BG_ROOT)
        fig.subplots_adjust(wspace=0.35)

        # ── BAR CHART (left) ─────────────────────────────────────
        ax1 = fig.add_subplot(1, 2, 1)
        ax1.set_facecolor(CHART_BG)

        x = np.arange(len(nodes))
        width = 0.35

        bars_cap = ax1.bar(x - width / 2, capacities, width,
                           color=BAR_CAP, label="Capacity", zorder=2)
        bars_load = ax1.bar(x + width / 2, loads, width,
                            color=BAR_LOAD, label="Load", zorder=2)

        # Percentage labels on load bars
        for bar, pct in zip(bars_load, percentages):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{pct:.0f}%",
                ha="center", va="bottom",
                fontsize=7, fontweight="bold", color=FG_PRIMARY,
            )

        ax1.set_xticks(x)
        ax1.set_xticklabels(node_ids, fontsize=8, color=FG_SECONDARY)
        ax1.set_xlabel("Fog Node", fontsize=9, color=FG_SECONDARY)
        ax1.set_ylabel("Units", fontsize=9, color=FG_SECONDARY)
        ax1.set_title("Load vs Capacity", fontsize=11,
                       fontweight="bold", color=FG_PRIMARY, pad=10)
        ax1.tick_params(colors=FG_DIM, labelsize=8)
        ax1.legend(fontsize=7, loc="upper right",
                   facecolor=BG_CARD, edgecolor=FG_DIM, labelcolor=FG_PRIMARY)
        ax1.set_axisbelow(True)
        ax1.yaxis.grid(True, color=CHART_GRID, linewidth=0.5, alpha=0.5)

        for spine in ax1.spines.values():
            spine.set_color(CHART_GRID)

        # ── PIE CHART (right) ────────────────────────────────────
        ax2 = fig.add_subplot(1, 2, 2)
        ax2.set_facecolor(BG_ROOT)

        if sum(loads) > 0:
            wedges, texts, autotexts = ax2.pie(
                loads, labels=node_ids,
                colors=PIE_COLOURS[:len(nodes)],
                autopct="%1.1f%%", startangle=140,
                textprops={"fontsize": 8, "color": FG_PRIMARY},
                wedgeprops={"edgecolor": BG_ROOT, "linewidth": 1.5},
                pctdistance=0.75,
            )
            for at in autotexts:
                at.set_fontsize(7)
                at.set_color("white")
                at.set_fontweight("bold")
        else:
            ax2.text(0.5, 0.5, "No load data",
                     ha="center", va="center",
                     fontsize=11, color=FG_DIM,
                     transform=ax2.transAxes)

        ax2.set_title("Load Share per Node", fontsize=11,
                       fontweight="bold", color=FG_PRIMARY, pad=10)

        # Embed in Tkinter
        canvas = FigureCanvasTkAgg(fig, master=self.chart_tab)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        plt.close(fig)

    # ═══════════════════════════════════════════════════════════════
    # CALLBACKS
    # ═══════════════════════════════════════════════════════════════

    def _on_generate(self) -> None:
        """Generate fog nodes and tasks from sidebar parameters."""
        try:
            num_nodes = self._spin_vars["num_nodes"].get()
            cap_min   = self._spin_vars["cap_min"].get()
            cap_max   = self._spin_vars["cap_max"].get()
            num_tasks = self._spin_vars["num_tasks"].get()
            task_min  = self._spin_vars["task_min"].get()
            task_max  = self._spin_vars["task_max"].get()

            if cap_min >= cap_max:
                messagebox.showwarning(
                    "Invalid Input",
                    "Min capacity must be less than max capacity.",
                )
                return
            if task_min >= task_max:
                messagebox.showwarning(
                    "Invalid Input",
                    "Min task size must be less than max task size.",
                )
                return

            self.environment = FogEnvironment(
                num_nodes=num_nodes,
                capacity_range=(float(cap_min), float(cap_max)),
            )
            generator = TaskGenerator(
                num_tasks=num_tasks,
                size_range=(float(task_min), float(task_max)),
            )
            self.tasks = generator.generate()
            prepare_tasks_for_environment(self.tasks, self.environment, deadline_profile="mixed", seed=42)
            self.scheduler = None
            self.gt_scheduler = None
            self.comparison_results = None

            # ── Clean, readable output ──
            self._clear_output()
            self._print("⚡  ENVIRONMENT READY", "header")
            self._print("")

            # Fog Nodes table
            self._print("  FOG NODES", "header")
            self._print(f"  {'Node':<10} {'Capacity':>10}", "info")
            self._print(f"  {'─' * 10} {'─' * 10}")
            for n in self.environment.nodes:
                self._print(f"  Node {n.node_id:<5} {n.total_capacity:>9.1f}")
            total_cap = self.environment.total_capacity()
            self._print(f"  {'─' * 10} {'─' * 10}")
            self._print(f"  {'Total':<10} {total_cap:>9.1f}", "info")
            self._print("")

            # Tasks table
            total_size = sum(t.task_size for t in self.tasks)
            avg_size = total_size / len(self.tasks)
            self._print("  TASKS TO SCHEDULE", "header")
            self._print(f"  {'Task':<10} {'Size':>8} {'Deadline':>10}", "info")
            self._print(f"  {'─' * 10} {'─' * 8} {'─' * 10}")
            for t in self.tasks:
                self._print(f"  Task {t.task_id:<5} {t.task_size:>7.1f} {t.deadline:>10.4f}")
            self._print(f"  {'─' * 10} {'─' * 8} {'─' * 10}")
            self._print(f"  {len(self.tasks)} tasks  |  Total: {total_size:.1f}  |  Avg: {avg_size:.1f}", "info")
            self._print("")
            self._print("  ➜  Click  ▶ Run All Algorithms  to compare all schedulers", "success")

            self._build_comparison_tab()

            self.notebook.select(0)
            self.status_var.set(
                f"● Generated {num_nodes} fog nodes and {num_tasks} tasks  —  "
                f"click ▶ Run All Algorithms"
            )
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    @staticmethod
    def _ascii_bar(pct: float, width: int = 20) -> str:
        """Return a text-based progress bar like  [████████░░░░]  65%"""
        filled = int(round(pct / 100 * width))
        empty  = width - filled
        return f"[{'█' * filled}{'░' * empty}] {pct:5.1f}%"

    def _on_schedule(self) -> None:
        """Run all scheduling algorithms and build comparisons."""
        if self.environment is None or not self.tasks:
            messagebox.showinfo("Info", "Please generate tasks first.")
            return

        try:
            base_env = self.environment
            base_tasks = self.tasks
            self.comparison_results = run_parallel_algorithms(
                base_env,
                base_tasks,
                n_individuals=24,
                max_iter=50,
            )
            uqsgs = self.comparison_results["UQSGSv2"]
            self.environment = uqsgs["environment"]
            self.tasks = uqsgs["tasks"]
            self.scheduler = uqsgs["scheduler"]

            # ── Clean, readable output ──
            self._clear_output()
            self._print("▶  ALL ALGORITHMS COMPLETE", "header")
            self._print("")
            self._print("  RANKING BY BEST FITNESS", "header")
            ranked = sorted(
                ((name, self.comparison_results[name]["stats"]) for name in ALGORITHM_ORDER),
                key=lambda item: item[1]["best_fitness"],
            )
            for idx, (name, stats) in enumerate(ranked, start=1):
                tag = "success" if idx == 1 else "info"
                self._print(
                    f"  {idx}. {name:<12} "
                    f"fitness={stats['best_fitness']:.4f}  "
                    f"makespan={stats['makespan']:.3f}  "
                    f"sla={stats['sla_violation_rate'] * 100:.1f}%  "
                    f"viol={int(stats['sla_violations'])}  "
                    f"time={stats['time']:.2f}s",
                    tag,
                )
            self._print("")

            # Section 1 — UQSGS task assignments (simple mapping)
            self._print("  UQSGS v2 TASK ASSIGNMENTS", "header")
            self._print(f"  {'Task':<10} {'Size':>7} {'Node':>8} {'Comp':>9} {'DDL':>9} {'SLA':>6}", "info")
            self._print(f"  {'─' * 10} {'─' * 7} {'─' * 8} {'─' * 9} {'─' * 9} {'─' * 6}")
            for entry in self.scheduler.assignment_log:
                self._print(
                    f"  Task {entry['task_id']:<5} {entry['task_size']:>6.1f} "
                    f"{entry['assigned_node']:>8} {entry['completion_time']:>9.4f} "
                    f"{entry['deadline']:>9.4f} {'MISS' if entry['sla_violated'] else 'OK':>6}",
                    "warn" if entry["sla_violated"] else "success",
                )
            self._print("")

            # Section 2 — UQSGS node status with visual load bars
            self._print("  UQSGS v2 NODE STATUS", "header")
            self._print(
                f"  {'Node':<8} {'Load':>6} / {'Cap':>6}  "
                f"{'Load Bar':<30}  {'Tasks':>5}",
                "info",
            )
            self._print(f"  {'─' * 8} {'─' * 6}   {'─' * 6}  {'─' * 30}  {'─' * 5}")
            for n in self.environment.nodes:
                pct = n.load_percentage
                # Colour-code: green < 50%, amber 50-80%, red > 80%
                if pct > 80:
                    tag = "warn"      # amber/red — overloaded
                elif pct > 50:
                    tag = "info"      # cyan — moderate load
                else:
                    tag = "success"   # green — healthy
                self._print(
                    f"  Node {n.node_id:<3} {n.current_load:>6.1f} / {n.total_capacity:>6.1f}  "
                    f"{self._ascii_bar(pct, 20)}  "
                    f"{len(n.assigned_tasks):>5}",
                    tag,
                )
            self._print("")

            # Section 3 — Summary Stats
            stats = self.scheduler.statistics()
            self._print("  UQSGS v2 SUMMARY", "header")
            self._print("")
            self._print(f"    Total Tasks    :  {int(stats['total_tasks'])}", "info")
            self._print(f"    Total Load     :  {stats['total_load']:.1f} units", "info")
            self._print(f"    Avg Usage      :  {stats['avg_load_pct']:.1f}%", "info")
            self._print(f"    Max Usage      :  {stats['max_load_pct']:.1f}%", "warn")
            self._print(f"    Min Usage      :  {stats['min_load_pct']:.1f}%", "success")
            self._print(f"    Std Deviation  :  {stats['load_std_dev']:.2f}%", "info")
            self._print(f"    Best Fitness   :  {stats['best_fitness']:.4f}", "info")
            self._print(f"    Makespan       :  {stats['makespan']:.3f}", "info")
            self._print(f"    Energy         :  {stats['energy']:.3f}", "info")
            self._print(f"    Cost           :  {stats['cost']:.3f}", "info")
            self._print(f"    SLA Violations :  {stats['sla_violation_rate'] * 100:.1f}%", "warn")
            self._print(f"    Violated Tasks :  {int(stats['sla_violations'])}", "warn")
            self._print(f"    Load Balance   :  {stats['load_balance_index']:.3f}", "success")
            self._print(f"    Game Penalty   :  {stats['game_penalty']:.3f}", "info")
            self._print(f"    Completion Avg :  {stats['completion_mean']:.4f}", "info")
            self._print(f"    Completion P95 :  {stats['completion_p95']:.4f}", "info")
            self._print(f"    Completion Max :  {stats['completion_max']:.4f}", "info")
            self._print("")
            self._print("  ➜  Open the  🧪 Comparison  tab for tables, charts, and convergence plots", "info")

            # Auto-update charts, dashboard, and comparison
            self._build_charts()
            self._build_dashboard()
            self._build_comparison_tab()

            self.notebook.select(0)
            self.status_var.set(
                "● All algorithms complete  —  explore Comparison, Charts, and Dashboard tabs"
            )
        except RuntimeError as exc:
            messagebox.showerror("Scheduling Failed", str(exc))
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    def _on_graph(self) -> None:
        """Switch to Charts tab and render/refresh charts."""
        if self.environment is None:
            messagebox.showinfo("Info", "Please generate tasks first.")
            return

        self._build_charts()
        self._build_dashboard()
        self.notebook.select(1)  # Switch to Charts tab
        self.status_var.set("● Charts and dashboard updated")

    # ═══════════════════════════════════════════════════════════════
    # GAME THEORY TAB
    # ═══════════════════════════════════════════════════════════════

    def _build_game_theory_tab(self, parent: tk.Frame) -> None:
        """Build the persistent Game Theory tab with a sub-notebook."""
        # Sub-notebook inside the Game Theory tab
        sub_nb = ttk.Notebook(parent, style="Dark.TNotebook")
        sub_nb.pack(fill=tk.BOTH, expand=True)
        self._gt_sub_nb = sub_nb

        # Sub-tab 1: Console
        gt_console_frame = tk.Frame(sub_nb, bg=BG_OUTPUT)
        sub_nb.add(gt_console_frame, text="  📋  Auction Log  ")
        self._build_gt_console(gt_console_frame)

        # Sub-tab 2: Charts
        self._gt_chart_frame = tk.Frame(sub_nb, bg=BG_ROOT)
        sub_nb.add(self._gt_chart_frame, text="  📊  Payoff & Utility  ")

        # Sub-tab 3: Nash Dashboard
        self._gt_nash_frame = tk.Frame(sub_nb, bg=BG_ROOT)
        sub_nb.add(self._gt_nash_frame, text="  ⚖  Nash Equilibrium  ")

        # Placeholder message in chart/nash tabs
        for frame, msg in [
            (self._gt_chart_frame, "Run Game Theory scheduler to see charts."),
            (self._gt_nash_frame,  "Run Game Theory scheduler to see Nash analysis."),
        ]:
            tk.Label(
                frame, text=msg,
                font=FONT_SUB, bg=BG_ROOT, fg=FG_DIM,
            ).pack(expand=True)

    def _build_gt_console(self, parent: tk.Frame) -> None:
        """Build the Game Theory console (auction log)."""
        self.gt_output = scrolledtext.ScrolledText(
            parent, wrap=tk.WORD, font=FONT_MONO,
            bg=BG_OUTPUT, fg="#c8d6e5", insertbackground=FG_PRIMARY,
            relief=tk.FLAT, bd=0, padx=12, pady=10,
            selectbackground=ACCENT_SOFT, selectforeground=FG_PRIMARY,
        )
        self.gt_output.pack(fill=tk.BOTH, expand=True)

        self.gt_output.tag_configure("gt_header",  foreground="#ea80fc", font=("Consolas", 9, "bold"))
        self.gt_output.tag_configure("gt_success", foreground=GREEN)
        self.gt_output.tag_configure("gt_warn",    foreground=AMBER)
        self.gt_output.tag_configure("gt_info",    foreground="#ea80fc")
        self.gt_output.tag_configure("gt_nash_ok", foreground=GREEN,  font=("Consolas", 9, "bold"))
        self.gt_output.tag_configure("gt_nash_no", foreground=AMBER,  font=("Consolas", 9, "bold"))
        self.gt_output.tag_configure("gt_red",     foreground=RED)

        self._gt_print("╔══════════════════════════════════════════════════════╗", "gt_header")
        self._gt_print("║    Game Theory Task Scheduling Simulator             ║", "gt_header")
        self._gt_print("║    Non-Cooperative Game / Reverse Auction Mode       ║", "gt_header")
        self._gt_print("╚══════════════════════════════════════════════════════╝", "gt_header")
        self._gt_print("")
        self._gt_print("  Generate tasks and click  🎮 Game Theory  to run.", "gt_info")
        self._gt_print("")

    def _gt_print(self, text: str, tag: str = "") -> None:
        """Append text to the Game Theory console."""
        self.gt_output.configure(state=tk.NORMAL)
        if tag:
            self.gt_output.insert(tk.END, text + "\n", tag)
        else:
            self.gt_output.insert(tk.END, text + "\n")
        self.gt_output.see(tk.END)
        self.gt_output.configure(state=tk.DISABLED)

    def _gt_clear(self) -> None:
        self.gt_output.configure(state=tk.NORMAL)
        self.gt_output.delete("1.0", tk.END)

    def _on_game_theory(self) -> None:
        """Run the iterative Game Theory scheduler and display results."""
        if self.environment is None or not self.tasks:
            messagebox.showinfo("Info", "Please generate tasks first.")
            return

        try:
            # Create an isolated environment for Game Theory (same topology, fresh state)
            # so the Quantum Scheduler's environment and task assignments are preserved.
            from fog_nodes import FogNode
            gt_env = FogEnvironment(
                num_nodes=len(self.environment.nodes),
                capacity_range=(1.0, 2.0),  # placeholder — overwritten below
            )
            # Copy node capacities exactly so comparison is fair
            gt_env.nodes = [
                FogNode(node_id=n.node_id, total_capacity=n.total_capacity)
                for n in self.environment.nodes
            ]

            # Clone tasks so Quantum's task.assigned_node fields are not overwritten
            from tasks import Task as _Task
            gt_tasks = [_Task(t.task_id, t.task_size) for t in self.tasks]

            self.gt_scheduler = GameTheoryScheduler(gt_env)
            self.gt_scheduler.schedule(gt_tasks)

            nash_result = self.gt_scheduler.nash_equilibrium_check()
            stats       = self.gt_scheduler.statistics()
            rounds_log  = self.gt_scheduler.rounds_log
            gt_env      = self.gt_scheduler.environment   # isolated GT environment

            # ── Console output ──────────────────────────────────────
            self._gt_clear()
            self._gt_print("🎮  ITERATIVE GAME THEORY SCHEDULING — AUCTION LOG", "gt_header")
            self._gt_print("")
            self._gt_print("  MODEL   : Non-Cooperative Iterative Reverse Auction", "gt_info")
            self._gt_print("  BIDDING : bid = base_cost + α×load_term  (load-sensitive reverse auction)", "gt_info")
            self._gt_print(f"  α (load sensitivity) = {GameTheoryScheduler.ALPHA}   "
                           f"λ (smoothing) = {GameTheoryScheduler.SMOOTHING}   "
                           f"ε (min bid) = {GameTheoryScheduler.MIN_BID}", "gt_info")
            self._gt_print(f"  CONV θ  : {GameTheoryScheduler.CONV_THRESHOLD}  "
                           f"(stop when max utility change < θ)", "gt_info")
            self._gt_print("")

            # Per-round display
            node_ids = sorted(self.gt_scheduler.utilities.keys())
            col_w = 9
            bid_hdr = "".join(f"{'N'+str(nid):>{col_w}}" for nid in node_ids)

            for rnd_entry in rounds_log:
                rnd = rnd_entry["round"]
                max_chg = rnd_entry["max_utility_change"]
                converged = rnd_entry["converged"]

                rnd_tag = "gt_nash_ok" if converged else "gt_header"
                self._gt_print(
                    f"  ═══ ROUND {rnd}/{GameTheoryScheduler.MAX_ROUNDS}  "
                    f"(max utility change = {max_chg:.6f})"
                    + ("  ← CONVERGED" if converged else ""),
                    rnd_tag,
                )

                # Per-task bids & winner
                self._gt_print(
                    f"  {'Task':<7} {'Size':>5}  {bid_hdr}  {'Winner':<9} {'Win-Bid':>8}",
                    "gt_info",
                )
                for entry in rnd_entry["assignments"]:
                    bids = entry["bids"]
                    bid_vals = "".join(
                        f"{bids.get(nid, 0.0):>{col_w}.4f}" for nid in node_ids
                    )
                    self._gt_print(
                        f"  Task{entry['task_id']:<3} {entry['task_size']:>5.1f}  "
                        f"{bid_vals}  N{entry['winning_node']:<8} {entry['winning_bid']:>8.4f}",
                        "gt_success",
                    )

                # Utilities this round
                utils = rnd_entry["utilities"]
                util_str = "  ".join(
                    f"N{nid}:{utils.get(nid,0):.4f}" for nid in node_ids
                )
                self._gt_print(f"  Utilities: {util_str}", "gt_info")
                self._gt_print("")

            # Nash Equilibrium result
            self._gt_print("  ═══ NASH EQUILIBRIUM RESULT", "gt_header")
            nash_tag = "gt_nash_ok" if nash_result["is_nash"] else "gt_nash_no"
            self._gt_print(f"  {nash_result['explanation']}", nash_tag)
            self._gt_print("")

            # Node final status
            self._gt_print("  FINAL NODE STATUS", "gt_header")
            self._gt_print(
                f"  {'Node':<10} {'Tasks Won':>10} {'Utility':>10} {'Load %':>10}",
                "gt_info",
            )
            self._gt_print(f"  {'─'*10} {'─'*10} {'─'*10} {'─'*10}")
            for node in gt_env.nodes:
                tasks_won = len(node.assigned_tasks)
                util = self.gt_scheduler.utilities.get(node.node_id, 0.0)
                pct  = node.load_percentage
                tag  = "gt_warn" if pct > 80 else "gt_success"
                self._gt_print(
                    f"  Node {node.node_id:<5} {tasks_won:>10} {util:>10.4f} {pct:>9.1f}%",
                    tag,
                )
            self._gt_print("")

            # Summary
            self._gt_print("  SUMMARY STATISTICS", "gt_header")
            self._gt_print(f"    Rounds Run     :  {stats['rounds']} / {GameTheoryScheduler.MAX_ROUNDS}", "gt_info")
            self._gt_print(f"    Total Tasks    :  {int(stats['total_tasks'])}", "gt_info")
            self._gt_print(f"    Total Load     :  {stats['total_load']:.1f} units", "gt_info")
            self._gt_print(f"    Avg Usage      :  {stats['avg_load_pct']:.1f}%", "gt_info")
            self._gt_print(f"    Max Usage      :  {stats['max_load_pct']:.1f}%", "gt_warn")
            self._gt_print(f"    Min Usage      :  {stats['min_load_pct']:.1f}%", "gt_success")
            self._gt_print(f"    Std Deviation  :  {stats['load_std_dev']:.2f}%", "gt_info")
            self._gt_print("")
            self._gt_print("  ➜  See  📊 Payoff & Utility  and  ⚖ Nash Equilibrium  sub-tabs.", "gt_info")

            # Build chart and nash panels
            self._build_game_theory_charts()
            self._build_gt_nash_dashboard(nash_result, stats)

            # Switch to game theory tab (index 3)
            self.notebook.select(3)
            self._gt_sub_nb.select(0)  # Start on auction log
            self.status_var.set(
                f"● Game Theory complete — Nash: {'✅ YES' if nash_result['is_nash'] else '⚠ NO'}"
            )

        except RuntimeError as exc:
            messagebox.showerror("Game Theory Failed", str(exc))
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    def _build_game_theory_charts(self) -> None:
        """Build payoff matrix heatmap + utility bar + comparison charts."""
        for w in self._gt_chart_frame.winfo_children():
            w.destroy()

        if self.gt_scheduler is None:
            tk.Label(
                self._gt_chart_frame,
                text="Run Game Theory scheduler to see charts.",
                font=FONT_SUB, bg=BG_ROOT, fg=FG_DIM,
            ).pack(expand=True)
            return

        matrix, node_ids = self.gt_scheduler.payoff_matrix()
        n = len(node_ids)
        labels = [f"N{nid}" for nid in node_ids]

        nodes    = self.environment.nodes
        utilities = [self.gt_scheduler.utilities.get(nid, 0.0) for nid in node_ids]

        # ── Figure with 3 subplots ────────────────────────────────
        fig = Figure(figsize=(11, 4.5), dpi=95, facecolor=BG_ROOT)
        fig.subplots_adjust(wspace=0.40, left=0.07, right=0.97, top=0.88, bottom=0.15)

        # ── 1. Payoff matrix heatmap ─────────────────────────────
        ax1 = fig.add_subplot(1, 3, 1)
        ax1.set_facecolor(CHART_BG)
        import matplotlib.colors as mcolors
        vmax = max(abs(matrix.max()), abs(matrix.min()), 1e-6)
        cmap = plt.cm.RdYlGn  # type: ignore[attr-defined]
        im = ax1.imshow(matrix, cmap=cmap, aspect="auto",
                        vmin=-vmax, vmax=vmax)
        fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.04).ax.tick_params(labelcolor=FG_SECONDARY, labelsize=6)
        ax1.set_xticks(range(n))
        ax1.set_yticks(range(n))
        ax1.set_xticklabels(labels, fontsize=8, color=FG_SECONDARY)
        ax1.set_yticklabels(labels, fontsize=8, color=FG_SECONDARY)
        ax1.set_title("Payoff Matrix\n(row − col utility)",
                      fontsize=9, fontweight="bold", color=FG_PRIMARY, pad=6)
        ax1.tick_params(colors=FG_DIM)
        for spine in ax1.spines.values():
            spine.set_color(CHART_GRID)
        # Annotate cells
        for i in range(n):
            for j in range(n):
                ax1.text(j, i, f"{matrix[i,j]:.3f}",
                         ha="center", va="center",
                         fontsize=max(5, 8 - n // 3),
                         color="white" if abs(matrix[i,j]) > vmax * 0.5 else "#222")

        # ── 2. Utility bar chart ─────────────────────────────────
        ax2 = fig.add_subplot(1, 3, 2)
        ax2.set_facecolor(CHART_BG)
        colours_util = [PIE_COLOURS[i % len(PIE_COLOURS)] for i in range(n)]
        bars = ax2.bar(labels, utilities, color=colours_util, zorder=2, width=0.6)
        for bar, val in zip(bars, utilities):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}",
                ha="center", va="bottom",
                fontsize=7, fontweight="bold", color=FG_PRIMARY,
            )
        ax2.set_xlabel("Fog Node", fontsize=8, color=FG_SECONDARY)
        ax2.set_ylabel("Utility  (won_load / capacity)", fontsize=8, color=FG_SECONDARY)
        ax2.set_title("Player Utilities",
                      fontsize=9, fontweight="bold", color=FG_PRIMARY, pad=6)
        ax2.tick_params(colors=FG_DIM, labelsize=7)
        ax2.yaxis.grid(True, color=CHART_GRID, linewidth=0.5, alpha=0.5)
        ax2.set_axisbelow(True)
        for spine in ax2.spines.values():
            spine.set_color(CHART_GRID)

        # ── 3. Task distribution comparison (GT vs Quantum) ─────
        ax3 = fig.add_subplot(1, 3, 3)
        ax3.set_facecolor(CHART_BG)
        gt_tasks  = [len(n.assigned_tasks) for n in nodes]
        x = np.arange(len(nodes))
        width = 0.5
        bars3 = ax3.bar(x, gt_tasks, width, color="#e040fb", zorder=2, label="Game Theory")
        for bar, val in zip(bars3, gt_tasks):
            ax3.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1,
                str(val),
                ha="center", va="bottom",
                fontsize=7, fontweight="bold", color=FG_PRIMARY,
            )
        ax3.set_xticks(x)
        ax3.set_xticklabels(labels, fontsize=7, color=FG_SECONDARY)
        ax3.set_xlabel("Fog Node", fontsize=8, color=FG_SECONDARY)
        ax3.set_ylabel("Tasks Assigned", fontsize=8, color=FG_SECONDARY)
        ax3.set_title("Tasks per Node\n(Game Theory)",
                      fontsize=9, fontweight="bold", color=FG_PRIMARY, pad=6)
        ax3.tick_params(colors=FG_DIM, labelsize=7)
        ax3.yaxis.grid(True, color=CHART_GRID, linewidth=0.5, alpha=0.5)
        ax3.set_axisbelow(True)
        for spine in ax3.spines.values():
            spine.set_color(CHART_GRID)

        # Embed
        canvas = FigureCanvasTkAgg(fig, master=self._gt_chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        plt.close(fig)

    def _build_gt_nash_dashboard(self, nash_result: dict, stats: dict) -> None:
        """Populate the Nash Equilibrium sub-tab with cards and analysis."""
        for w in self._gt_nash_frame.winfo_children():
            w.destroy()

        # ── Nash status banner ────────────────────────────────────
        is_nash = nash_result["is_nash"]
        banner_colour = GREEN if is_nash else AMBER
        banner_text   = "✅  NASH EQUILIBRIUM REACHED" if is_nash else "⚠   NASH EQUILIBRIUM NOT REACHED"

        banner = tk.Frame(self._gt_nash_frame, bg=banner_colour, height=50)
        banner.pack(fill=tk.X)
        banner.pack_propagate(False)
        tk.Label(
            banner, text=banner_text,
            font=("Segoe UI", 13, "bold"), bg=banner_colour, fg="white",
        ).pack(expand=True)

        # Explanation
        tk.Label(
            self._gt_nash_frame,
            text=nash_result["explanation"],
            font=FONT_SUB, bg=BG_ROOT,
            fg=GREEN if is_nash else AMBER,
            wraplength=700, justify=tk.CENTER,
        ).pack(pady=(10, 6))

        # ── Theory explanation ────────────────────────────────────
        theory_frame = tk.Frame(self._gt_nash_frame, bg=BG_CARD, padx=16, pady=10)
        theory_frame.pack(fill=tk.X, padx=20, pady=(0, 10))

        tk.Label(
            theory_frame,
            text="📖  WHAT IS A NASH EQUILIBRIUM?",
            font=FONT_BOLD, bg=BG_CARD, fg=ACCENT_GLOW, anchor=tk.W,
        ).pack(anchor=tk.W)
        tk.Label(
            theory_frame,
            text=(
                "A Nash Equilibrium is a state where no player (fog node) can "
                "improve their own utility by unilaterally changing their strategy,\n"
                "assuming all other players keep their strategies fixed.  "
                "In our auction: no node could have bid lower on lost tasks \n"
                "to win them profitably without hurting itself through overload."
            ),
            font=("Segoe UI", 9), bg=BG_CARD, fg=FG_SECONDARY,
            justify=tk.LEFT, anchor=tk.W,
        ).pack(anchor=tk.W, pady=(4, 0))

        # ── KPI cards ─────────────────────────────────────────────
        cards_frame = tk.Frame(self._gt_nash_frame, bg=BG_ROOT)
        cards_frame.pack(fill=tk.X, padx=20, pady=(6, 6))

        rounds = nash_result.get("rounds", stats.get("rounds", "?"))
        max_rnd = nash_result.get("max_rounds", GameTheoryScheduler.MAX_ROUNDS)
        kpis = [
            ("Nash Status",        "YES ✅" if is_nash else "NO ⚠",   GREEN if is_nash else AMBER),
            ("Rounds / Max",       f"{rounds} / {max_rnd}",           GREEN if is_nash else AMBER),
            ("Total Tasks",        str(int(stats["total_tasks"])),    "#e040fb"),
            ("Avg Usage",          f"{stats['avg_load_pct']:.1f}%",   GREEN),
            ("Std Deviation",      f"{stats['load_std_dev']:.1f}%",   CYAN),
        ]

        for i, (label, value, colour) in enumerate(kpis):
            card = tk.Frame(cards_frame, bg=BG_CARD, padx=10, pady=8,
                            highlightbackground=colour, highlightthickness=2)
            card.grid(row=0, column=i, padx=5, sticky="nsew")
            cards_frame.grid_columnconfigure(i, weight=1)
            tk.Label(card, text=value, font=FONT_STAT_N, bg=BG_CARD, fg=colour).pack()
            tk.Label(card, text=label, font=FONT_STAT_L, bg=BG_CARD, fg=FG_SECONDARY).pack()

        # ── Per-player utility table ───────────────────────────────
        tk.Label(
            self._gt_nash_frame, text="PLAYER UTILITY & STRATEGY PROFILE",
            font=("Segoe UI", 9, "bold"), bg=BG_ROOT, fg=FG_DIM, anchor=tk.W,
        ).pack(fill=tk.X, padx=22, pady=(10, 4))

        tbl = tk.Frame(self._gt_nash_frame, bg=BG_CARD)
        tbl.pack(fill=tk.X, padx=20, pady=(0, 12))

        headers = ["Player (Node)", "Tasks Won", "Utility Score", "Load %", "Capacity", "Status"]
        for j, h in enumerate(headers):
            tk.Label(
                tbl, text=h, font=FONT_BOLD,
                bg=ACCENT_SOFT, fg=FG_PRIMARY, padx=10, pady=5,
            ).grid(row=0, column=j, sticky="nsew")
            tbl.grid_columnconfigure(j, weight=1)

        for i, node in enumerate(self.gt_scheduler.environment.nodes):
            bg_row = BG_CARD if i % 2 == 0 else BG_PANEL
            util = self.gt_scheduler.utilities.get(node.node_id, 0.0)  # type: ignore[union-attr]
            pct  = node.load_percentage
            pct_fg = RED if pct > 80 else (AMBER if pct > 50 else GREEN)

            # In iterative model: if Nash reached, all nodes are stable
            status_text = "✅ Stable" if is_nash else "⚠ Not Converged"
            status_fg   = GREEN if is_nash else AMBER

            vals = [
                (f"Node {node.node_id}",               FG_PRIMARY),
                (str(len(node.assigned_tasks)),         FG_PRIMARY),
                (f"{util:.4f}",                         "#e040fb"),
                (f"{pct:.1f}%",                         pct_fg),
                (f"{node.total_capacity:.0f}",           FG_PRIMARY),
                (status_text,                           status_fg),
            ]
            for j, (txt, fg) in enumerate(vals):
                tk.Label(
                    tbl, text=txt, font=FONT_LABEL,
                    bg=bg_row, fg=fg, padx=10, pady=4,
                ).grid(row=i + 1, column=j, sticky="nsew")

    def _on_reset(self) -> None:
        """Reset the entire simulation."""
        self.environment = None
        self.tasks = []
        self.scheduler = None
        self.gt_scheduler = None
        self.comparison_results = None

        # Clear chart tab
        for w in self.chart_tab.winfo_children():
            w.destroy()
        # Clear dashboard tab
        for w in self.dash_tab.winfo_children():
            w.destroy()
        # Clear comparison tab
        for w in self.compare_tab.winfo_children():
            w.destroy()
        tk.Label(
            self.compare_tab,
            text="Run all algorithms to see the comparison table and charts.",
            font=FONT_SUB, bg=BG_ROOT, fg=FG_DIM,
        ).pack(expand=True)
        # Clear game theory chart / nash sub-tabs
        for w in self._gt_chart_frame.winfo_children():
            w.destroy()
        tk.Label(
            self._gt_chart_frame,
            text="Run Game Theory scheduler to see charts.",
            font=FONT_SUB, bg=BG_ROOT, fg=FG_DIM,
        ).pack(expand=True)
        for w in self._gt_nash_frame.winfo_children():
            w.destroy()
        tk.Label(
            self._gt_nash_frame,
            text="Run Game Theory scheduler to see Nash analysis.",
            font=FONT_SUB, bg=BG_ROOT, fg=FG_DIM,
        ).pack(expand=True)

        # Clear game theory console
        self._gt_clear()
        self._gt_print("╔══════════════════════════════════════════════════════╗", "gt_header")
        self._gt_print("║    Game Theory Task Scheduling Simulator             ║", "gt_header")
        self._gt_print("║    Non-Cooperative Game / Reverse Auction Mode       ║", "gt_header")
        self._gt_print("╚══════════════════════════════════════════════════════╝", "gt_header")
        self._gt_print("")
        self._gt_print("  Generate tasks and click  🎮 Game Theory  to run.", "gt_info")

        self._clear_output()
        self._print_welcome()
        self.notebook.select(0)
        self.status_var.set("● Simulation reset — ready for a new run")
