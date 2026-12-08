"""
gui_layout.py — widget layout builders for the CSI Dataset Recorder GUI
(gui.py's CSIRecorderGUI calls these instead of building widgets inline).

build_gui(): assembles the paned-window skeleton (settings | UART terminal |
heatmap/camera panels). build_recording_settings(), build_uart_terminal(),
build_heatmap_panel(), build_camera_panel(), etc. populate each pane.
Sash positions are persisted to layout_state.json via _load_sashes()/
_save_sashes().

Imported by gui.py — not run directly.
"""
import json
import tkinter as tk
from tkinter import ttk, filedialog
from datetime import datetime

import sv_ttk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from config import (
    HEATMAP_USE_DB,
    COLORMAP_NAME,
    DB_FALLBACK,
    LIN_FALLBACK,
    CAMERA_VIEW_WIDTH,
    CAMERA_VIEW_HEIGHT,
    CAMERA_PAD,
    HEATMAP_CANVAS_WIDTH,
    HEATMAP_CANVAS_HEIGHT,
    SAVE_ROOT,
)

_HEAT_RATIO = HEATMAP_CANVAS_HEIGHT / HEATMAP_CANVAS_WIDTH
_CAM_DEFAULT_RATIO = 9 / 16

LAYOUT_STATE_FILE = SAVE_ROOT / "layout_state.json"
_DEFAULT_SASHES = [290, 1110]


def _load_sashes():
    try:
        if LAYOUT_STATE_FILE.exists():
            with open(LAYOUT_STATE_FILE, "r") as f:
                data = json.load(f)
                sashes = data.get("sashes")
                if isinstance(sashes, list) and len(sashes) == 2:
                    return [int(s) for s in sashes]
    except Exception:
        pass
    return list(_DEFAULT_SASHES)


def _save_sashes(paned):
    try:
        SAVE_ROOT.mkdir(parents=True, exist_ok=True)
        sashes = [paned.sashpos(i) for i in range(2)]
        with open(LAYOUT_STATE_FILE, "w") as f:
            json.dump({"sashes": sashes}, f, indent=2)
    except Exception:
        pass


def build_gui(app):
    sv_ttk.set_theme("light")

    # Match canvas backgrounds to the themed frame color
    _bg = ttk.Style().lookup("TFrame", "background") or "#f0f0f0"
    app._canvas_bg = _bg

    main = ttk.Frame(app.root, padding=8)
    main.pack(fill=tk.BOTH, expand=True)

    paned = ttk.PanedWindow(main, orient=tk.HORIZONTAL)
    paned.pack(fill=tk.BOTH, expand=True)
    app._paned = paned

    left_frame = ttk.LabelFrame(paned, text="Recording Settings", padding=0)
    center_frame = ttk.Frame(paned)
    right_frame = ttk.LabelFrame(paned, text="UART Terminal", padding=10)

    paned.add(left_frame, weight=0)
    paned.add(center_frame, weight=1)
    paned.add(right_frame, weight=0)

    build_recording_settings(app, left_frame)
    build_visual_area(app, center_frame)
    build_uart_terminal(app, right_frame)

    saved = _load_sashes()

    def _restore_sashes():
        try:
            if paned.winfo_width() < 10:
                app.root.after(50, _restore_sashes)
                return
            for i, pos in enumerate(saved):
                paned.sashpos(i, pos)
        except Exception:
            pass

    app.root.after(50, _restore_sashes)
    paned.bind("<ButtonRelease-1>", lambda e: _save_sashes(paned))
    app._save_layout = lambda: _save_sashes(paned)


def _make_scrollable_frame(outer, bg="#f0f0f0"):
    outer.rowconfigure(0, weight=1)
    outer.columnconfigure(0, weight=1)

    canvas = tk.Canvas(outer, highlightthickness=0, bg=bg)
    vsb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=vsb.set)
    canvas.grid(row=0, column=0, sticky="nsew")
    vsb.grid(row=0, column=1, sticky="ns")

    inner = ttk.Frame(canvas, padding=10)
    win_id = canvas.create_window((0, 0), window=inner, anchor="nw")

    def _update_inner_size(e=None):
        cw = canvas.winfo_width()
        ch = canvas.winfo_height()
        if cw < 2:
            return
        ih = inner.winfo_reqheight()
        canvas.itemconfig(win_id, width=cw, height=max(ch, ih))
        canvas.configure(scrollregion=canvas.bbox("all"))

    inner.bind("<Configure>", _update_inner_size)
    canvas.bind("<Configure>", _update_inner_size)

    def _scroll(e):
        canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")

    canvas.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", _scroll))
    canvas.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))
    inner.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", _scroll))
    inner.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))

    return inner, canvas, _scroll


def build_recording_settings(app, outer):
    bg = getattr(app, "_canvas_bg", "#f0f0f0")
    inner, _, scroll_fn = _make_scrollable_frame(outer, bg=bg)
    inner.columnconfigure(1, weight=1)

    r = 0

    def _field(label_text, widget_fn, pady=2):
        nonlocal r
        ttk.Label(inner, text=label_text).grid(
            row=r, column=0, sticky="w", pady=pady, padx=(0, 6)
        )
        w = widget_fn(inner)
        w.grid(row=r, column=1, sticky="ew", pady=pady)
        w.bind("<Enter>", lambda e: w.bind_all("<MouseWheel>", scroll_fn))
        w.bind("<Leave>", lambda e: w.unbind_all("<MouseWheel>"))
        r += 1
        return w

    app.name_var = tk.StringVar()
    app.name_combo = _field("Name:", lambda p: ttk.Combobox(p, textvariable=app.name_var))

    app.lp_var = tk.StringVar(value="LP3")
    app.lp_combo = _field("LaunchPad ID:", lambda p: ttk.Combobox(p, textvariable=app.lp_var))

    app.env_var = tk.StringVar(value="Lab")
    app.env_combo = _field("Environment:", lambda p: ttk.Combobox(p, textvariable=app.env_var))

    app.class_var = tk.StringVar(value="in room 0 out 0")
    _field(
        "Class:",
        lambda p: ttk.Combobox(
            p, textvariable=app.class_var,
            values=["in room 0 out 0", "in room 0 out 1"], state="readonly"
        )
    )

    app.duration_var = tk.StringVar()
    app.duration_combo = _field(
        "Duration (min):", lambda p: ttk.Combobox(p, textvariable=app.duration_var)
    )

    app.ssid_var = tk.StringVar()
    app.ssid_combo = _field("SSID:", lambda p: ttk.Combobox(p, textvariable=app.ssid_var))

    app.sectype_var = tk.StringVar(value="WPA2")
    _field(
        "Security Type:",
        lambda p: ttk.Combobox(
            p, textvariable=app.sectype_var,
            values=["OPEN", "WEP", "WPA", "WPA2", "WPA2_PLUS", "WPA3", "WPA2/WPA3"],
            state="readonly"
        )
    )

    # Password row — inline "Show" checkbox
    ttk.Label(inner, text="Password:").grid(row=r, column=0, sticky="w", pady=2, padx=(0, 6))
    pw_frame = ttk.Frame(inner)
    pw_frame.grid(row=r, column=1, sticky="ew", pady=2)
    pw_frame.columnconfigure(0, weight=1)
    app.password_var = tk.StringVar()
    app.password_entry = ttk.Entry(pw_frame, textvariable=app.password_var, show="*")
    app.password_entry.grid(row=0, column=0, sticky="ew")
    app.show_password_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(
        pw_frame, text="Show",
        variable=app.show_password_var,
        command=lambda: app.password_entry.config(
            show="" if app.show_password_var.get() else "*"
        )
    ).grid(row=0, column=1, padx=(6, 0))
    r += 1

    app.lp_ip_var = tk.StringVar()
    app.lp_ip_combo = _field(
        "LaunchPad IP:", lambda p: ttk.Combobox(p, textvariable=app.lp_ip_var)
    )

    # Camera row — inline Refresh button
    ttk.Label(inner, text="Camera:").grid(row=r, column=0, sticky="w", pady=2, padx=(0, 6))
    cam_frame = ttk.Frame(inner)
    cam_frame.grid(row=r, column=1, sticky="ew", pady=2)
    cam_frame.columnconfigure(0, weight=1)
    app.camera_var = tk.StringVar()
    app.camera_combo = ttk.Combobox(cam_frame, textvariable=app.camera_var, state="readonly")
    app.camera_combo.grid(row=0, column=0, sticky="ew")
    app.camera_combo.bind("<<ComboboxSelected>>", app.on_camera_selected)
    ttk.Button(cam_frame, text="⟳", width=3, command=app.refresh_cameras).grid(
        row=0, column=1, padx=(6, 0)
    )
    r += 1

    # YOLO off toggle
    app.yolo_off_var = tk.BooleanVar(value=False)
    yolo_off_cb = ttk.Checkbutton(
        inner,
        text="Disable YOLO (no camera CSV)",
        variable=app.yolo_off_var,
    )
    yolo_off_cb.grid(row=r, column=0, columnspan=2, sticky="w", pady=2)
    r += 1

    # Notes row — free-text metadata saved into the recording JSON
    ttk.Label(inner, text="Notes:").grid(row=r, column=0, sticky="nw", pady=2, padx=(0, 6))
    notes_frame = ttk.Frame(inner)
    notes_frame.grid(row=r, column=1, sticky="ew", pady=2)
    notes_frame.columnconfigure(0, weight=1)
    app.notes_text = tk.Text(notes_frame, height=3, wrap=tk.WORD, font=("Segoe UI", 9))
    app.notes_text.grid(row=0, column=0, sticky="ew")
    notes_vsb = ttk.Scrollbar(notes_frame, orient="vertical", command=app.notes_text.yview)
    notes_vsb.grid(row=0, column=1, sticky="ns")
    app.notes_text.config(yscrollcommand=notes_vsb.set)

    def _notes_scroll(e):
        app.notes_text.yview_scroll(int(-1 * (e.delta / 120)), "units")

    app.notes_text.bind("<Enter>", lambda e: app.notes_text.bind_all("<MouseWheel>", _notes_scroll))
    app.notes_text.bind("<Leave>", lambda e: app.notes_text.bind_all("<MouseWheel>", scroll_fn))
    r += 1

    # Room State row — image file picker
    ttk.Label(inner, text="Room State:").grid(row=r, column=0, sticky="w", pady=2, padx=(0, 6))
    rs_frame = ttk.Frame(inner)
    rs_frame.grid(row=r, column=1, sticky="ew", pady=2)
    rs_frame.columnconfigure(0, weight=1)
    app.room_state_var = tk.StringVar()
    rs_entry = ttk.Entry(rs_frame, textvariable=app.room_state_var, state="readonly")
    rs_entry.grid(row=0, column=0, sticky="ew")
    ttk.Button(
        rs_frame, text="Browse",
        command=lambda: app.room_state_var.set(
            filedialog.askopenfilename(
                title="Select Room State Photo",
                filetypes=[
                    ("Image files", "*.png *.jpg *.jpeg *.bmp *.gif *.tiff *.webp"),
                    ("All files", "*.*"),
                ]
            ) or app.room_state_var.get()
        )
    ).grid(row=0, column=1, padx=(6, 0))
    r += 1

    # Out of room presence area — image file picker
    ttk.Label(inner, text="Out of room\npresence area:").grid(row=r, column=0, sticky="w", pady=2, padx=(0, 6))
    orp_frame = ttk.Frame(inner)
    orp_frame.grid(row=r, column=1, sticky="ew", pady=2)
    orp_frame.columnconfigure(0, weight=1)
    app.out_room_presence_var = tk.StringVar()
    ttk.Entry(orp_frame, textvariable=app.out_room_presence_var, state="readonly").grid(row=0, column=0, sticky="ew")
    ttk.Button(
        orp_frame, text="Browse",
        command=lambda: app.out_room_presence_var.set(
            filedialog.askopenfilename(
                title="Select Out of Room Presence Area Photo",
                filetypes=[
                    ("Image files", "*.png *.jpg *.jpeg *.bmp *.gif *.tiff *.webp"),
                    ("All files", "*.*"),
                ]
            ) or app.out_room_presence_var.get()
        )
    ).grid(row=0, column=1, padx=(6, 0))
    r += 1

    # Start Time row — hour/minute dropdowns + Schedule checkbox
    ttk.Label(inner, text="Start Time:").grid(row=r, column=0, sticky="w", pady=2, padx=(0, 6))
    st_frame = ttk.Frame(inner)
    st_frame.grid(row=r, column=1, sticky="ew", pady=2)
    _now = datetime.now()
    app.schedule_hour_var = tk.StringVar(value=f"{_now.hour:02d}")
    app.schedule_minute_var = tk.StringVar(value=f"{_now.minute:02d}")
    ttk.Combobox(
        st_frame, textvariable=app.schedule_hour_var,
        values=[f"{h:02d}" for h in range(24)],
        state="readonly", width=4
    ).pack(side=tk.LEFT)
    ttk.Label(st_frame, text=":").pack(side=tk.LEFT, padx=2)
    ttk.Combobox(
        st_frame, textvariable=app.schedule_minute_var,
        values=[f"{m:02d}" for m in range(60)],
        state="readonly", width=4
    ).pack(side=tk.LEFT)
    app.schedule_enabled_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(st_frame, text="Schedule", variable=app.schedule_enabled_var).pack(side=tk.LEFT, padx=(8, 0))
    r += 1

    ttk.Separator(inner, orient="horizontal").grid(
        row=r, column=0, columnspan=2, sticky="ew", pady=4
    )
    r += 1

    app.start_btn = ttk.Button(inner, text="Start Recording", command=app.start_recording)
    app.start_btn.grid(row=r, column=0, columnspan=2, sticky="ew", pady=2)
    r += 1

    app.cancel_schedule_btn = ttk.Button(
        inner, text="Cancel Schedule", command=app._cancel_scheduled_start, state=tk.DISABLED
    )
    app.cancel_schedule_btn.grid(row=r, column=0, columnspan=2, sticky="ew", pady=2)
    r += 1

    app.stop_btn = ttk.Button(
        inner, text="Stop + Save", command=app.stop_recording, state=tk.DISABLED
    )
    app.stop_btn.grid(row=r, column=0, columnspan=2, sticky="ew", pady=2)
    r += 1

    app.cancel_btn = ttk.Button(
        inner, text="Cancel + Delete", command=app.cancel_recording, state=tk.DISABLED
    )
    app.cancel_btn.grid(row=r, column=0, columnspan=2, sticky="ew", pady=2)
    r += 1

    ttk.Separator(inner, orient="horizontal").grid(
        row=r, column=0, columnspan=2, sticky="ew", pady=4
    )
    r += 1

    app.status_var = tk.StringVar(value="Ready")
    ttk.Label(inner, textvariable=app.status_var, wraplength=260).grid(
        row=r, column=0, columnspan=2, sticky="w", pady=2
    )
    r += 1

    app.progress_var = tk.DoubleVar(value=0.0)
    app.progress_bar = ttk.Progressbar(inner, variable=app.progress_var, maximum=100)
    app.progress_bar.grid(row=r, column=0, columnspan=2, sticky="ew", pady=2)
    r += 1

    # Distribute all rows evenly across the column height
    for i in range(r):
        inner.rowconfigure(i, weight=1, minsize=30)


def build_uart_terminal(app, frame):
    frame.columnconfigure(1, weight=1)
    frame.rowconfigure(4, weight=1)

    # Row 0: COM port + baud rate
    ttk.Label(frame, text="COM:").grid(row=0, column=0, sticky="w")
    app.com_var = tk.StringVar()
    app.com_combo = ttk.Combobox(frame, textvariable=app.com_var, width=10)
    app.com_combo.grid(row=0, column=1, sticky="ew", padx=(4, 0))
    ttk.Button(frame, text="⟳", width=3, command=app.refresh_com_ports).grid(
        row=0, column=2, padx=(4, 8)
    )
    ttk.Label(frame, text="Baud:").grid(row=0, column=3, sticky="w")
    app.baud_var = tk.StringVar(value="115200")
    ttk.Entry(frame, textvariable=app.baud_var, width=8).grid(row=0, column=4, padx=(4, 0))

    # Row 1: connect / disconnect buttons
    app.uart_connect_btn = ttk.Button(
        frame, text="Connect UART + WLAN Autostart", command=app.connect_uart
    )
    app.uart_connect_btn.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(8, 3))
    app.uart_disconnect_btn = ttk.Button(
        frame, text="Disconnect", command=app.disconnect_uart, state=tk.DISABLED
    )
    app.uart_disconnect_btn.grid(row=1, column=3, columnspan=2, sticky="ew", pady=(8, 3), padx=(4, 0))

    # Row 2: status indicators
    app.uart_status_label = tk.Label(
        frame, text="● Disconnected", bg="#e53935", fg="white",
        padx=8, pady=3, font=("Segoe UI", 9, "bold")
    )
    app.uart_status_label.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 8))
    app.wlan_status_var = tk.StringVar(value="WLAN: Not Ready ❌")
    ttk.Label(frame, textvariable=app.wlan_status_var).grid(
        row=2, column=2, columnspan=3, sticky="w", pady=(0, 8), padx=(8, 0)
    )

    # Row 3: command entry + send/clear
    ttk.Label(frame, text="Cmd:").grid(row=3, column=0, sticky="w")
    app.uart_cmd_var = tk.StringVar()
    cmd_entry = ttk.Entry(frame, textvariable=app.uart_cmd_var)
    cmd_entry.grid(row=3, column=1, columnspan=2, sticky="ew", padx=(4, 0))
    cmd_entry.bind("<Return>", lambda event: app.send_uart_command())
    ttk.Button(frame, text="Send", command=app.send_uart_command).grid(
        row=3, column=3, padx=(4, 2)
    )
    ttk.Button(
        frame, text="Clear",
        command=lambda: app.uart_text.delete("1.0", tk.END)
    ).grid(row=3, column=4)

    # Row 4: scrollable UART log
    app.uart_text = tk.Text(
        frame, wrap=tk.WORD, font=("Consolas", 9),
        bg="#ffffff", fg="#1a1a1a", insertbackground="#1a1a1a",
        relief="flat", borderwidth=1
    )
    app.uart_text.grid(row=4, column=0, columnspan=4, sticky="nsew", pady=(8, 0))
    vsb = ttk.Scrollbar(frame, command=app.uart_text.yview)
    vsb.grid(row=4, column=4, sticky="ns", pady=(8, 0))
    app.uart_text.config(yscrollcommand=vsb.set)


def build_visual_area(app, center_frame):
    build_heatmap_panel(app, center_frame)
    build_camera_panel(app, center_frame)


def build_heatmap_panel(app, center_frame):
    heat_frame = ttk.LabelFrame(center_frame, text="CSI Heatmap", padding=5)
    heat_frame.pack(side=tk.TOP, fill=tk.X, pady=(0, 6))

    dpi = 100
    fig = Figure(
        figsize=(HEATMAP_CANVAS_WIDTH / dpi, HEATMAP_CANVAS_HEIGHT / dpi),
        dpi=dpi
    )

    app.ax = fig.add_subplot(111)
    app.im = app.ax.imshow(
        app.heat_mat,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
    )
    app.im.set_cmap(COLORMAP_NAME)
    app.im.set_clim(*(DB_FALLBACK if HEATMAP_USE_DB else LIN_FALLBACK))

    cmap = app.im.get_cmap()
    try:
        cmap = cmap.copy()
        cmap.set_bad(color="black")
        app.im.set_cmap(cmap)
    except Exception:
        pass

    app.ax.set_title("Amplitude Heatmap (52 subcarriers)")
    app.ax.set_xlabel("Packet index (rolling window)")
    app.ax.set_ylabel("Subcarrier")

    cbar = fig.colorbar(app.im, ax=app.ax)
    cbar.set_label("Magnitude (dB)" if HEATMAP_USE_DB else "Magnitude")

    app.canvas = FigureCanvasTkAgg(fig, master=heat_frame)
    heat_canvas_widget = app.canvas.get_tk_widget()
    heat_canvas_widget.configure(width=HEATMAP_CANVAS_WIDTH, height=HEATMAP_CANVAS_HEIGHT)
    heat_canvas_widget.pack(anchor="center")
    app.canvas.draw_idle()

    _last_heat_w = [0]

    def _on_heat_resize(e):
        w = e.width - 10
        if w < 50 or abs(w - _last_heat_w[0]) < 2:
            return
        _last_heat_w[0] = w
        h = max(50, int(w * _HEAT_RATIO))
        heat_canvas_widget.configure(width=w, height=h)
        fig.set_size_inches(w / dpi, h / dpi)
        app.canvas.draw_idle()

    heat_frame.bind("<Configure>", _on_heat_resize)


def _build_camera_canvas_in(app, container):
    _init_h = int((CAMERA_VIEW_WIDTH - 2 * CAMERA_PAD) * _CAM_DEFAULT_RATIO) + 2 * CAMERA_PAD
    init_w = CAMERA_VIEW_WIDTH

    camera_holder = tk.Frame(container, width=init_w, height=_init_h, bg="black")
    camera_holder.pack(anchor="center")
    camera_holder.pack_propagate(False)

    app.camera_canvas = tk.Canvas(
        camera_holder, width=init_w, height=_init_h, bg="black", highlightthickness=0
    )
    app.camera_canvas.pack(fill=tk.BOTH, expand=True)
    app.camera_canvas.create_text(
        init_w // 2, _init_h // 2,
        text="No Feed\nCamera not started",
        fill="gray", font=("Segoe UI", 14), justify="center", tags="idle_msg"
    )

    def _reposition_idle_text(e):
        app.camera_canvas.coords("idle_msg", e.width // 2, e.height // 2)

    app.camera_canvas.bind("<Configure>", _reposition_idle_text)

    _last_cam_w = [0]

    def _resize_camera_canvas():
        w = container.winfo_width() - 10
        if w < 50:
            return
        ratio = getattr(app, "_camera_native_ratio", _CAM_DEFAULT_RATIO)
        inner_w = max(10, w - 2 * CAMERA_PAD)
        canvas_h = int(inner_w * ratio) + 2 * CAMERA_PAD
        camera_holder.configure(width=w, height=canvas_h)
        app.camera_canvas.configure(width=w, height=canvas_h)

    def _on_camera_resize(e):
        w = e.width - 10
        if w < 50 or abs(w - _last_cam_w[0]) < 2:
            return
        _last_cam_w[0] = w
        ratio = getattr(app, "_camera_native_ratio", _CAM_DEFAULT_RATIO)
        inner_w = max(10, w - 2 * CAMERA_PAD)
        canvas_h = int(inner_w * ratio) + 2 * CAMERA_PAD
        camera_holder.configure(width=w, height=canvas_h)
        app.camera_canvas.configure(width=w, height=canvas_h)

    container.bind("<Configure>", _on_camera_resize)
    app._resize_camera_canvas = _resize_camera_canvas


def _build_gt_graph_in(app, container):
    _init_h = int((CAMERA_VIEW_WIDTH - 2 * CAMERA_PAD) * _CAM_DEFAULT_RATIO) + 2 * CAMERA_PAD
    gt_w = max(320, CAMERA_VIEW_WIDTH // 2)

    dpi = 100
    fig = Figure(figsize=(gt_w / dpi, _init_h / dpi), dpi=dpi)
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 20)
    ax.set_ylim(-0.15, 1.15)
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["no presence", "presence"], fontsize=8)
    ax.set_title("YOLO vs Chip Inference", fontsize=9, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=8)

    yolo_line, = ax.plot(
        [], [], drawstyle="steps-post", color="#1565C0", linewidth=2, label="YOLO"
    )
    chip_line, = ax.plot(
        [], [], drawstyle="steps-post", color="#E65100", linewidth=2,
        linestyle="--", label="Chip"
    )
    ax.legend(loc="upper right", fontsize=8)

    idle_text = ax.text(
        0.5, 0.5, "Waiting for recording…",
        transform=ax.transAxes, ha="center", va="center",
        fontsize=10, color="gray", style="italic"
    )

    fig.tight_layout(pad=1.2)

    gt_canvas = FigureCanvasTkAgg(fig, master=container)
    gt_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    gt_canvas.draw_idle()

    app.gt_fig = fig
    app.gt_ax = ax
    app.gt_canvas = gt_canvas
    app.gt_yolo_line = yolo_line
    app.gt_chip_line = chip_line
    app.gt_idle_text = idle_text


def build_camera_panel(app, center_frame):
    camera_frame = ttk.LabelFrame(center_frame, text="Camera + YOLO", padding=5)
    camera_frame.pack(side=tk.TOP, fill=tk.X)

    if getattr(app, "gt_mode", False):
        split = ttk.Frame(camera_frame)
        split.pack(fill=tk.BOTH, expand=True)
        split.columnconfigure(0, weight=1)
        split.columnconfigure(1, weight=1)
        split.rowconfigure(0, weight=1)

        cam_cell = ttk.Frame(split)
        cam_cell.grid(row=0, column=0, sticky="nsew", padx=(0, 3))

        gt_cell = ttk.Frame(split)
        gt_cell.grid(row=0, column=1, sticky="nsew", padx=(3, 0))

        _build_camera_canvas_in(app, cam_cell)
        _build_gt_graph_in(app, gt_cell)
    else:
        _build_camera_canvas_in(app, camera_frame)

    app.camera_status_var = tk.StringVar(value="YOLO: not running")
    ttk.Label(
        camera_frame,
        textvariable=app.camera_status_var,
        wraplength=CAMERA_VIEW_WIDTH,
    ).pack(fill=tk.X, padx=4, pady=(6, 2))

    app.camera_csv_var = tk.StringVar(value="Camera CSV: not started")
    ttk.Label(
        camera_frame,
        textvariable=app.camera_csv_var,
        wraplength=CAMERA_VIEW_WIDTH,
    ).pack(fill=tk.X, padx=4, pady=(2, 2))
