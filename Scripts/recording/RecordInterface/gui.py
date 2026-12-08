"""
gui.py — CSIRecorderGUI, the main window for the CSI Dataset Recorder +
UART Terminal. Ties together the other RecordInterface modules:

- hardware.UARTManager / BroadcastManager: connects to the LaunchPad's
  serial port and starts the RF-traffic broadcaster.
- csi_receiver.CSIReceiver: listens for UDP CSI packets and writes the
  recording CSV, live-feeding a heatmap.
- camera_yolo.CameraYoloRecorder: records a parallel *_camera_yolo.csv of
  YOLO-detected presence, for ground-truth labeling.
- gui_layout.build_gui(): builds the actual widget layout.

Recordings are saved under Dataset/RawRecordings (config.SAVE_ROOT).
Launched via main_record.py, not run directly.
"""
import csv
import re
import time
import json
import queue
import threading
import ipaddress
import socket
from datetime import datetime

import tkinter as tk
from tkinter import messagebox

import numpy as np
from PIL import Image, ImageTk

from camera_yolo import CameraYoloRecorder, list_available_cameras

from config import (
    PACKETS_TO_SAVE,
    SKIP_SECONDS,
    VALID_INDICES,
    SAVE_ROOT,
    HEATMAP_USE_DB,
    HEATMAP_WIDTH,
    UI_FPS,
    QUEUE_MAX,
    DRAIN_PER_TICK,
    YOLO_MODEL_PATH,
    YOLO_CONF_THRESHOLD,
    YOLO_FRAME_INTERVAL_SEC,
    CAMERA_VIEW_WIDTH,
    CAMERA_VIEW_HEIGHT,
    CAMERA_PAD,
)

from hardware import UARTManager, BroadcastManager
from csi_receiver import CSIReceiver
from gui_layout import build_gui

_PRESENCE_LINE_RE = re.compile(r'\[(?:OUT_)?PRESENCE\].*?->\s*(NO PRESENCE|PRESENCE)')

DEFAULT_BROADCAST_IP = "255.255.255.255"

AUTOCOMPLETE_HISTORY_FILE = SAVE_ROOT / "gui_autocomplete_history.json"
AUTOCOMPLETE_HISTORY_LIMIT = 20


class CSIRecorderGUI:
    def __init__(self, root, gt_mode=False):
        self.root = root
        self.root.title("CSI Dataset Recorder + UART Terminal")
        self.root.geometry("1500x1000")

        self.sample_q = queue.Queue(maxsize=QUEUE_MAX)
        self.stop_event = threading.Event()
        self.worker_thread = None
        self.receiver = None

        self.camera_yolo = None
        self.camera_csv_file = None
        self.camera_frame_q = queue.Queue(maxsize=1)
        self.camera_photo = None

        self.camera_after_id = None
        self.heatmap_after_id = None
        self.status_after_id = None
        self.is_closing = False

        self.gt_mode = gt_mode
        self.gt_yolo_times = []
        self.gt_yolo_values = []
        self.gt_chip_times = []
        self.gt_chip_values = []
        self.gt_after_id = None

        self.recording = False
        self.csv_file = None
        self.json_file = None
        self.start_record_time = None
        self.record_duration_sec = None

        self._scheduled_start_after_id = None
        self._scheduled_target_time = None

        self.cancel_recording_requested = False
        self.delete_recording_on_finish = False
        self.close_after_recording_finish = False

        self.pending_recording_values = None
        self.current_pc_ip = None

        self.autocomplete_history = self.load_autocomplete_history()

        self.stats = {
            "saved": 0,
            "rx_count": 0,
            "rx_last_t": time.time(),
            "last_ts": 0,
            "start_t": time.time(),
            "skip_end_t": time.time() + SKIP_SECONDS,
            "rate": 0.0,
        }

        self.uart = UARTManager(
            on_text=lambda text: self.root.after(
                0,
                lambda t=text: self.append_uart_text(t)
            ),
            on_error=lambda message: self.root.after(
                0,
                lambda m=message: messagebox.showerror("UART Error", m)
            )
        )

        self.broadcast = BroadcastManager(
            on_text=lambda text: self.root.after(
                0,
                lambda t=text: self.append_uart_text(t)
            ),
            on_error=lambda message: self.root.after(
                0,
                lambda m=message: messagebox.showerror("Broadcast Error", m)
            )
        )

        self.wlan_initialized = False
        # True once the device's wlan_autostart flow has settled (connected or
        # explicitly disconnected / timed out). Guards against sending
        # wlan_connect while wlan_autostart is still holding the CME state
        # machine in "connecting" state (User 1), which causes the
        # CmeStationFlowSmValidateTransitionUserEvent collision.
        self._wlan_ready = False
        self._wlan_currently_connected = False  # True after "local interface IP is" seen
        self._autostart_ready_timer = None   # fallback if no WLAN event arrives

        # Event-driven post-connect flow (replaces the fixed 15 s timer).
        self._awaiting_post_connect = False
        self._post_connect_cb = None
        self._post_connect_timer = None      # 30 s fallback

        # csi_get_results is held until the device reconfirms its IP after
        # csi_enable, preventing the CME sl_WlanConnect() collision in state 4.
        self._pending_csi_complete_cb = None
        self._csi_ready_fallback_timer = None

        self.heat_mat = np.full(
            (len(VALID_INDICES), HEATMAP_WIDTH),
            np.nan,
            dtype=np.float32
        )

        self.gui_state = {
            "total": 0,
            "write_idx": 0,
            "filled": 0,
            "last_col": None,
        }

        build_gui(self)
        self.apply_autocomplete_history_to_gui()

        if hasattr(self, "lp_ip_var") and not self.lp_ip_var.get().strip():
            self.lp_ip_var.set(DEFAULT_BROADCAST_IP)

        self.refresh_com_ports()
        self.refresh_cameras()

        self.update_camera_loop()
        self.update_heatmap_loop()
        self.update_status_loop()

        if self.gt_mode:
            self.update_gt_graph_loop()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    @property
    def uart_connected(self):
        return self.uart.is_connected()

    def load_autocomplete_history(self):
        default_history = {
            "name": [],
            "lp_id": [],
            "environment": [],
            "class": [],
            "duration": [],
            "ssid": [],
            "sectype": [],
            "password": [],
            "launchpad_ip": [],
        }

        try:
            if AUTOCOMPLETE_HISTORY_FILE.exists():
                with open(AUTOCOMPLETE_HISTORY_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)

                for key in default_history:
                    if key in data and isinstance(data[key], list):
                        clean_values = []

                        for value in data[key]:
                            if isinstance(value, str):
                                stripped_value = value.strip()
                                if stripped_value and stripped_value not in clean_values:
                                    clean_values.append(stripped_value)

                        default_history[key] = clean_values[:AUTOCOMPLETE_HISTORY_LIMIT]

        except Exception:
            pass

        return default_history

    def save_autocomplete_history(self):
        try:
            SAVE_ROOT.mkdir(parents=True, exist_ok=True)

            with open(AUTOCOMPLETE_HISTORY_FILE, "w", encoding="utf-8") as f:
                json.dump(
                    self.autocomplete_history,
                    f,
                    indent=4,
                    ensure_ascii=False
                )

        except Exception as e:
            self.append_uart_text(f"\n[WARN] Could not save autocomplete history: {e}\n")

    def add_value_to_autocomplete_history(self, key, value):
        value = value.strip()

        if not value:
            return

        values = self.autocomplete_history.get(key, [])

        if value in values:
            values.remove(value)

        values.insert(0, value)

        self.autocomplete_history[key] = values[:AUTOCOMPLETE_HISTORY_LIMIT]

    def remember_current_recording_fields(self):
        self.add_value_to_autocomplete_history("name", self.name_var.get())
        self.add_value_to_autocomplete_history("lp_id", self.lp_var.get())
        self.add_value_to_autocomplete_history("environment", self.env_var.get())
        self.add_value_to_autocomplete_history("class", self.class_var.get())
        self.add_value_to_autocomplete_history("duration", self.duration_var.get())
        self.add_value_to_autocomplete_history("ssid", self.ssid_var.get())
        self.add_value_to_autocomplete_history("sectype", self.sectype_var.get())
        self.add_value_to_autocomplete_history("password", self.password_var.get())
        self.add_value_to_autocomplete_history("launchpad_ip", self.lp_ip_var.get())

        self.save_autocomplete_history()
        self.apply_autocomplete_history_to_gui()

    def apply_autocomplete_history_to_gui(self):
        # combo fields: populate dropdown list AND restore last selected value
        combo_mapping = {
            "name":        ("name_combo",     "name_var"),
            "lp_id":       ("lp_combo",       "lp_var"),
            "environment": ("env_combo",      "env_var"),
            "duration":    ("duration_combo", "duration_var"),
            "ssid":        ("ssid_combo",     "ssid_var"),
            "launchpad_ip":("lp_ip_combo",    "lp_ip_var"),
        }

        for history_key, (combo_attr, var_attr) in combo_mapping.items():
            combo = getattr(self, combo_attr, None)
            var   = getattr(self, var_attr, None)
            history = self.autocomplete_history.get(history_key, [])
            if combo is not None:
                combo["values"] = history
            if history and var is not None:
                var.set(history[0])

        # non-combo fields: restore last used value
        for history_key, var_attr in [
            ("class",    "class_var"),
            ("sectype",  "sectype_var"),
            ("password", "password_var"),
        ]:
            history = self.autocomplete_history.get(history_key, [])
            var = getattr(self, var_attr, None)
            if history and var is not None:
                var.set(history[0])

    def get_pc_ip_for_csi(self):
        candidates = []

        lp_ip = self.lp_ip_var.get().strip()
        if lp_ip and lp_ip != DEFAULT_BROADCAST_IP:
            candidates.append(lp_ip)

        candidates.append("8.8.8.8")

        for target in candidates:
            sock = None

            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.connect((target, 5004))
                pc_ip = sock.getsockname()[0]
                sock.close()

                if pc_ip and not pc_ip.startswith("127."):
                    return pc_ip

            except Exception:
                try:
                    if sock:
                        sock.close()
                except Exception:
                    pass

        try:
            pc_ip = socket.gethostbyname(socket.gethostname())
            if pc_ip and not pc_ip.startswith("127."):
                return pc_ip
        except Exception:
            pass

        return None

    def refresh_com_ports(self):
        ports = self.uart.get_com_ports()
        self.com_combo["values"] = ports
        if ports and not self.com_var.get():
            self.com_var.set(ports[0])

    def append_uart_text(self, text):
        at_bottom = self.uart_text.yview()[1] >= 1.0
        self.uart_text.insert(tk.END, text)
        if at_bottom:
            self.uart_text.see(tk.END)
        self._parse_uart_for_wlan_events(text)

    def _parse_uart_for_wlan_events(self, text):
        """Parse every UART line for WLAN state-machine events.

        We intentionally match "local interface IP is" (the status_callback==UP
        line) rather than "WLAN_EVENT_CONNECT", because:
          - "WLAN_EVENT_CONNECTING" is a substring of "WLAN_EVENT_CONNECT" and
            fires before DHCP, causing commands to be sent to an interface
            that has no IP yet (which destabilises the stack).
          - "local interface IP is ..." is the authoritative "DHCP done, stack
            fully ready" signal from the SimpleLink network driver.
        """
        if "local interface IP is" in text:
            self._on_wlan_ip_acquired()
        elif "WLAN_EVENT_DISCONNECT" in text:
            self._on_wlan_event_disconnect()

        if self.gt_mode and self.recording and self.start_record_time is not None:
            for m in _PRESENCE_LINE_RE.finditer(text):
                value = 0 if m.group(1) == "NO PRESENCE" else 1
                t_sec = time.time() - self.start_record_time
                if t_sec >= SKIP_SECONDS:
                    self.gt_chip_times.append(t_sec)
                    self.gt_chip_values.append(value)

    def _mark_wlan_ready(self):
        """Mark the device as idle and safe for a new wlan_connect."""
        self._wlan_ready = True
        if self._autostart_ready_timer:
            try:
                self.root.after_cancel(self._autostart_ready_timer)
            except Exception:
                pass
            self._autostart_ready_timer = None
        self.wlan_status_var.set("WLAN: Ready ✅")

    def _on_wlan_ip_acquired(self):
        """Called every time the device prints 'local interface IP is ...' on UART.

        This fires for:
          1. The initial DHCP assignment after wlan_connect — gates recording start.
          2. The IP reconfirmation after csi_enable — gates csi_get_results.
          3. Any later renewal — no-op once both stages are consumed.
        """
        self._wlan_currently_connected = True
        if not self._wlan_ready:
            self._mark_wlan_ready()

        if self._awaiting_post_connect and self._post_connect_cb:
            # Stage 1: first IP assignment → schedule iperf + csi_enable.
            cb = self._post_connect_cb
            self._post_connect_cb = None
            self._awaiting_post_connect = False
            if self._post_connect_timer:
                try:
                    self.root.after_cancel(self._post_connect_timer)
                except Exception:
                    pass
                self._post_connect_timer = None
            # IP is confirmed; 1 s settle before iperf/csi commands.
            self.root.after(1000, lambda: self.send_post_connect_commands(cb))

        elif self._pending_csi_complete_cb:
            # Stage 2: IP reconfirmed after csi_enable → now safe for csi_get_results.
            cb = self._pending_csi_complete_cb
            self._pending_csi_complete_cb = None
            if self._csi_ready_fallback_timer:
                try:
                    self.root.after_cancel(self._csi_ready_fallback_timer)
                except Exception:
                    pass
                self._csi_ready_fallback_timer = None
            self.root.after(500, lambda: self._fire_csi_get_results(cb))

    def _on_wlan_event_disconnect(self):
        """Called whenever the device reports WLAN_EVENT_DISCONNECT on UART."""
        self._wlan_currently_connected = False
        if not self._wlan_ready:
            # wlan_autostart finished without connecting (no saved profile or
            # profile auth failed). The CME state machine is now idle.
            self._mark_wlan_ready()

    def _post_connect_fallback(self):
        """Fire post-connect commands if WLAN_EVENT_CONNECT never arrived."""
        if self._awaiting_post_connect and self._post_connect_cb:
            self.append_uart_text(
                "[WARN] WLAN_EVENT_CONNECT not detected within timeout; "
                "proceeding anyway.\n"
            )
            cb = self._post_connect_cb
            self._post_connect_cb = None
            self._awaiting_post_connect = False
            self._post_connect_timer = None
            self.send_post_connect_commands(cb)

    def _arm_csi_get_results(self, on_complete):
        """Called after iperf + csi_enable are sent.  Waits for the device to
        reconfirm its IP (status_callback==UP after csi_enable) before sending
        csi_get_results.  If no confirmation arrives within 10 s, falls back to
        sending it anyway so a slow network doesn't block recording forever.
        """
        self.append_uart_text(
            "[INFO] Waiting for IP reconfirmation after csi_enable "
            "before sending csi_get_results…\n"
        )
        self._pending_csi_complete_cb = on_complete
        self._csi_ready_fallback_timer = self.root.after(
            10000, self._csi_ready_fallback
        )

    def _csi_ready_fallback(self):
        """Send csi_get_results unconditionally if the IP reconfirmation
        never arrived within the timeout window."""
        if self._pending_csi_complete_cb:
            self.append_uart_text(
                "[WARN] IP reconfirmation after csi_enable timed out; "
                "sending csi_get_results anyway.\n"
            )
            cb = self._pending_csi_complete_cb
            self._pending_csi_complete_cb = None
            self._csi_ready_fallback_timer = None
            self._fire_csi_get_results(cb)

    def _fire_csi_get_results(self, on_complete):
        """Send csi_get_results then hand off to the recording-start callback."""
        self.send_uart_command("csi_get_results", clear_entry=False)
        if on_complete:
            self.root.after(1000, on_complete)

    def connect_uart(self):
        if self.uart_connected:
            return

        port = self.com_var.get().strip()
        if not port:
            messagebox.showerror("UART Error", "Please select a COM port.")
            return

        try:
            baud = int(self.baud_var.get().strip())
        except ValueError:
            messagebox.showerror("UART Error", "Baud rate must be a number.")
            return

        ok = self.uart.connect(port, baud)
        if not ok:
            return

        self.wlan_initialized = False

        self.uart_connect_btn.config(state=tk.DISABLED)
        self.uart_disconnect_btn.config(state=tk.NORMAL)
        self.uart_status_label.config(text="● Connected", bg="#43a047")

        self.append_uart_text(f"\n[UART CONNECTED] {port} @ {baud}\n")
        self.append_uart_text("[INFO] Sending wlan_autostart automatically...\n")

        self.root.after(500, self.send_wlan_autostart)

    def send_wlan_autostart(self):
        if not self.uart_connected:
            return

        self._wlan_ready = False
        self.wlan_status_var.set("WLAN: Initializing… ⏳")

        ok = self.send_uart_command("wlan_autostart", clear_entry=False)
        if ok:
            self.wlan_initialized = True
            self.append_uart_text(
                "[INFO] wlan_autostart sent. Waiting for device to finish "
                "initializing before Start Recording is allowed.\n"
            )
            # If the device has no saved profile it will not emit
            # WLAN_EVENT_CONNECT; mark ready after 10 s as a fallback.
            self._autostart_ready_timer = self.root.after(
                10000, self._mark_wlan_ready
            )

    def disconnect_uart(self):
        self.uart.disconnect()
        self.wlan_initialized = False
        self._wlan_ready = False
        self._wlan_currently_connected = False
        self._pending_csi_complete_cb = None
        if self._csi_ready_fallback_timer:
            try:
                self.root.after_cancel(self._csi_ready_fallback_timer)
            except Exception:
                pass
            self._csi_ready_fallback_timer = None

        if self._autostart_ready_timer:
            try:
                self.root.after_cancel(self._autostart_ready_timer)
            except Exception:
                pass
            self._autostart_ready_timer = None

        self.uart_connect_btn.config(state=tk.NORMAL)
        self.uart_disconnect_btn.config(state=tk.DISABLED)
        self.uart_status_label.config(text="● Disconnected", bg="#e53935")
        self.wlan_status_var.set("WLAN: Not Ready ❌")

        self.append_uart_text("\n[UART DISCONNECTED]\n")

    def send_uart_command(self, command=None, clear_entry=True):
        if command is None:
            command = self.uart_cmd_var.get().strip()

        if not command:
            return False

        if not self.uart_connected:
            messagebox.showerror("UART Error", "UART is not connected.")
            return False

        ok = self.uart.send_command(command)
        if ok and clear_entry:
            self.uart_cmd_var.set("")

        return ok

    def validate_inputs(self):
        name = self.name_var.get().strip()
        lp_id = self.lp_var.get().strip()
        env = self.env_var.get().strip()
        cls = self.class_var.get().strip().lower()
        duration_text = self.duration_var.get().strip()
        lp_ip = self.lp_ip_var.get().strip()

        if not name:
            messagebox.showerror("Missing field", "Please enter Name.")
            return None
        if not lp_id:
            messagebox.showerror("Missing field", "Please enter LaunchPad ID.")
            return None
        if not env:
            messagebox.showerror("Missing field", "Please enter Environment.")
            return None
        if cls not in ["in room 0 out 0", "in room 0 out 1"]:
            messagebox.showerror("Invalid class", "Class must be 'in room 0 out 0' or 'in room 0 out 1'.")
            return None

        if not lp_ip:
            lp_ip = DEFAULT_BROADCAST_IP

        try:
            ipaddress.ip_address(lp_ip)
        except ValueError:
            messagebox.showerror("IP Error", "Invalid LaunchPad IP address.")
            return None

        duration_sec = None
        if duration_text:
            try:
                duration_minutes = float(duration_text)
                if duration_minutes <= 0:
                    raise ValueError
                duration_sec = duration_minutes * 60
            except ValueError:
                messagebox.showerror("Invalid duration", "Duration must be a positive number in minutes.")
                return None

        return name, lp_id, env, cls, duration_sec, lp_ip

    def send_start_device_sequence(self, on_complete):
        if not self.uart_connected:
            messagebox.showerror("UART Error", "UART must be connected before starting recording.")
            return False

        if not self.wlan_initialized:
            messagebox.showerror(
                "WLAN Error",
                "WLAN was not initialized. Connect UART first so wlan_autostart can run."
            )
            return False

        if not self._wlan_ready:
            messagebox.showerror(
                "WLAN Error",
                "WLAN is still initializing after wlan_autostart.\n"
                "Please wait a moment for the device to be ready."
            )
            return False

        ssid = self.ssid_var.get().strip()
        sectype = self.sectype_var.get().strip()
        password = self.password_var.get().strip()

        if not ssid:
            messagebox.showerror("WiFi Error", "SSID is required.")
            return False

        if sectype != "OPEN" and not password:
            messagebox.showerror("WiFi Error", "Password is required for this security type.")
            return False

        self.current_pc_ip = self.get_pc_ip_for_csi()
        if not self.current_pc_ip:
            messagebox.showerror(
                "PC IP Error",
                "Could not detect the PC IP address for CSI receive.\n"
                "Make sure the PC is connected to the same network as the LaunchPad."
            )
            return False

        self.append_uart_text(f"\n[INFO] Detected PC IP for CSI receive: {self.current_pc_ip}\n")

        if self._wlan_currently_connected:
            # wlan_autostart already connected the device (saved profile).
            # Sending wlan_connect now would arrive in state 4 (connected,
            # owned by User 1) as a User 0 event 8 and trigger the CME
            # "UnExpected event" collision. Skip the command and go straight
            # to the post-connect flow.
            self.append_uart_text(
                "[INFO] Device already connected to AP (via wlan_autostart). "
                "Skipping wlan_connect.\n"
            )
        else:
            if sectype == "OPEN":
                connect_cmd = f'wlan_connect -s "{ssid}" -t {sectype}'
            else:
                connect_cmd = f'wlan_connect -s "{ssid}" -t {sectype} -p "{password}"'

            if not self.send_uart_command(connect_cmd, clear_entry=False):
                return False

        if not self.start_broadcast_packets():
            self.send_stop_device_sequence()
            return False

        self.status_var.set(
            f"Manual flow running: wlan_connect -> broadcast -> iperf -> "
            f"csi_enable {self.current_pc_ip} -> csi_get_results"
        )

        if self._wlan_currently_connected:
            # Already have an IP; skip waiting and go straight to iperf/csi.
            self.root.after(1000, lambda: self.send_post_connect_commands(on_complete))
        else:
            # Wait for "local interface IP is" on UART; 30 s hard fallback.
            self._awaiting_post_connect = True
            self._post_connect_cb = on_complete
            self._post_connect_timer = self.root.after(
                30000, self._post_connect_fallback
            )

        return True

    def send_post_connect_commands(self, on_complete):
        pc_ip = self.current_pc_ip or self.get_pc_ip_for_csi()

        if not pc_ip:
            messagebox.showerror(
                "PC IP Error",
                "Could not detect the PC IP address before sending csi_enable."
            )
            self.start_btn.config(state=tk.NORMAL)
            return

        self.current_pc_ip = pc_ip

        # csi_get_results is NOT included here. After csi_enable the device
        # prints "Ip address was not received!!" and then reconfirms with
        # "status_callback==UP, local interface IP is ...". csi_get_results
        # must only be sent AFTER that reconfirmation; otherwise the CSI
        # module internally calls sl_WlanConnect() (User 0, event 8) while
        # the connection manager (User 1) owns state 4, causing the CME
        # "UnExpected event" collision and disconnect reason 6.
        commands = [
            "iperf -s -u -p 5004",
            f"csi_enable {pc_ip}",
        ]

        self.append_uart_text(f"\n[INFO] Sending CSI target to LaunchPad: csi_enable {pc_ip}\n")

        self.send_command_sequence(
            commands,
            delay_ms=3500,
            index=0,
            on_complete=lambda: self._arm_csi_get_results(on_complete),
        )

    def send_command_sequence(self, commands, delay_ms=3500, index=0, on_complete=None):
        if index >= len(commands):
            if on_complete:
                on_complete()
            return

        if not self.send_uart_command(commands[index], clear_entry=False):
            self.start_btn.config(state=tk.NORMAL)
            return

        self.root.after(
            delay_ms,
            lambda: self.send_command_sequence(commands, delay_ms, index + 1, on_complete)
        )

    def send_stop_device_sequence(self):
        if not self.uart_connected:
            return

        self.send_uart_command("csi_stop", clear_entry=False)
        self.send_uart_command("iperf_stop -n 1", clear_entry=False)
        self.send_uart_command("reset", clear_entry=False)
        self.wlan_initialized = False
        self._wlan_ready = False
        self._wlan_currently_connected = False
        self._awaiting_post_connect = False
        self._post_connect_cb = None
        self._pending_csi_complete_cb = None
        for timer_attr in ("_post_connect_timer", "_csi_ready_fallback_timer"):
            t = getattr(self, timer_attr, None)
            if t:
                try:
                    self.root.after_cancel(t)
                except Exception:
                    pass
                setattr(self, timer_attr, None)
        self.wlan_status_var.set("WLAN: Not Ready ❌")

    def start_broadcast_packets(self):
        lp_ip = self.lp_ip_var.get().strip()

        if not lp_ip:
            lp_ip = DEFAULT_BROADCAST_IP

        return self.broadcast.start(lp_ip)

    def stop_broadcast_packets(self):
        self.broadcast.stop()

    def refresh_cameras(self):
        self.camera_status_var.set("Scanning cameras...")

        def _scan():
            try:
                cameras = list_available_cameras()
            except Exception as e:
                self.root.after(0, lambda: self.camera_status_var.set(f"Camera scan error: {e}"))
                return

            def _update():
                values = [str(i) for i in cameras]
                self.camera_combo["values"] = values

                if not self.recording:
                    if values:
                        current = self.camera_var.get()
                        if not current or current not in values:
                            self.camera_var.set(values[0])
                        try:
                            self._start_camera_preview(int(self.camera_var.get()))
                        except ValueError:
                            pass
                        self.camera_status_var.set(f"YOLO: found cameras {', '.join(values)}")
                    else:
                        self.camera_var.set("")
                        if self.camera_yolo is not None:
                            self.camera_yolo.stop()
                            self.camera_yolo = None
                        self.camera_status_var.set("YOLO: no cameras found")

            self.root.after(0, _update)

        threading.Thread(target=_scan, daemon=True).start()

    def on_camera_selected(self, event=None):
        if self.recording:
            return
        camera_text = self.camera_var.get().strip()
        if not camera_text:
            return
        try:
            camera_index = int(camera_text)
        except ValueError:
            return
        self._start_camera_preview(camera_index)

    def _start_camera_preview(self, camera_index):
        if self.camera_yolo is not None:
            if getattr(self.camera_yolo, "camera_index", None) == camera_index:
                return
        old_yolo = self.camera_yolo
        self.camera_yolo = None

        def _restart():
            if old_yolo is not None:
                old_yolo.stop()
                if old_yolo.thread and old_yolo.thread.is_alive():
                    old_yolo.thread.join(timeout=3.0)

            new_yolo = CameraYoloRecorder(
                camera_index=camera_index,
                frame_queue=self.camera_frame_q,
                model_path=YOLO_MODEL_PATH,
                conf_threshold=YOLO_CONF_THRESHOLD,
                frame_interval_sec=YOLO_FRAME_INTERVAL_SEC,
                view_width=CAMERA_VIEW_WIDTH,
                view_height=CAMERA_VIEW_HEIGHT,
                on_status=lambda text: self.root.after(
                    0, lambda t=text: self.camera_status_var.set(t)
                ),
                on_error=lambda text: self.root.after(
                    0, lambda t=text: messagebox.showerror("YOLO Error", t)
                ),
                on_detection=(
                    (lambda t, v: self.root.after(
                        0, lambda _t=t, _v=v: self._on_gt_yolo_detection(_t, _v)
                    ))
                    if self.gt_mode else None
                ),
            )
            new_yolo.start()
            self.root.after(0, lambda: self._on_camera_preview_started(new_yolo))

        threading.Thread(target=_restart, daemon=True).start()

    def _on_camera_preview_started(self, new_yolo):
        self.camera_yolo = new_yolo
        self.update_camera_loop()

    def update_camera_loop(self):
        if getattr(self, "is_closing", False):
            return

        if self.camera_yolo is None:
            return

        try:
            latest_image = None

            while True:
                try:
                    latest_image = self.camera_frame_q.get_nowait()
                except queue.Empty:
                    break

            if latest_image is not None:
                img_w, img_h = latest_image.size
                if img_w > 0 and img_h > 0:
                    new_ratio = img_h / img_w
                    if abs(new_ratio - getattr(self, "_camera_native_ratio", -1)) > 0.01:
                        self._camera_native_ratio = new_ratio
                        if hasattr(self, "_resize_camera_canvas"):
                            self._resize_camera_canvas()

                cw = self.camera_canvas.winfo_width()
                ch = self.camera_canvas.winfo_height()
                if cw < 2 or ch < 2:
                    cw, ch = CAMERA_VIEW_WIDTH, CAMERA_VIEW_HEIGHT

                inner_w = max(1, cw - 2 * CAMERA_PAD)
                inner_h = max(1, ch - 2 * CAMERA_PAD)
                scale = min(inner_w / img_w, inner_h / img_h)
                draw_w = max(1, int(img_w * scale))
                draw_h = max(1, int(img_h * scale))

                scaled = latest_image.resize((draw_w, draw_h), Image.LANCZOS)
                self.camera_photo = ImageTk.PhotoImage(scaled)

                self.camera_canvas.delete("all")
                self.camera_canvas.create_image(
                    cw // 2,
                    ch // 2,
                    image=self.camera_photo,
                    anchor="center"
                )

        except Exception as e:
            try:
                self.camera_status_var.set(f"Camera display error: {e}")
            except Exception:
                pass

        try:
            self.camera_after_id = self.root.after(30, self.update_camera_loop)
        except Exception:
            pass

    def _stop_camera_csv(self):
        if self.camera_yolo is not None:
            self.camera_yolo.stop_csv_recording()
        self.camera_csv_var.set("Camera CSV: stopped")
        if hasattr(self, "camera_combo"):
            self.camera_combo.config(state="readonly")

    def stop_camera_yolo_recording(self):
        if self.camera_yolo:
            self.camera_yolo.stop()
            self.camera_yolo = None
        self.camera_photo = None
        self.camera_canvas.delete("all")
        cw = self.camera_canvas.winfo_width() or CAMERA_VIEW_WIDTH
        ch = self.camera_canvas.winfo_height() or CAMERA_VIEW_HEIGHT
        self.camera_canvas.create_text(
            cw // 2,
            ch // 2,
            text="No Feed\nCamera not started",
            fill="gray",
            font=("Segoe UI", 14),
            justify="center",
            tags="idle_msg"
        )

    def start_recording(self):
        values = self.validate_inputs()
        if values is None:
            return

        if self.recording:
            return

        if not self.uart_connected:
            messagebox.showerror("UART Error", "You must connect UART before starting recording.")
            return

        if not self.wlan_initialized:
            messagebox.showerror(
                "WLAN Error",
                "WLAN was not initialized. Connect UART first so wlan_autostart can run."
            )
            return

        if self.schedule_enabled_var.get():
            try:
                hour = int(self.schedule_hour_var.get())
                minute = int(self.schedule_minute_var.get())
            except ValueError:
                messagebox.showerror("Time Error", "Invalid scheduled time.")
                return

            now = datetime.now()
            target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            delay_sec = (target - now).total_seconds()

            if delay_sec <= 0:
                answer = messagebox.askyesno(
                    "Time Already Passed",
                    "The scheduled time has already passed today.\n"
                    "Do you want to schedule for tomorrow?"
                )
                if not answer:
                    return
                from datetime import timedelta
                target = target + timedelta(days=1)

            self.pending_recording_values = values
            self._scheduled_target_time = target
            self.start_btn.config(state=tk.DISABLED)
            self.cancel_schedule_btn.config(state=tk.NORMAL)
            self._tick_scheduled_start()
            return

        self.pending_recording_values = values
        self.start_btn.config(state=tk.DISABLED)
        self.status_var.set("Starting manual command flow...")

        ok = self.send_start_device_sequence(self.begin_recording_after_device_ready)

        if not ok:
            self.start_btn.config(state=tk.NORMAL)
            self.pending_recording_values = None

    def _tick_scheduled_start(self):
        if getattr(self, "is_closing", False):
            return

        now = datetime.now()
        remaining = (self._scheduled_target_time - now).total_seconds()

        if remaining <= 0:
            self._scheduled_start_after_id = None
            self.cancel_schedule_btn.config(state=tk.DISABLED)
            self.status_var.set("Scheduled time reached. Starting recording...")
            ok = self.send_start_device_sequence(self.begin_recording_after_device_ready)
            if not ok:
                self.start_btn.config(state=tk.NORMAL)
                self.pending_recording_values = None
            return

        total_sec = int(remaining)
        hours = total_sec // 3600
        minutes = (total_sec % 3600) // 60
        seconds = total_sec % 60
        self.status_var.set(
            f"Time until recording start: {hours}:{minutes:02d}:{seconds:02d}"
        )

        self._scheduled_start_after_id = self.root.after(1000, self._tick_scheduled_start)

    def _cancel_scheduled_start(self):
        if self._scheduled_start_after_id:
            try:
                self.root.after_cancel(self._scheduled_start_after_id)
            except Exception:
                pass
            self._scheduled_start_after_id = None
        self._scheduled_target_time = None
        self.pending_recording_values = None
        self.start_btn.config(state=tk.NORMAL)
        self.cancel_schedule_btn.config(state=tk.DISABLED)
        self.status_var.set("Schedule cancelled.")

    def begin_recording_after_device_ready(self):
        values = self.pending_recording_values
        self.pending_recording_values = None

        if values is None:
            self.start_btn.config(state=tk.NORMAL)
            return

        name, lp_id, env, cls, duration_sec, lp_ip = values

        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H%M")
        timestamp_str = f"{date_str}_{time_str}"

        base_folder = SAVE_ROOT / env / date_str / cls
        base_folder.mkdir(parents=True, exist_ok=True)

        filename_base = f"{name}_{lp_id}_{cls}_{timestamp_str}"
        self.csv_file = base_folder / f"{filename_base}.csv"
        self.json_file = base_folder / f"{filename_base}.json"

        with open(self.csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            header = ["packet_no", "timestamp"] + [f"sub_{i}" for i in VALID_INDICES]
            writer.writerow(header)

        self.stop_event.clear()

        while True:
            try:
                self.sample_q.get_nowait()
            except queue.Empty:
                break

        while True:
            try:
                self.camera_frame_q.get_nowait()
            except queue.Empty:
                break

        self.heat_mat[:] = np.nan
        self.im.set_data(self.heat_mat)

        self.gui_state = {
            "total": 0,
            "write_idx": 0,
            "filled": 0,
            "last_col": None,
        }

        self.canvas.draw_idle()

        self.start_record_time = time.time()
        self.record_duration_sec = duration_sec

        self.stats = {
            "saved": 0,
            "rx_count": 0,
            "rx_last_t": time.time(),
            "last_ts": 0,
            "start_t": time.time(),
            "skip_end_t": time.time() + SKIP_SECONDS,
            "rate": 0.0,
            "date": date_str,
            "class": cls,
            "name": name,
            "lp_id": lp_id,
            "environment": env,
            "ssid": self.ssid_var.get().strip(),
            "sectype": self.sectype_var.get().strip(),
            "launchpad_ip": lp_ip,
            "pc_ip_for_csi": self.current_pc_ip,
        }

        self.cancel_recording_requested = False
        self.delete_recording_on_finish = False
        self.close_after_recording_finish = False

        self.recording = True
        if self.gt_mode:
            self.gt_yolo_times.clear()
            self.gt_yolo_values.clear()
            self.gt_chip_times.clear()
            self.gt_chip_values.clear()
            if hasattr(self, "gt_idle_text"):
                self.gt_idle_text.set_visible(False)
            if hasattr(self, "gt_canvas"):
                self.gt_canvas.draw_idle()
        self.remember_current_recording_fields()
        self.stop_btn.config(state=tk.NORMAL)

        if hasattr(self, "cancel_btn"):
            self.cancel_btn.config(state=tk.NORMAL)

        self.status_var.set(f"Recording... Saving to: {self.csv_file}")
        self.update_status_loop()

        yolo_off = self.yolo_off_var.get()
        if yolo_off:
            self.camera_csv_file = None
            self.camera_csv_var.set("Camera CSV: disabled (YOLO off)")
        else:
            self.camera_csv_file = self.csv_file.with_name(self.csv_file.stem + "_camera_yolo.csv")
            self.camera_csv_var.set(f"Camera CSV: {self.camera_csv_file.name}")
            if self.camera_yolo is not None:
                self.camera_yolo.start_csv_recording(self.camera_csv_file)
            else:
                self.camera_status_var.set("YOLO: no camera running, no YOLO CSV")
        if hasattr(self, "camera_combo"):
            self.camera_combo.config(state="disabled")

        self.receiver = CSIReceiver(
            csv_file=self.csv_file,
            sample_q=self.sample_q,
            stop_event=self.stop_event,
            stats=self.stats,
            start_record_time=self.start_record_time,
            record_duration_sec=self.record_duration_sec,
            on_error=lambda msg: self.root.after(
                0,
                lambda m=msg: messagebox.showerror("Recording error", m)
            ),
            on_finish=lambda: self.root.after(0, self.finish_recording),
        )

        self.worker_thread = self.receiver.start()

    def stop_recording(self):
        if self.recording:
            self.cancel_recording_requested = False
            self.delete_recording_on_finish = False
            self.close_after_recording_finish = False

            self.stop_event.set()
            self.send_stop_device_sequence()
            self.stop_broadcast_packets()
            self._stop_camera_csv()
            self.status_var.set("Stopping recording and saving partial recording...")

    def cancel_recording(self):
        if not self.recording:
            return

        confirm = messagebox.askyesno(
            "Cancel Recording",
            "Cancel this recording and delete the files created so far?"
        )

        if not confirm:
            return

        self.cancel_recording_requested = True
        self.delete_recording_on_finish = True
        self.close_after_recording_finish = False

        self.stop_event.set()
        self.send_stop_device_sequence()
        self.stop_broadcast_packets()
        self._stop_camera_csv()
        self.status_var.set("Cancelling recording and deleting files...")

    def delete_current_recording_files(self):
        files_to_delete = [
            self.csv_file,
            self.json_file,
            self.camera_csv_file,
        ]

        deleted_files = []

        for file_path in files_to_delete:
            if file_path:
                try:
                    if file_path.exists():
                        file_path.unlink()
                        deleted_files.append(str(file_path))
                except Exception as e:
                    self.append_uart_text(
                        f"\n[WARN] Could not delete file {file_path}: {e}\n"
                    )

        return deleted_files

    def update_heatmap_loop(self):
        if getattr(self, "is_closing", False):
            return

        updated = False
        drained = 0
        write_idx = self.gui_state["write_idx"]

        while drained < DRAIN_PER_TICK:
            try:
                col_list = self.sample_q.get_nowait()
            except queue.Empty:
                break

            col = np.asarray(col_list, dtype=np.float32)
            col[col < 1e-6] = 1e-6

            if HEATMAP_USE_DB:
                col = 20.0 * np.log10(col)

            self.heat_mat[:, write_idx] = col
            self.gui_state["last_col"] = col

            write_idx = (write_idx + 1) % HEATMAP_WIDTH

            self.gui_state["total"] += 1
            self.gui_state["filled"] = min(self.gui_state["filled"] + 1, HEATMAP_WIDTH)

            updated = True
            drained += 1

        self.gui_state["write_idx"] = write_idx

        if updated:
            wi = self.gui_state["write_idx"]
            order = np.r_[wi:HEATMAP_WIDTH, 0:wi]
            self.im.set_data(self.heat_mat[:, order])

            self.ax.set_xlabel(
                f"Packet index (rolling) | total: {self.gui_state['total']} | saved: {self.stats['saved']}"
            )

            self.canvas.draw_idle()

        try:
            self.heatmap_after_id = self.root.after(
                max(1, int(1000 / UI_FPS)),
                self.update_heatmap_loop
            )
        except Exception:
            pass

    def update_status_loop(self):
        if getattr(self, "is_closing", False):
            return

        if not self.recording:
            # Stop rescheduling; begin_recording_after_device_ready restarts this loop.
            return

        elapsed = time.time() - self.stats["start_t"]

        if self.record_duration_sec is not None:
            remaining = max(0, self.record_duration_sec - elapsed)
            remaining_min = remaining / 60
            duration_msg = f" | remaining: {remaining_min:.1f} min"
            self.progress_var.set(min(100.0, elapsed / self.record_duration_sec * 100.0))
        else:
            duration_msg = ""
            self.progress_var.set(0.0)

        self.status_var.set(
            f"Recording | saved: {self.stats['saved']} / {PACKETS_TO_SAVE} "
            f"| RX rate: {self.stats['rate']:.2f} pkt/s"
            f"{duration_msg} | file: {self.csv_file.name}"
        )

        try:
            self.status_after_id = self.root.after(500, self.update_status_loop)
        except Exception:
            pass

    def _on_gt_yolo_detection(self, t_sec, value):
        if not self.recording:
            return
        self.gt_yolo_times.append(t_sec)
        self.gt_yolo_values.append(value)

    def _reset_gt_graph(self):
        if hasattr(self, "gt_idle_text"):
            self.gt_idle_text.set_visible(True)
        if hasattr(self, "gt_yolo_line"):
            self.gt_yolo_line.set_xdata([])
            self.gt_yolo_line.set_ydata([])
        if hasattr(self, "gt_chip_line"):
            self.gt_chip_line.set_xdata([])
            self.gt_chip_line.set_ydata([])
        if hasattr(self, "gt_ax"):
            self.gt_ax.set_xlim(0, 20)
        if hasattr(self, "gt_canvas"):
            self.gt_canvas.draw_idle()

    def update_gt_graph_loop(self):
        if getattr(self, "is_closing", False):
            return
        if not self.gt_mode:
            return

        if self.recording and self.start_record_time is not None:
            t_now = time.time() - self.start_record_time
            t_min = max(0.0, t_now - 20.0)

            self.gt_ax.set_xlim(t_min, t_min + 20.0)

            if self.gt_yolo_times:
                yt = np.array(self.gt_yolo_times)
                yv = np.array(self.gt_yolo_values, dtype=float)
                mask = yt >= t_min
                self.gt_yolo_line.set_xdata(yt[mask])
                self.gt_yolo_line.set_ydata(yv[mask])
            else:
                self.gt_yolo_line.set_xdata([])
                self.gt_yolo_line.set_ydata([])

            if self.gt_chip_times:
                ct = np.array(self.gt_chip_times)
                cv = np.array(self.gt_chip_values, dtype=float)
                mask = ct >= t_min
                self.gt_chip_line.set_xdata(ct[mask])
                self.gt_chip_line.set_ydata(cv[mask])
            else:
                self.gt_chip_line.set_xdata([])
                self.gt_chip_line.set_ydata([])

            self.gt_canvas.draw_idle()

        try:
            self.gt_after_id = self.root.after(500, self.update_gt_graph_loop)
        except Exception:
            pass

    def finish_recording(self):
        if not self.recording:
            return

        self._stop_camera_csv()
        self.send_stop_device_sequence()
        self.stop_broadcast_packets()

        self.recording = False
        if self.gt_mode:
            self._reset_gt_graph()
        self.progress_var.set(0.0)
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)

        if hasattr(self, "cancel_btn"):
            self.cancel_btn.config(state=tk.DISABLED)

        if self.delete_recording_on_finish:
            self.delete_current_recording_files()

            self.status_var.set("Recording cancelled. Files deleted.")

            self.cancel_recording_requested = False
            self.delete_recording_on_finish = False

            if self.close_after_recording_finish:
                self.close_after_recording_finish = False
                self.root.after(300, self.destroy_gui)
                return

            messagebox.showinfo(
                "Recording cancelled",
                "Recording was cancelled and files were deleted."
            )
            return

        duration = time.time() - self.stats["start_t"]

        metadata = {
            "filename": self.csv_file.name,
            "environment": self.stats["environment"],
            "date": self.stats["date"],
            "class": self.stats["class"],
            "name": self.stats["name"],
            "lp_id": self.stats["lp_id"],
            "packets_saved": self.stats["saved"],
            "subcarriers_saved": len(VALID_INDICES),
            "duration_seconds": round(duration, 2),
            "duration_minutes": round(duration / 60, 2),
            "requested_duration_minutes": (
                round(self.record_duration_sec / 60, 2)
                if self.record_duration_sec is not None else None
            ),
            "save_root": str(SAVE_ROOT),
            "uart_connected": self.uart_connected,
            "uart_port": self.com_var.get().strip() if self.uart_connected else None,
            "wlan_initialized": self.wlan_initialized,
            "ssid": self.stats.get("ssid"),
            "sectype": self.stats.get("sectype"),
            "launchpad_ip": self.stats.get("launchpad_ip"),
            "pc_ip_for_csi": self.stats.get("pc_ip_for_csi"),
            "yolo_disabled": self.yolo_off_var.get(),
            "camera_yolo_csv": str(self.camera_csv_file) if self.camera_csv_file else None,
            "yolo_model": YOLO_MODEL_PATH,
            "yolo_conf_threshold": YOLO_CONF_THRESHOLD,
            "yolo_frame_interval_sec": YOLO_FRAME_INTERVAL_SEC,
            "camera_index": self.camera_var.get().strip() if hasattr(self, "camera_var") else None,
            "notes": self.notes_text.get("1.0", tk.END).strip() if hasattr(self, "notes_text") else "",
            "room_state_photo": self.room_state_var.get().strip() if hasattr(self, "room_state_var") else "",
            "out_room_presence_photo": self.out_room_presence_var.get().strip() if hasattr(self, "out_room_presence_var") else "",
        }

        if self.gt_mode:
            metadata["gt_comparison_json"] = str(
                self.csv_file.with_name(self.csv_file.stem + "_gt_comparison.json")
            )

        with open(self.json_file, "w") as jf:
            json.dump(metadata, jf, indent=4)

        if self.gt_mode:
            gt_path = self.csv_file.with_name(self.csv_file.stem + "_gt_comparison.json")
            gt_data = {
                "recording_start_time": self.start_record_time,
                "skip_seconds": SKIP_SECONDS,
                "yolo": [
                    {"t": t, "value": v}
                    for t, v in zip(self.gt_yolo_times, self.gt_yolo_values)
                ],
                "chip": [
                    {"t": t, "value": v}
                    for t, v in zip(self.gt_chip_times, self.gt_chip_values)
                ],
            }
            with open(gt_path, "w") as f:
                json.dump(gt_data, f, indent=2)

        self.status_var.set(
            f"Done | saved: {self.stats['saved']} packets | CSV: {self.csv_file}"
        )

        if self.close_after_recording_finish:
            self.close_after_recording_finish = False
            self.root.after(300, self.destroy_gui)
            return

        messagebox.showinfo(
            "Recording finished",
            f"CSV saved:\n{self.csv_file}\n\nMetadata saved:\n{self.json_file}"
        )

    def destroy_gui(self):
        if self.camera_yolo is not None:
            self.camera_yolo.stop()
            self.camera_yolo = None

        if self.uart_connected:
            self.disconnect_uart()

        for after_id in [
            getattr(self, "camera_after_id", None),
            getattr(self, "heatmap_after_id", None),
            getattr(self, "status_after_id", None),
            getattr(self, "gt_after_id", None),
            getattr(self, "_autostart_ready_timer", None),
            getattr(self, "_post_connect_timer", None),
            getattr(self, "_csi_ready_fallback_timer", None),
            getattr(self, "_scheduled_start_after_id", None),
        ]:
            if after_id:
                try:
                    self.root.after_cancel(after_id)
                except Exception:
                    pass

        self.root.destroy()

    def on_close(self):
        self.is_closing = True
        if hasattr(self, "_save_layout"):
            self._save_layout()

        if self._scheduled_start_after_id:
            try:
                self.root.after_cancel(self._scheduled_start_after_id)
            except Exception:
                pass
            self._scheduled_start_after_id = None

        if self.recording:
            choice = messagebox.askyesnocancel(
                "Exit",
                "Recording is active.\n\n"
                "Yes = stop and save the recording\n"
                "No = cancel and delete the recording\n"
                "Cancel = keep recording"
            )

            if choice is None:
                self.is_closing = False
                return

            self.close_after_recording_finish = True

            if choice is True:
                self.cancel_recording_requested = False
                self.delete_recording_on_finish = False
                self.status_var.set("Stopping recording and saving before exit...")
            else:
                self.cancel_recording_requested = True
                self.delete_recording_on_finish = True
                self.status_var.set("Cancelling recording and deleting before exit...")

            self.stop_event.set()
            self.send_stop_device_sequence()
            self.stop_broadcast_packets()
            self._stop_camera_csv()

            return

        if self.uart_connected:
            self.send_stop_device_sequence()

        self.root.after(300, self.destroy_gui)