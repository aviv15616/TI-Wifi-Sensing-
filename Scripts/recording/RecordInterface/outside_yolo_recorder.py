"""
Standalone outside-YOLO recorder.

Opens a resizable GUI showing the camera feed with YOLO person detection.
Start / Stop buttons control CSV recording, saved under outsideYolo/.
"""

import csv
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

import cv2
from ultralytics import YOLO

try:
    cv2.setLogLevel(0)
except Exception:
    pass

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
YOLO_MODEL_PATH = "yolo11n.pt"
YOLO_CONF_THRESHOLD = 0.5
FRAME_INTERVAL_SEC = 0.05          # ~20 fps target
OUTPUT_DIR = Path(__file__).resolve().parent / "outsideYolo"
SKIP_SECONDS = 3                   # warmup before CSV rows are written


# ---------------------------------------------------------------------------
# Camera helpers
# ---------------------------------------------------------------------------
def list_cameras(max_index=6):
    found = []
    for idx in range(max_index):
        for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY):
            cap = cv2.VideoCapture(idx, backend)
            if cap and cap.isOpened():
                ret, frame = cap.read()
                cap.release()
                if ret and frame is not None:
                    found.append(idx)
                    break
            elif cap:
                cap.release()
    return found


def open_camera(index):
    for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY):
        cap = cv2.VideoCapture(index, backend)
        if cap and cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                return cap
        if cap:
            cap.release()
    return None


# ---------------------------------------------------------------------------
# Camera + YOLO worker thread
# ---------------------------------------------------------------------------
class YoloWorker:
    def __init__(self, camera_index, frame_q, status_cb, error_cb):
        self.camera_index = camera_index
        self.frame_q = frame_q
        self.status_cb = status_cb
        self.error_cb = error_cb

        self._stop = threading.Event()
        self._thread = None

        self._csv_lock = threading.Lock()
        self._csv_path = None        # None = not recording
        self._rec_start = None

    # -- public control --
    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()

    def start_recording(self, csv_path):
        with self._csv_lock:
            self._csv_path = Path(csv_path)
            self._rec_start = time.time()

    def stop_recording(self):
        with self._csv_lock:
            self._csv_path = None
            self._rec_start = None

    # -- worker --
    def _run(self):
        csv_file = None
        writer = None
        active_path = None

        try:
            self.status_cb("Loading YOLO model…")
            model = YOLO(YOLO_MODEL_PATH)

            cap = open_camera(self.camera_index)
            if cap is None:
                self.error_cb(f"Could not open camera {self.camera_index}.")
                return

            self.status_cb(f"Camera {self.camera_index} ready.")

            while not self._stop.is_set():
                loop_start = time.time()

                with self._csv_lock:
                    desired = self._csv_path
                    rec_start = self._rec_start

                # Handle CSV file transitions
                if desired != active_path:
                    if csv_file is not None:
                        csv_file.close()
                        csv_file = None
                        writer = None
                    active_path = desired
                    if desired is not None:
                        try:
                            desired.parent.mkdir(parents=True, exist_ok=True)
                            csv_file = open(desired, "w", newline="", encoding="utf-8")
                            writer = csv.writer(csv_file)
                            writer.writerow([
                                "timestamp_unix",
                                "timestamp_readable",
                                "second_from_start",
                                "person_detected",
                                "num_persons",
                                "max_confidence",
                                "label",
                            ])
                            csv_file.flush()
                            self.status_cb(f"Recording → {desired.name}")
                        except Exception as e:
                            self.error_cb(f"CSV error: {e}")
                            csv_file = None
                            writer = None
                            active_path = None

                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.05)
                    continue

                now = time.time()
                result = model(frame, verbose=False)[0]

                person_detected = 0
                num_persons = 0
                max_conf = 0.0

                if result.boxes is not None:
                    for box in result.boxes:
                        if int(box.cls[0]) == 0 and float(box.conf[0]) >= YOLO_CONF_THRESHOLD:
                            conf = float(box.conf[0])
                            person_detected = 1
                            num_persons += 1
                            max_conf = max(max_conf, conf)

                            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(
                                frame,
                                f"person {conf:.2f}",
                                (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (0, 255, 0), 2,
                            )

                label = "presence" if person_detected else "no_presence"

                if writer is not None and rec_start is not None:
                    t_sec = now - rec_start
                    if t_sec >= SKIP_SECONDS:
                        writer.writerow([
                            now,
                            datetime.fromtimestamp(now).isoformat(),
                            round(t_sec, 3),
                            person_detected,
                            num_persons,
                            round(max_conf, 3),
                            label,
                        ])
                        csv_file.flush()

                # Push annotated frame
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                try:
                    self.frame_q.get_nowait()
                except Exception:
                    pass
                try:
                    self.frame_q.put_nowait(pil_img)
                except Exception:
                    pass

                # Status line
                if rec_start is not None:
                    t_sec = now - rec_start
                    if t_sec < SKIP_SECONDS:
                        status = f"Warmup {SKIP_SECONDS - t_sec:.1f}s | {label} | persons={num_persons} | conf={max_conf:.2f}"
                    else:
                        status = f"REC {t_sec:.1f}s | {label} | persons={num_persons} | conf={max_conf:.2f}"
                else:
                    status = f"Preview | {label} | persons={num_persons} | conf={max_conf:.2f}"
                self.status_cb(status)

                elapsed = time.time() - loop_start
                sleep_t = FRAME_INTERVAL_SEC - elapsed
                if sleep_t > 0:
                    time.sleep(sleep_t)

        except Exception as e:
            self.error_cb(f"Worker error: {e}")
        finally:
            if csv_file:
                csv_file.close()
            try:
                cap.release()
            except Exception:
                pass
            self.status_cb("Camera stopped.")


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Outside YOLO Recorder")
        self.resizable(True, True)

        self._frame_q = queue.Queue(maxsize=1)
        self._worker = None
        self._recording = False
        self._photo = None

        self._build_ui()
        self._poll_frames()

        # Scan cameras on startup and launch with the first found
        self.after(100, self._scan_and_start)

    # -- UI --
    def _build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        # Camera canvas — fills the window and scales with it
        self._canvas = tk.Canvas(self, bg="black", highlightthickness=0)
        self._canvas.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

        # Bottom bar
        bar = ttk.Frame(self)
        bar.grid(row=1, column=0, sticky="ew", padx=6, pady=(0, 6))
        bar.columnconfigure(4, weight=1)

        self._btn_start = ttk.Button(bar, text="Start Recording", command=self._start_rec)
        self._btn_start.grid(row=0, column=0, padx=(0, 4))

        self._btn_stop = ttk.Button(bar, text="Stop Recording", command=self._stop_rec, state="disabled")
        self._btn_stop.grid(row=0, column=1, padx=(0, 12))

        ttk.Label(bar, text="Camera:").grid(row=0, column=2, padx=(0, 2))

        self._camera_var = tk.StringVar(value="scanning…")
        self._camera_combo = ttk.Combobox(
            bar, textvariable=self._camera_var, state="disabled", width=6
        )
        self._camera_combo.grid(row=0, column=3, padx=(0, 2))
        self._camera_combo.bind("<<ComboboxSelected>>", self._on_camera_selected)

        self._btn_scan = ttk.Button(bar, text="Scan", command=self._scan_and_start, width=5)
        self._btn_scan.grid(row=0, column=4, padx=(0, 10))

        self._status_var = tk.StringVar(value="Scanning cameras…")
        ttk.Label(bar, textvariable=self._status_var, anchor="w").grid(row=0, column=5, sticky="ew")
        bar.columnconfigure(5, weight=1)

    # -- camera scan / switch --
    def _scan_and_start(self):
        self._btn_scan.config(state="disabled")
        self._on_status("Scanning cameras…")
        threading.Thread(target=self._do_scan, daemon=True).start()

    def _do_scan(self):
        indices = list_cameras()
        self.after(0, lambda: self._apply_scan(indices))

    def _apply_scan(self, indices):
        self._btn_scan.config(state="normal")
        if not indices:
            self._camera_combo.config(values=[], state="disabled")
            self._camera_var.set("none")
            self._on_error("No cameras found.")
            return

        values = [str(i) for i in indices]
        self._camera_combo.config(values=values, state="readonly")

        current = self._camera_var.get()
        if current not in values:
            self._camera_var.set(values[0])

        self._launch_worker(int(self._camera_var.get()))

    def _on_camera_selected(self, _event=None):
        if self._camera_var.get() in ("scanning…", "none", ""):
            return
        idx = int(self._camera_var.get())
        if self._worker and getattr(self._worker, "camera_index", None) == idx:
            return
        self._launch_worker(idx)

    def _launch_worker(self, camera_index):
        if self._recording:
            self._stop_rec()
        if self._worker is not None:
            self._worker.stop()
        # drain stale frames
        while not self._frame_q.empty():
            try:
                self._frame_q.get_nowait()
            except Exception:
                break
        self._worker = YoloWorker(
            camera_index,
            self._frame_q,
            status_cb=self._on_status,
            error_cb=self._on_error,
        )
        self._worker.start()

    # -- recording --
    def _start_rec(self):
        if self._recording or self._worker is None:
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = OUTPUT_DIR / f"outside_yolo_{ts}.csv"
        self._worker.start_recording(csv_path)
        self._recording = True
        self._btn_start.config(state="disabled")
        self._btn_stop.config(state="normal")
        self._camera_combo.config(state="disabled")
        self._btn_scan.config(state="disabled")

    def _stop_rec(self):
        if not self._recording:
            return
        if self._worker:
            self._worker.stop_recording()
        self._recording = False
        self._btn_start.config(state="normal")
        self._btn_stop.config(state="disabled")
        self._camera_combo.config(state="readonly")
        self._btn_scan.config(state="normal")
        self._on_status("Recording stopped.")

    # -- frame display --
    def _poll_frames(self):
        try:
            img = self._frame_q.get_nowait()
            self._draw_frame(img)
        except queue.Empty:
            pass
        self.after(40, self._poll_frames)   # ~25 fps GUI refresh

    def _draw_frame(self, pil_img: Image.Image):
        cw = self._canvas.winfo_width()
        ch = self._canvas.winfo_height()
        if cw < 2 or ch < 2:
            return
        pil_img.thumbnail((cw, ch), Image.LANCZOS)
        self._photo = ImageTk.PhotoImage(pil_img)
        self._canvas.delete("all")
        self._canvas.create_image(cw // 2, ch // 2, anchor="center", image=self._photo)

    # -- callbacks (called from worker thread → schedule on main thread) --
    def _on_status(self, text):
        self.after(0, lambda: self._status_var.set(text))

    def _on_error(self, text):
        self.after(0, lambda: self._status_var.set(f"ERROR: {text}"))

    # -- cleanup --
    def destroy(self):
        if self._worker:
            self._worker.stop()
        super().destroy()


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app = App()
    app.geometry("900x600")
    app.mainloop()
