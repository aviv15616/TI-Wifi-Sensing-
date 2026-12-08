"""
camera_yolo.py — webcam capture + YOLO person detection, run alongside a CSI
recording to produce ground-truth presence labels.

open_camera()/list_available_cameras(): probe local webcams across a few
OpenCV backends. CameraYoloRecorder: grabs frames on its own thread, runs
YOLO person detection at YOLO_FRAME_INTERVAL_SEC, and writes a
<recording>_camera_yolo.csv (second_from_recording_start, person_detected,
max_confidence) alongside the CSI CSV — this is what preprocessing.py later
reads to label each CSI window.

Instantiated by gui.py — not run directly.
"""
import csv
import time
import threading
from datetime import datetime
from pathlib import Path
from config import SKIP_SECONDS

import cv2

try:
    cv2.setLogLevel(0)
except Exception:
    pass

from PIL import Image
from ultralytics import YOLO


CAMERA_BACKENDS = [
    ("MSMF", cv2.CAP_MSMF),
    ("DSHOW", cv2.CAP_DSHOW),
    ("ANY", cv2.CAP_ANY),
]


def open_camera(index):
    for backend_name, backend in CAMERA_BACKENDS:
        cap = cv2.VideoCapture(index, backend)

        if cap is not None and cap.isOpened():
            ret, frame = cap.read()

            if ret and frame is not None:
                return cap, backend_name

        if cap is not None:
            cap.release()

    return None, None


def list_available_cameras(max_index=5):
    available = []

    for index in range(max_index):
        cap, backend_name = open_camera(index)

        if cap is not None:
            available.append(index)
            cap.release()

    return available


class CameraYoloRecorder:
    def __init__(
        self,
        camera_index,
        frame_queue,
        model_path,
        conf_threshold,
        frame_interval_sec,
        view_width,
        view_height,
        on_status=None,
        on_error=None,
        on_detection=None,
    ):
        self.camera_index = camera_index
        self.frame_queue = frame_queue
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.frame_interval_sec = frame_interval_sec
        self.view_width = view_width
        self.view_height = view_height

        self.on_status = on_status or (lambda text: None)
        self.on_error = on_error or (lambda text: None)
        self.on_detection = on_detection

        self.stop_event = threading.Event()
        self.thread = None

        self.model = None
        self.cap = None
        self.backend_name = None

        self._csv_lock = threading.Lock()
        self._output_csv = None
        self._recording_start_time = None

    def start(self):
        if self.thread and self.thread.is_alive():
            return

        self.stop_event.clear()

        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()

    def start_csv_recording(self, output_csv):
        with self._csv_lock:
            self._output_csv = Path(output_csv)
            self._recording_start_time = time.time()

    def stop_csv_recording(self):
        with self._csv_lock:
            self._output_csv = None
            self._recording_start_time = None

    def _worker(self):
        csv_file = None
        writer = None
        active_csv_path = None

        try:
            self.on_status("Loading YOLO model...")
            self.model = YOLO(self.model_path)

            self.cap, self.backend_name = open_camera(self.camera_index)
            if self.cap is None:
                self.on_error(f"Could not open camera index {self.camera_index}")
                return

            self.on_status(f"Camera {self.camera_index} ready via {self.backend_name}")

            while not self.stop_event.is_set():
                loop_start = time.time()

                with self._csv_lock:
                    desired_csv = self._output_csv
                    rec_start = self._recording_start_time

                if desired_csv != active_csv_path:
                    if csv_file is not None:
                        try:
                            csv_file.close()
                        except Exception:
                            pass
                        csv_file = None
                        writer = None

                    active_csv_path = desired_csv

                    if desired_csv is not None:
                        try:
                            desired_csv.parent.mkdir(parents=True, exist_ok=True)
                            csv_file = open(desired_csv, "w", newline="", encoding="utf-8")
                            writer = csv.writer(csv_file)
                            writer.writerow([
                                "timestamp_unix",
                                "timestamp_readable",
                                "second_from_recording_start",
                                "person_detected",
                                "max_confidence",
                                "num_persons",
                                "label"
                            ])
                            csv_file.flush()
                            self.on_status(f"Camera CSV created: {desired_csv.name}")
                        except Exception as e:
                            self.on_error(f"Could not open camera CSV: {e}")
                            csv_file = None
                            writer = None
                            active_csv_path = None

                ret, frame = self.cap.read()
                if not ret or frame is None:
                    self.on_status("Camera frame read failed")
                    time.sleep(0.05)
                    continue

                now = time.time()

                result = self.model(frame, verbose=False)[0]

                person_detected = 0
                max_confidence = 0.0
                num_persons = 0

                if result.boxes is not None:
                    for box in result.boxes:
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])

                        if cls_id == 0 and conf >= self.conf_threshold:
                            person_detected = 1
                            num_persons += 1
                            max_confidence = max(max_confidence, conf)

                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(
                                frame,
                                f"person {conf:.2f}",
                                (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 255, 0),
                                2
                            )

                label = "presence" if person_detected else "no_presence"

                if writer is not None and rec_start is not None:
                    second_from_rec = now - rec_start
                    if second_from_rec >= SKIP_SECONDS:
                        writer.writerow([
                            now,
                            datetime.fromtimestamp(now).isoformat(),
                            round(second_from_rec, 3),
                            person_detected,
                            round(max_confidence, 3),
                            num_persons,
                            label
                        ])
                        csv_file.flush()
                        if self.on_detection is not None:
                            try:
                                self.on_detection(round(second_from_rec, 3), person_detected)
                            except Exception:
                                pass

                if rec_start is not None:
                    second_from_rec = now - rec_start
                    if second_from_rec < SKIP_SECONDS:
                        remaining = SKIP_SECONDS - second_from_rec
                        status = (
                            f"YOLO: warmup/skip {remaining:.1f}s | "
                            f"detected: {label} | "
                            f"persons: {num_persons} | "
                            f"conf: {max_confidence:.2f} | "
                            f"backend={self.backend_name}"
                        )
                    else:
                        status = (
                            f"YOLO: recording {label} | "
                            f"persons: {num_persons} | "
                            f"conf: {max_confidence:.2f} | "
                            f"t={second_from_rec:.1f}s | "
                            f"backend={self.backend_name}"
                        )
                else:
                    status = (
                        f"YOLO: preview | {label} | "
                        f"persons: {num_persons} | "
                        f"conf: {max_confidence:.2f} | "
                        f"backend={self.backend_name}"
                    )

                self.on_status(status)

                preview = self._frame_to_pil_image(frame)
                self._push_latest_frame(preview)

                elapsed = time.time() - loop_start
                sleep_time = self.frame_interval_sec - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

        except Exception as e:
            self.on_error(f"YOLO camera error:\n{e}")

        finally:
            try:
                if csv_file:
                    csv_file.close()
            except Exception:
                pass
            try:
                if self.cap:
                    self.cap.release()
            except Exception:
                pass
            self.on_status("Camera stopped")

    def _frame_to_pil_image(self, frame):
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame)
        pil_img.thumbnail((self.view_width, self.view_height), Image.LANCZOS)
        return pil_img

    def _push_latest_frame(self, pil_image):
        # Drop the stale frame (queue has maxsize=1) so the GUI always shows the latest.
        try:
            self.frame_queue.get_nowait()
        except Exception:
            pass

        try:
            self.frame_queue.put_nowait(pil_image)
        except Exception:
            pass
