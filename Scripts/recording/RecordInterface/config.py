"""
config.py — shared constants for the CSI Dataset Recorder + UART Terminal:
UDP receive settings, CSI packet layout, save location (Dataset/RawRecordings,
a sibling of Scripts/ under the repo root), UI sizing, and YOLO/camera
settings. Imported by every other module in RecordInterface/.
"""
from pathlib import Path

# ----------------------------
# CONFIG
# ----------------------------
UDP_IP = "0.0.0.0"
UDP_PORT = 5001
PACKETS_TO_SAVE = None
SKIP_SECONDS = 10

CSI_WORDS = 27
CSI_SUBCARRIERS = CSI_WORDS * 2
VALID_INDICES = [i for i in range(CSI_SUBCARRIERS) if i not in [26, 53]]

SCRIPT_DIR = Path(__file__).resolve().parent
SAVE_ROOT = SCRIPT_DIR.parent.parent.parent / "Dataset" / "RawRecordings"
BROADCAST_SCRIPT = SCRIPT_DIR / "broadcast.py"

HEATMAP_USE_DB = False
COLORMAP_NAME = "viridis"
HEATMAP_WIDTH = 600
UI_FPS = 25
QUEUE_MAX = 120000
DRAIN_PER_TICK = 4000

DB_FALLBACK = (-35.0, 10.0)

# Wider range so the heatmap is visible even if magnitudes vary a lot
LIN_FALLBACK = (6.0, 22.0)
FLUSH_EVERY = 800
SO_RCVBUF_BYTES = 8 * 1024 * 1024

# ----------------------------
# FIXED VIEW SIZES
# ----------------------------
HEATMAP_CANVAS_WIDTH = 760
HEATMAP_CANVAS_HEIGHT = 430

# ----------------------------
# CAMERA / YOLO CONFIG
# ----------------------------
YOLO_MODEL_PATH = "yolo11n.pt"
YOLO_CONF_THRESHOLD = 0.5
YOLO_FRAME_INTERVAL_SEC = 0.1

CAMERA_VIEW_WIDTH = 760
CAMERA_VIEW_HEIGHT = 380
CAMERA_PAD = 8