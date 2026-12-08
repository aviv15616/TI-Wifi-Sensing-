## Requirements
- Python 3.12.2
- A TI LaunchPad (CC35X1) running firmware that streams CSI over UDP
- A webcam, if using YOLO-based ground-truth labeling

## Usage

Run the recorder GUI:

```
python RecordInterface/main_record.py [--GT]
```

This connects to the LaunchPad over UART, starts `broadcast.py` (generates
UDP traffic so the board has something to sample CSI from), and — once you
start a recording — listens for CSI packets over UDP and saves them to a
CSV under `Dataset/RawRecordings/`. If a webcam is available it can record
a parallel `*_camera_yolo.csv` (YOLO person-detection ground truth) used
later to auto-label presence/no_presence during preprocessing.

`--GT` shows a live comparison graph of YOLO detection vs the chip's own
on-device inference output.

For a standalone webcam+YOLO recorder without the full GUI (e.g. capturing
outdoor/NLOS ground truth separately), see `RecordInterface/outside_yolo_recorder.py`.

## Modules

See `RecordInterface/*.py` — each file has a module docstring describing
its role (`gui.py` is the main window; `csi_receiver.py`, `camera_yolo.py`,
and `hardware.py` are the background workers it coordinates; `config.py`
holds shared constants; `gui_layout.py` builds the widget layout).
