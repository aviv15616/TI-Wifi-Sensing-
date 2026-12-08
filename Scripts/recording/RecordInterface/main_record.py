"""
main_record.py — entry point for the CSI Dataset Recorder + UART Terminal GUI.

Usage:
    python main_record.py [--GT]

--GT enables a live ground-truth comparison graph (YOLO detection vs the
chip's own on-device inference) alongside the normal recording view.
"""
import argparse
import tkinter as tk
from gui import CSIRecorderGUI

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CSI Dataset Recorder + UART Terminal")
    parser.add_argument(
        "--GT", action="store_true",
        help="Enable live ground-truth comparison graph (YOLO vs chip inference)"
    )
    args = parser.parse_args()

    root = tk.Tk()
    app = CSIRecorderGUI(root, gt_mode=args.GT)
    root.mainloop()
