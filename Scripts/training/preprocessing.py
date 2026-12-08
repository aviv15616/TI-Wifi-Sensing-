"""
preprocessing.py — turns raw CSI recording CSVs (plus their matching
*_camera_yolo.csv ground-truth labels) into windowed, labeled .npy training
data under Dataset/YoloLabeled/<session>/{presence,no_presence}/.

For each recording: parses the CSI columns, slides a 1s/30%-overlap window
over the session, labels each window from the YOLO person-detection ratio
in that time range, and saves a normalized log-magnitude time/subcarrier
FFT tensor per window plus a label-map PNG for a quick visual sanity check.

Usage:
    python preprocessing.py --recordings ../../Dataset/RawRecordings/<subset>
    python preprocessing.py   # prompts for a recordings folder if omitted
"""
import re
import json
import shutil
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from numpy.fft import fft, fftshift

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# =========================
# CONFIG
# =========================
DEFAULT_IN_CSV_ROOT = Path(r"D:\2025 Fall\TI LP-EM-CC35X1\Lab")
OUT_ROOT = Path(__file__).resolve().parent.parent.parent / "Dataset" / "YoloLabeled"

CSV_STEM_RE = re.compile(
    r"^(?P<prefix>.*)_(?P<date>\d{4}-\d{2}-\d{2})_(?P<time>\d{4})(_cleaned)?$",
    re.IGNORECASE,
)

Fs = 128.0
WIN_SEC = 1.0
T = int(round(WIN_SEC * Fs))
OVERLAP = 0.30
STRIDE_SEC = WIN_SEC * (1.0 - OVERLAP)
TRIM_FIRST_SEC = 10.0

REQUIRE_YOLO = True
YOLO_TIME_COL = "second_from_recording_start"
YOLO_DETECT_COL = "person_detected"

PRESENCE_THRESHOLD = 0.70
NO_PRESENCE_THRESHOLD = 0.30
MIN_YOLO_FRAMES_PER_WINDOW = 3

DROP_COLS = {"tx_mac", "rx_mac", "packet_no"}
SC_USED = np.array(list(range(0, 26)) + list(range(27, 53)), dtype=int)
S = len(SC_USED)

FFT_LEN_TIME = 128
FFT_LEN_SC = 64

# =========================
# HELPERS
# =========================
def parse_stem(stem: str):
    m = CSV_STEM_RE.match(stem)
    if not m: return None
    d = m.groupdict()
    prefix_lower = d["prefix"].lower()

    scenario_hint = "unknown"
    if "no_presence" in prefix_lower:
        scenario_hint = "no_presence"
    elif "presence" in prefix_lower:
        scenario_hint = "presence"
    elif "out 1" in prefix_lower:
        scenario_hint = "presence"
    elif "out 0" in prefix_lower:
        scenario_hint = "no_presence"

    d["scenario_hint"] = scenario_hint
    return d

def is_yolo_csv(csv_path: Path) -> bool:
    return csv_path.stem.lower().endswith("_camera_yolo")

def find_matching_yolo_csv(csi_csv_path: Path) -> Path:
    return csi_csv_path.with_name(f"{csi_csv_path.stem}_camera_yolo.csv")

def get_time_seconds(t_raw: np.ndarray) -> np.ndarray:
    t_raw = t_raw.astype(float)
    if len(t_raw) == 0: return t_raw
    if np.nanmax(t_raw) > 1e5:
        UINT32_MAX = 4294967296.0
        diffs = np.diff(t_raw)
        offsets = np.concatenate(([0.0], np.cumsum(np.where(diffs < 0, UINT32_MAX, 0.0))))
        t_raw = t_raw + offsets
        return (t_raw - t_raw[0]) / 1e6
    return t_raw - t_raw[0]

def extract_csi_complex(df: pd.DataFrame):
    sub_cols = [c for c in df.columns if c.startswith("sub_")]
    if not sub_cols: return None
    idxs = []
    for c in sub_cols:
        try: idxs.append(int(c.split("_")[1]))
        except: idxs.append(None)
    sub_map = {i: c for i, c in zip(idxs, sub_cols) if i is not None}
    need = [sub_map.get(sc) for sc in SC_USED]
    if any(x is None for x in need): return None
    return df[need].replace("i", "j", regex=True).astype(complex).to_numpy()

def load_yolo_labels(yolo_path: Path) -> pd.DataFrame:
    ydf = pd.read_csv(yolo_path, low_memory=False)
    required = {YOLO_TIME_COL, YOLO_DETECT_COL}
    if required - set(ydf.columns):
        raise ValueError(f"Missing required columns in {yolo_path}")
    ydf = ydf.copy()
    ydf[YOLO_TIME_COL] = pd.to_numeric(ydf[YOLO_TIME_COL], errors="coerce")
    ydf[YOLO_DETECT_COL] = pd.to_numeric(ydf[YOLO_DETECT_COL], errors="coerce").fillna(0).astype(int)
    return ydf.dropna(subset=[YOLO_TIME_COL]).sort_values(YOLO_TIME_COL).reset_index(drop=True)

def label_window_from_yolo(yolo_df: pd.DataFrame, window_start_sec: float, window_end_sec: float):
    yw = yolo_df[(yolo_df[YOLO_TIME_COL] >= window_start_sec) & (yolo_df[YOLO_TIME_COL] < window_end_sec)]
    if len(yw) < MIN_YOLO_FRAMES_PER_WINDOW: return None, np.nan
    presence_ratio = float(yw[YOLO_DETECT_COL].mean())
    if presence_ratio >= PRESENCE_THRESHOLD: return "presence", presence_ratio
    if presence_ratio <= NO_PRESENCE_THRESHOLD: return "no_presence", presence_ratio
    return None, presence_ratio

def interp_mag_window(tw: np.ndarray, Xw: np.ndarray, fs: float, win_sec: float):
    if len(tw) < 2: return None
    order = np.argsort(tw)
    tw, Xw = tw[order], Xw[order]
    Xm = np.abs(Xw).astype(np.float64, copy=False)
    M, S_ = Xm.shape
    for s in range(S_):
        y = Xm[:, s]
        bad = np.isnan(y)
        if bad.any():
            idx = np.arange(M)
            good = ~bad
            Xm[:, s] = np.interp(idx, idx[good], y[good]) if good.any() else 0.0
    N = int(round(win_sec * fs))
    tq = tw[0] + np.arange(N) / fs
    Xi = np.empty((N, S_), dtype=np.float64)
    for s in range(S_):
        Xi[:, s] = np.interp(tq, tw, Xm[:, s])
    return Xi.astype(np.float32)

def l2_norm_rows(A: np.ndarray) -> np.ndarray:
    A = A.astype(np.float32, copy=False)
    denom = np.linalg.norm(A, axis=1, keepdims=True) + 1e-8
    return (A / denom).astype(np.float32)

def window_variance(Xc: np.ndarray, mask: np.ndarray) -> float:
    return float(np.var(np.abs(Xc[mask]).astype(np.float32), axis=0).mean())

def remove_dc(A: np.ndarray) -> np.ndarray:
    """Subtract each subcarrier's temporal mean over the window.

    Removes the static multipath component (room/day-dependent clutter
    fingerprint) so fft_time's near-DC bin reflects only movement-induced
    fluctuation, not the static environment shape.
    """
    return (A - A.mean(axis=0, keepdims=True)).astype(np.float32)

def fft_time(A: np.ndarray) -> np.ndarray:
    buf = A.astype(np.complex64, copy=False)
    F = fft(buf, n=FFT_LEN_TIME, axis=0)
    mag = fftshift(np.abs(F), axes=(0,))
    return np.log10(mag + 1.0).astype(np.float32)

def fft_sc(A: np.ndarray) -> np.ndarray:
    buf = np.zeros((A.shape[0], FFT_LEN_SC), dtype=np.complex64)
    buf[:, :S] = A.astype(np.complex64, copy=False)
    F = fft(buf, n=FFT_LEN_SC, axis=1)
    mag = fftshift(np.abs(F), axes=(1,))
    start = (FFT_LEN_SC // 2) - (S // 2)
    return np.log10(mag[:, start:start + S] + 1.0).astype(np.float32)

def make_window_start_times(t: np.ndarray):
    if len(t) == 0: return []
    starts = []
    cur, last, eps = float(np.nanmin(t)), float(np.nanmax(t)), 1e-9
    while cur + WIN_SEC <= last + eps:
        starts.append(cur)
        cur += STRIDE_SEC
    return starts

def select_recordings_folder() -> Path | None:
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(title="Select the recordings folder")
        root.destroy()
        if not selected: return None
        return Path(selected)
    except:
        typed = input(f"Recordings folder path [{DEFAULT_IN_CSV_ROOT}]: ").strip().strip('"')
        selected_path = Path(typed) if typed else DEFAULT_IN_CSV_ROOT
        if not selected_path.exists(): return None
        return selected_path


def plot_label_map(csv_stem: str, t: np.ndarray, Xc: np.ndarray, window_bands: list, out_path: Path):
    mean_amp = np.abs(Xc).mean(axis=1)
    fig, ax = plt.subplots(figsize=(16, 4))
    for t0, t1, lbl in window_bands:
        color = "#2ca02c" if lbl == "presence" else "#d62728"
        ax.axvspan(t0, t1, alpha=0.25, color=color, linewidth=0)
    ax.plot(t, mean_amp, color="#1f77b4", linewidth=0.6)
    ax.legend(handles=[
        mpatches.Patch(facecolor="#2ca02c", alpha=0.5, label="presence (kept)"),
        mpatches.Patch(facecolor="#d62728", alpha=0.5, label="no_presence (static)"),
        plt.Line2D([0], [0], color="#1f77b4", linewidth=0.8, label="Mean |CSI| (all SC)"),
    ], loc="upper right", fontsize=8)
    ax.set_xlabel("Time (s from recording start)")
    ax.set_ylabel("Mean amplitude")
    ax.set_title(f"Label map — {csv_stem}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


# =========================
# MAIN
# =========================
def main():
    parser = argparse.ArgumentParser(description="CSI preprocessing pipeline")
    
    default_recordings = Path(__file__).resolve().parent.parent.parent / "Dataset" / "RawRecordings"
    
    parser.add_argument(
        "--recordings",
        type=str,
        default=str(default_recordings) if default_recordings.exists() else None,
        help="Path to the recordings folder. If not provided, a GUI dialog will open."
    )

    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Process a single CSV file instead of a full recordings folder."
    )
    
    parser.add_argument(
        "--yoloOn",
        action="store_true",
        help="Use YOLO CSV files to label windows instead of filename and dynamic variance logic."
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Absolute variance threshold for static-window filtering. "
             "Use the value you tuned in session_movie.py Fixed mode."
    )

    parser.add_argument(
        "--thresholds-json",
        type=str,
        default=None,
        help="Path to a JSON file mapping session keys (e.g. '2026-05-12_MamadRamon') "
             "to per-session absolute variance thresholds. Takes priority over --threshold."
    )

    parser.add_argument(
        "--no-presence-ceiling",
        type=float,
        default=None,
        help="Discard no_presence windows whose variance exceeds this value. "
             "Mirrors --threshold but for the no_presence class — removes contaminated "
             "windows where someone walked past during an otherwise empty-room recording."
    )

    parser.add_argument(
        "--presence-ceiling",
        type=float,
        default=None,
        help="Discard presence windows whose variance exceeds this value. "
             "Removes overly noisy presence windows from recordings."
    )

    parser.add_argument(
        "--remove-clutter",
        action="store_true",
        help="Subtract per-subcarrier temporal mean from each window before the time-FFT, "
             "to strip the static/environment-fingerprint component (experimental)."
    )

    parser.add_argument(
        "--outdir",
        type=str,
        default=None,
        help="Output directory for the dataset. Defaults to Dataset/YoloLabeled/."
    )

    parser.add_argument(
        "--omit",
        type=str,
        nargs="+",
        default=None,
        metavar="CSVNAME:START-END",
        help="Time range(s) in seconds to exclude, tied to a specific CSV filename. "
             "Format: CSVNAME:START-END  (e.g. --omit \"file.csv:3140-3185\"). "
             "Multiple ranges: --omit \"file.csv:3140-3185\" \"other.csv:100-200\"."
    )

    parser.add_argument(
        "--subfolder",
        type=str,
        default=None,
        help="Only process CSV files whose path contains this substring "
             "(e.g. \"in room 0 out 0\")."
    )

    parser.add_argument(
        "--only-label",
        type=str,
        choices=["presence", "no_presence"],
        default=None,
        help="Only save windows with this label; skip the other class."
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Stop saving once this many total windows have been saved."
    )

    parser.add_argument(
        "--append",
        action="store_true",
        help="Do not wipe the output directory before writing; append to existing dataset."
    )

    parser.add_argument(
        "--session-name",
        type=str,
        default=None,
        help="Override the auto-generated session folder name (e.g. '2026-06-21_2026-06-21'). "
             "Useful when --recordings points to a date subfolder so the auto name would be wrong."
    )

    args = parser.parse_args()
    yolo_off = not args.yoloOn

    omit_ranges = {}  # csv_name -> [(start, end), ...]
    if args.omit:
        for rng in args.omit:
            rng = rng.replace("–", "-").replace("—", "-")  # normalize en/em dashes
            if ":" not in rng:
                print(f"[WARN] Could not parse --omit entry: {rng!r} (expected CSVNAME:START-END)")
                continue
            csv_name, time_part = rng.split(":", 1)
            parts = time_part.split("-")
            if len(parts) == 2:
                try:
                    omit_ranges.setdefault(csv_name.strip(), []).append((float(parts[0]), float(parts[1])))
                except ValueError:
                    print(f"[WARN] Could not parse --omit range: {rng!r}")
            else:
                print(f"[WARN] Could not parse --omit range: {rng!r} (expected CSVNAME:START-END)")
        if omit_ranges:
            total = sum(len(v) for v in omit_ranges.values())
            print(f"[INFO] Omitting {total} time range(s) across {len(omit_ranges)} CSV(s)")

    per_session_thresholds = {}
    if args.thresholds_json:
        with open(args.thresholds_json) as f:
            per_session_thresholds = json.load(f)
        print(f"[INFO] Loaded per-session thresholds ({len(per_session_thresholds)} sessions): "
              + ", ".join(f"{k}={v}" for k, v in per_session_thresholds.items()))

    single_csv = None
    if args.csv:
        single_csv = Path(args.csv)
        if not single_csv.exists():
            print(f"[CANCEL] File does not exist: {single_csv}")
            return
        recordings_root = single_csv.parent
    elif args.recordings:
        recordings_root = Path(args.recordings)
        if not recordings_root.exists():
            print(f"[CANCEL] Folder does not exist: {recordings_root}")
            return
    else:
        recordings_root = select_recordings_folder()
    if recordings_root is None:
        return

    print(f"[INPUT] {recordings_root.resolve()}")

    if yolo_off:
        if per_session_thresholds:
            print(f"[INFO] Using per-session thresholds from --thresholds-json\n")
        elif args.threshold is not None:
            print(f"[INFO] Using absolute threshold: {args.threshold}\n")

    out_root = Path(args.outdir) if args.outdir else OUT_ROOT
    if out_root.exists() and not args.append:
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    total_windows_saved = 0
    total_presence = total_no_presence = 0
    relabeled_static_windows = skipped_contaminated_no_presence = skipped_noisy_presence = 0
    metadata_rows = []

    for csv_path in ([single_csv] if single_csv else recordings_root.rglob("*.csv")):
        if is_yolo_csv(csv_path): continue
        if args.subfolder and args.subfolder not in str(csv_path): continue
        info = parse_stem(csv_path.stem)
        if not info:
            continue

        if not yolo_off:
            yolo_path = find_matching_yolo_csv(csv_path)
            if not yolo_path.exists() and REQUIRE_YOLO:
                continue
        else: yolo_path = None

        try: df = pd.read_csv(csv_path, low_memory=False)
        except: continue

        if "timestamp" not in df.columns: continue

        if not yolo_off:
            try: yolo_df = load_yolo_labels(yolo_path)
            except: continue
        else: yolo_df = None

        df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True, errors="ignore")
        t = get_time_seconds(df["timestamp"].to_numpy())
        keep = t >= TRIM_FIRST_SEC
        if keep.sum() < 2: continue

        df = df.loc[keep].reset_index(drop=True)
        t = t[keep]
        Xc = extract_csi_complex(df)
        if Xc is None or Xc.shape[0] < 2: continue

        presence_for_file = no_presence_for_file = 0
        window_bands = []
        room = csv_path.relative_to(recordings_root).parts[0]
        session_folder = args.session_name if args.session_name else f"{info['date']}_{room}"

        if yolo_off:
            hint = info["scenario_hint"]
            if "presence" in hint and "no_presence" not in hint: file_label = "presence"
            elif "no_presence" in hint: file_label = "no_presence"
            else: continue

        csv_omit = omit_ranges.get(csv_path.name, [])
        for win_count_for_file, t0 in enumerate(make_window_start_times(t)):
            t1 = t0 + WIN_SEC
            if any(t0 < oe and t1 > os for os, oe in csv_omit):
                continue
            mask = (t >= t0) & (t < t1)
            if mask.sum() < 2:
                continue

            Xi = interp_mag_window(t[mask], Xc[mask], Fs, WIN_SEC)
            if Xi is None or Xi.shape != (T, S):
                continue

            if yolo_off:
                label = file_label

                if label == "presence":
                    win_var = window_variance(Xc, mask)
                    if per_session_thresholds and session_folder in per_session_thresholds:
                        dynamic_threshold = per_session_thresholds[session_folder]
                    elif args.threshold is not None:
                        dynamic_threshold = args.threshold
                    else:
                        dynamic_threshold = None

                    if dynamic_threshold is not None and win_var < dynamic_threshold:
                        relabeled_static_windows += 1
                        continue

                presence_ratio = np.nan
            else:
                label, presence_ratio = label_window_from_yolo(yolo_df, t0, t1)

            if label is None:
                continue

            if args.only_label and label != args.only_label:
                continue

            if args.max_samples is not None and total_windows_saved >= args.max_samples:
                break

            if label == "no_presence" and args.no_presence_ceiling is not None:
                if window_variance(Xc, mask) > args.no_presence_ceiling:
                    skipped_contaminated_no_presence += 1
                    continue

            if label == "presence" and args.presence_ceiling is not None:
                if window_variance(Xc, mask) > args.presence_ceiling:
                    skipped_noisy_presence += 1
                    continue

            Xf = remove_dc(Xi) if args.remove_clutter else Xi
            feat = fft_sc(fft_time(l2_norm_rows(Xf)))

            out_dir = out_root / session_folder / label
            out_dir.mkdir(parents=True, exist_ok=True)
            npy_path = out_dir / f"{csv_path.stem}_win{win_count_for_file:04d}.npy"
            np.save(npy_path, feat)

            metadata_rows.append({
                "npy_path": str(npy_path),
                "source_csi": str(csv_path),
                "label": label,
                "window_index": win_count_for_file,
                "window_start_sec": round(float(t0), 6),
                "window_end_sec": round(float(t1), 6),
                "presence_ratio": presence_ratio,
                "num_csi_packets": int(mask.sum()),
            })

            if label == "presence":
                presence_for_file += 1
                total_presence += 1
            elif label == "no_presence":
                no_presence_for_file += 1
                total_no_presence += 1
            if yolo_off and file_label == "presence":
                window_bands.append((t0, t1, label))
            total_windows_saved += 1

        print(f"[OK] {csv_path.name} | presence={presence_for_file}, no_presence={no_presence_for_file}")
        if yolo_off and file_label == "presence" and window_bands:
            plot_path = out_root / session_folder / f"{csv_path.stem}_label_map.png"
            plot_label_map(csv_path.stem, t, Xc, window_bands, plot_path)
        if args.max_samples is not None and total_windows_saved >= args.max_samples:
            print(f"[INFO] Reached --max-samples {args.max_samples}, stopping.")
            break

    if metadata_rows:
        pd.DataFrame(metadata_rows).to_csv(out_root / "metadata_windows.csv", index=False)

    print("\n[DONE]")
    print(f"windows_saved={total_windows_saved}")
    print(f"presence={total_presence} | no_presence={total_no_presence}", end="")
    if total_presence > 0:
        ratio = total_no_presence / total_presence
        print(f" | no_presence:presence ratio = {ratio:.2f}")
    else:
        print()
    if yolo_off:
        print(f"skipped_static_windows (presence, below threshold) = {relabeled_static_windows}")
    if args.no_presence_ceiling is not None:
        print(f"skipped_contaminated_no_presence (above ceiling {args.no_presence_ceiling}) = {skipped_contaminated_no_presence}")
    if args.presence_ceiling is not None:
        print(f"skipped_noisy_presence (above ceiling {args.presence_ceiling}) = {skipped_noisy_presence}")

if __name__ == "__main__":
    main()