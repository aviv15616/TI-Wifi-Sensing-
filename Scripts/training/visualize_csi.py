"""
CSI Signal Visualizer — per-session still-filter threshold tuning.

Usage:
    python visualize_csi.py --csv  path/to/file.csv      # inspect one file
    python visualize_csi.py --folder path/to/recordings  # per-session analysis

Folder mode:
  - Groups every CSI CSV by session (date + room).
  - For each session plots no_presence vs presence variance distributions
    side by side so you can see the gap and pick a meaningful threshold.
  - Saves one PNG per session inside a "session_plots/" subfolder.
  - Generates "thresholds.json" with auto-suggested values for you to review
    and edit, then pass to preprocessing.py --thresholds thresholds.json.
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

# ── match preprocessing config ───────────────────────────────────────────────
Fs             = 128.0
WIN_SEC        = 1.0
STRIDE_SEC     = WIN_SEC * 0.70
TRIM_FIRST_SEC = 10.0
SC_USED        = np.array(list(range(0, 26)) + list(range(27, 53)), dtype=int)
S              = len(SC_USED)

YOLO_TIME_COL   = "second_from_recording_start"
YOLO_DETECT_COL = "person_detected"

CSV_STEM_RE = re.compile(
    r"^(?P<prefix>.*)_(?P<date>\d{4}-\d{2}-\d{2})_(?P<time>\d{4})$",
    re.IGNORECASE,
)


# ── signal helpers ────────────────────────────────────────────────────────────
def get_time_seconds(t_raw: np.ndarray) -> np.ndarray:
    t_raw = t_raw.astype(float)
    if len(t_raw) == 0:
        return t_raw
    if np.nanmax(t_raw) > 1e5:
        UINT32_MAX = 4294967296.0
        diffs  = np.diff(t_raw)
        offsets = np.concatenate(([0.0], np.cumsum(np.where(diffs < 0, UINT32_MAX, 0.0))))
        t_raw  = t_raw + offsets
        return (t_raw - t_raw[0]) / 1e6
    return t_raw - t_raw[0]


def extract_csi_mag(df: pd.DataFrame):
    t       = get_time_seconds(df["timestamp"].to_numpy())
    sub_cols = [c for c in df.columns if c.startswith("sub_")]
    idxs    = [int(c.split("_")[1]) for c in sub_cols]
    sub_map = {i: c for i, c in zip(idxs, sub_cols)}
    need    = [sub_map.get(sc) for sc in SC_USED]
    if any(x is None for x in need):
        raise ValueError("Missing subcarrier columns")
    Xc = df[need].replace("i", "j", regex=True).astype(complex).to_numpy()
    return t, np.abs(Xc).astype(np.float32)


def make_window_starts(t: np.ndarray):
    first, last = float(np.nanmin(t)), float(np.nanmax(t))
    starts, cur = [], first
    while cur + WIN_SEC <= last + 1e-9:
        starts.append(cur)
        cur += STRIDE_SEC
    return starts


def compute_variances(t: np.ndarray, mag: np.ndarray) -> np.ndarray:
    starts = make_window_starts(t)
    out    = []
    for s in starts:
        mask = (t >= s) & (t < s + WIN_SEC)
        if mask.sum() < 2:
            out.append(np.nan)
        else:
            out.append(float(np.var(mag[mask], axis=0).mean()))
    return np.array(out)


# ── path helpers ──────────────────────────────────────────────────────────────
def is_yolo_csv(p: Path) -> bool:
    return p.stem.lower().endswith("_camera_yolo")


def find_yolo_csv(csi_path: Path):
    p = csi_path.with_name(f"{csi_path.stem}_camera_yolo.csv")
    return p if p.exists() else None


def get_session_and_label(csv_path: Path, recordings_root: Path):
    """
    Returns (session_key, label).
    session_key  e.g. "2026-05-12_MamadRamon"  (matches preprocessing.py convention)
    label        "presence" | "no_presence" | "unknown"
    """
    try:
        parts = csv_path.relative_to(recordings_root).parts
        room  = parts[0] if len(parts) >= 1 else "Unknown"
    except ValueError:
        room = "Unknown"

    m    = CSV_STEM_RE.match(csv_path.stem)
    date = m.group("date") if m else "unknown"
    session_key = f"{date}_{room}"

    # Label: prefer folder name, fall back to filename token
    parent = csv_path.parent.name.lower()
    if parent == "no_presence" or parent == "in room 0 out 0":
        label = "no_presence"
    elif parent == "presence" or parent == "in room 0 out 1":
        label = "presence"
    elif "no_presence" in csv_path.stem.lower():
        label = "no_presence"
    elif "presence" in csv_path.stem.lower():
        label = "presence"
    else:
        label = "unknown"

    return session_key, label


def suggest_threshold(no_pres_vars: np.ndarray, pres_vars: np.ndarray):
    """
    Auto-suggest a threshold just above the no_presence distribution.
    The logic: any presence window below this looks like an empty room.
    Returns (suggested_value, has_clean_gap).
    """
    if len(no_pres_vars) == 0 or len(pres_vars) == 0:
        return None, False

    # Whisker top ≈ P95 of no_presence — anything above this is clearly not empty room
    np_p95  = float(np.percentile(no_pres_vars, 95))
    pre_p10 = float(np.percentile(pres_vars,    10))

    if pre_p10 > np_p95:
        # Clean gap — put threshold in the middle of the gap
        return round((np_p95 + pre_p10) / 2, 4), True
    else:
        # Overlap — threshold just above no_presence P95 (small 5% margin)
        return round(np_p95 * 1.05, 4), False


# ── load one CSI CSV → valid variances ───────────────────────────────────────
def load_variances(csv_path: Path) -> np.ndarray:
    try:
        df = pd.read_csv(csv_path, low_memory=False)
    except Exception as e:
        print(f"    [SKIP] cannot read: {e}")
        return np.array([])

    if "timestamp" not in df.columns:
        print("    [SKIP] no timestamp column")
        return np.array([])

    try:
        t, mag = extract_csi_mag(df)
    except Exception as e:
        print(f"    [SKIP] {e}")
        return np.array([])

    keep = t >= TRIM_FIRST_SEC
    t, mag = t[keep], mag[keep]
    if len(t) < 2:
        print("    [SKIP] not enough data after trim")
        return np.array([])

    v = compute_variances(t, mag)
    return v[~np.isnan(v)]


# ── per-session comparison plot ───────────────────────────────────────────────
def plot_session(session_key: str,
                 pres_vars: np.ndarray,
                 no_pres_vars: np.ndarray,
                 suggested: float,
                 has_clean_gap: bool,
                 threshold: float,
                 out_dir: Path,
                 var_ymax: float = None):
    """
    Two-panel figure:
      Left  — overlapping histograms (no_presence blue, presence green)
      Right — box plots without outliers
    """
    fig, (ax_hist, ax_box) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Session: {session_key}", fontsize=12, fontweight="bold")

    # ── histogram ────────────────────────────────────────────────────────────
    if len(no_pres_vars) > 0:
        ax_hist.hist(no_pres_vars, bins=40, alpha=0.55, color="steelblue",
                     density=True, label=f"no_presence  (n={len(no_pres_vars)})")
    if len(pres_vars) > 0:
        ax_hist.hist(pres_vars, bins=40, alpha=0.55, color="seagreen",
                     density=True, label=f"presence  (n={len(pres_vars)})")

    if suggested is not None:
        color = "black" if has_clean_gap else "orange"
        label = (f"suggested = {suggested}"
                 if has_clean_gap
                 else f"suggested = {suggested}  (overlap — review manually)")
        ax_hist.axvline(x=suggested, color=color, lw=1.5, linestyle="--", label=label)

    if threshold is not None and threshold != suggested:
        ax_hist.axvline(x=threshold, color="red", lw=2, linestyle="-",
                        label=f"your threshold = {threshold}")

    if var_ymax is not None:
        ax_hist.set_xlim(right=var_ymax)
    ax_hist.set_xlabel("Temporal variance")
    ax_hist.set_ylabel("Density")
    ax_hist.set_title(
        "Variance distribution per class\n"
        "Blue = empty room  |  Green = person present\n"
        "Threshold goes in the gap between them"
    )
    ax_hist.legend(fontsize=8)

    # ── box plot ──────────────────────────────────────────────────────────────
    data, labels_bp = [], []
    if len(no_pres_vars) > 0:
        data.append(no_pres_vars); labels_bp.append("no_presence")
    if len(pres_vars) > 0:
        data.append(pres_vars);    labels_bp.append("presence")

    if data:
        if var_ymax is not None:
            ax_box.set_ylim(top=var_ymax)
        ax_box.boxplot(data, labels=labels_bp, showfliers=False,
                       patch_artist=True,
                       boxprops=dict(facecolor="lightgray", color="black"))
        ax_box.set_ylabel("Temporal variance")
        ax_box.set_title("Variance ranges  (outliers hidden)\n"
                         "Threshold must be above the blue box top")
        thr = threshold if threshold is not None else suggested
        if thr is not None:
            ax_box.axhline(y=thr, color="red" if threshold else "black",
                           lw=1.5, linestyle="--", label=f"threshold = {thr}")
            ax_box.legend(fontsize=8)

    out_png = out_dir / f"{session_key}_comparison.png"
    plt.tight_layout()
    plt.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {out_png.name}")


# ── single-file mode (unchanged from before) ─────────────────────────────────
def get_presence_ranges(yolo_df: pd.DataFrame):
    """Return list of (start, end) second ranges where YOLO detected presence."""
    detected = yolo_df[yolo_df[YOLO_DETECT_COL] == 1][YOLO_TIME_COL].to_numpy()
    if len(detected) == 0:
        return []
    ranges, i = [], 0
    while i < len(detected):
        s = detected[i]
        j = i
        while j + 1 < len(detected) and detected[j + 1] - detected[j] < 2.0:
            j += 1
        ranges.append((float(s) - 0.5, float(detected[j]) + 0.5))
        i = j + 1
    return ranges


def mask_presence(t, mag, presence_ranges):
    """Remove rows where t falls inside any presence range."""
    keep = np.ones(len(t), dtype=bool)
    for s, e in presence_ranges:
        keep &= ~((t >= s) & (t <= e))
    return t[keep], mag[keep]


def process_single_file(csv_path: Path, threshold=None, var_ymax=None, omit_presence=False):
    print(f"[LOAD] {csv_path.name}")
    df = pd.read_csv(csv_path, low_memory=False)

    if "timestamp" not in df.columns:
        print("[ERROR] No timestamp column."); sys.exit(1)

    t, mag = extract_csi_mag(df)
    keep   = t >= TRIM_FIRST_SEC
    t, mag = t[keep], mag[keep]

    yolo_df = None
    presence_ranges = []
    yp = find_yolo_csv(csv_path)
    if yp:
        try:
            yolo_df = pd.read_csv(yp, low_memory=False)
            yolo_df[YOLO_TIME_COL]   = pd.to_numeric(yolo_df[YOLO_TIME_COL],   errors="coerce")
            yolo_df[YOLO_DETECT_COL] = pd.to_numeric(yolo_df[YOLO_DETECT_COL], errors="coerce").fillna(0)
            yolo_df = yolo_df.dropna(subset=[YOLO_TIME_COL]).sort_values(YOLO_TIME_COL)
            yolo_df = yolo_df[yolo_df[YOLO_TIME_COL] >= TRIM_FIRST_SEC]
            presence_ranges = get_presence_ranges(yolo_df)
        except Exception:
            yolo_df = None

    if omit_presence and presence_ranges:
        print(f"[INFO] Omitting {len(presence_ranges)} presence range(s) from plots.")
        t, mag = mask_presence(t, mag, presence_ranges)
        yolo_df = None  # don't overlay YOLO line since we've already masked

    starts    = make_window_starts(t)
    variances = np.array([
        float(np.var(mag[(t >= s) & (t < s + WIN_SEC)], axis=0).mean())
        if ((t >= s) & (t < s + WIN_SEC)).sum() >= 2 else np.nan
        for s in starts
    ])
    midpoints = np.array(starts) + WIN_SEC / 2.0
    valid     = ~np.isnan(variances)
    mean_mag  = mag.mean(axis=1)

    if valid.any():
        v = variances[valid]
        p10, p25 = np.percentile(v, 10), np.percentile(v, 25)
        print(f"[STATS] Windows={len(starts)}  min={v.min():.4f}  max={v.max():.4f}  "
              f"mean={v.mean():.4f}  median={np.median(v):.4f}  P10={p10:.4f}  P25={p25:.4f}")

    fig = plt.figure(figsize=(15, 10))
    fig.suptitle(csv_path.name, fontsize=10, fontweight="bold")
    gs      = fig.add_gridspec(3, 2, hspace=0.45, wspace=0.35, height_ratios=[2.5, 1.5, 1.5])
    ax_amp  = fig.add_subplot(gs[0, :])
    ax_var  = fig.add_subplot(gs[1, :])
    ax_hist = fig.add_subplot(gs[2, 0])
    ax_heat = fig.add_subplot(gs[2, 1])

    ax_amp.plot(t, mean_mag, lw=0.6, color="steelblue")
    ax_amp.set_xlabel("Time (s)"); ax_amp.set_ylabel("Mean amplitude")
    ax_amp.set_title("Raw CSI amplitude  —  red = still, green = motion")
    ax_amp.set_xlim(t[0], t[-1])

    if valid.any():
        v_min, v_max = variances[valid].min(), variances[valid].max()
        rng  = v_max - v_min if v_max > v_min else 1.0
        cmap = cm.RdYlGn
        for s, var in zip(starts, variances):
            if not np.isnan(var):
                ax_amp.axvspan(s, s + WIN_SEC, alpha=0.18,
                               color=cmap((var - v_min) / rng), linewidth=0)

    if yolo_df is not None:
        ax2 = ax_amp.twinx()
        ax2.step(yolo_df[YOLO_TIME_COL], yolo_df[YOLO_DETECT_COL],
                 where="post", color="red", lw=1.2, alpha=0.7, linestyle="--")
        ax2.set_ylabel("Person detected (YOLO)", color="red")
        ax2.set_ylim(-0.1, 1.5); ax2.tick_params(axis="y", colors="red")

    ax_amp.legend(handles=[
        Patch(color=cm.RdYlGn(0.0), alpha=0.5, label="Still"),
        Patch(color=cm.RdYlGn(1.0), alpha=0.5, label="Motion"),
    ], loc="upper right", fontsize=8)

    if valid.any():
        v_min2 = variances[valid].min()
        rng2   = variances[valid].max() - v_min2 + 1e-12
        bars   = [cm.RdYlGn((v - v_min2) / rng2) if not np.isnan(v) else "gray" for v in variances]
    else:
        bars = ["gray"] * len(variances)
    ax_var.bar(midpoints, variances, width=STRIDE_SEC * 0.9, color=bars, alpha=0.85)
    ax_var.set_xlabel("Window midpoint (s)"); ax_var.set_ylabel("Variance")
    ax_var.set_title("Per-window variance")
    ax_var.set_xlim(t[0], t[-1])
    if var_ymax is not None:
        ax_var.set_ylim(top=var_ymax)
    if threshold is not None:
        ax_var.axhline(y=threshold, color="black", lw=1.5, linestyle="--",
                       label=f"threshold={threshold}")
        ax_var.legend(fontsize=8)

    if valid.any():
        v = variances[valid]
        ax_hist.hist(v, bins=30, color="steelblue", edgecolor="white", alpha=0.85)
        ax_hist.set_xlabel("Variance"); ax_hist.set_ylabel("Count")
        ax_hist.set_title("Variance histogram")
        for pct, val in [(10, np.percentile(v, 10)), (25, np.percentile(v, 25))]:
            ax_hist.axvline(x=val, color="orange", lw=1, linestyle=":", label=f"P{pct}={val:.4f}")
        if threshold is not None:
            ax_hist.axvline(x=threshold, color="black", lw=1.5, linestyle="--",
                            label=f"threshold={threshold}")
        ax_hist.legend(fontsize=7)

    snip = min(t[0] + 20.0, t[-1])
    ms   = t <= snip
    ms_  = mag[ms].T
    ax_heat.imshow(ms_, aspect="auto", origin="lower",
                   extent=[t[ms][0], t[ms][-1], 0, S], cmap="viridis",
                   vmin=np.percentile(ms_, 2), vmax=np.percentile(ms_, 98))
    ax_heat.set_xlabel("Time (s)"); ax_heat.set_ylabel("Subcarrier")
    ax_heat.set_title("CSI heatmap (first 20 s)")

    out_png = csv_path.with_name(csv_path.stem + "_csi_vis.png")
    plt.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"[SAVED] {out_png.name}")
    plt.show()


def browse_csv():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
        p = filedialog.askopenfilename(title="Select a CSI CSV",
                                       filetypes=[("CSV", "*.csv"), ("All", "*.*")])
        root.destroy()
        return Path(p) if p else None
    except Exception:
        typed = input("Path to CSI CSV: ").strip().strip('"')
        return Path(typed) if typed else None


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--csv",    type=str)
    group.add_argument("--folder", type=str)
    parser.add_argument("--var-ymax", type=float, default=None,
                        help="Cap the per-window variance y-axis at this value.")
    parser.add_argument("--thresholds", type=str, default=None,
                        help="Path to existing thresholds.json — draws your chosen "
                             "thresholds on the plots so you can verify them.")
    parser.add_argument("--omit-presence", action="store_true",
                        help="Use the _camera_yolo.csv to remove presence seconds "
                             "from the plots entirely (shows only no_presence signal).")
    args = parser.parse_args()

    # Load existing thresholds if provided
    user_thresholds = {}
    if args.thresholds:
        with open(args.thresholds) as f:
            user_thresholds = json.load(f)

    # ── folder mode ───────────────────────────────────────────────────────────
    if args.folder:
        folder = Path(args.folder)
        if not folder.exists():
            print(f"[ERROR] Folder not found: {folder}"); sys.exit(1)

        csv_files = sorted([p for p in folder.rglob("*.csv") if not is_yolo_csv(p)])
        if not csv_files:
            print("[ERROR] No CSI CSV files found."); sys.exit(1)

        print(f"[FOLDER] {len(csv_files)} CSI CSV files found.\n")

        # Group variances by session and label
        session_data: dict[str, dict[str, list]] = defaultdict(lambda: {"presence": [], "no_presence": []})

        for csv_path in csv_files:
            session_key, label = get_session_and_label(csv_path, folder)
            if label == "unknown":
                print(f"  [SKIP] cannot determine label: {csv_path.name}")
                continue
            print(f"  {session_key} / {label} — {csv_path.name}")
            v = load_variances(csv_path)
            if len(v) > 0:
                session_data[session_key][label].extend(v.tolist())

        if not session_data:
            print("[ERROR] No usable data found."); sys.exit(1)

        # Per-session plots
        out_dir = folder / "session_plots"
        out_dir.mkdir(exist_ok=True)

        suggested_thresholds = {}
        print(f"\n[PLOTTING] Saving per-session comparison plots to {out_dir}\n")

        for session_key in sorted(session_data.keys()):
            pres_vars    = np.array(session_data[session_key]["presence"])
            no_pres_vars = np.array(session_data[session_key]["no_presence"])

            suggested, clean_gap = suggest_threshold(no_pres_vars, pres_vars)
            user_thr = user_thresholds.get(session_key)

            gap_str = "clean gap" if clean_gap else "OVERLAP — review manually"
            print(f"  {session_key}")
            print(f"    no_presence windows : {len(no_pres_vars)}")
            print(f"    presence windows    : {len(pres_vars)}")
            print(f"    suggested threshold : {suggested}  ({gap_str})")
            if user_thr is not None:
                print(f"    your threshold      : {user_thr}")

            plot_session(
                session_key, pres_vars, no_pres_vars,
                suggested, clean_gap,
                threshold=user_thr,
                out_dir=out_dir,
                var_ymax=args.var_ymax,
            )
            suggested_thresholds[session_key] = suggested

        # Write thresholds.json template
        out_json = folder / "thresholds.json"
        # If user already has a file, merge (keep their edits, fill missing)
        merged = {**suggested_thresholds, **user_thresholds}
        with open(out_json, "w") as f:
            json.dump(merged, f, indent=2)

        print(f"\n[THRESHOLDS] Saved to {out_json}")
        print("  Review the per-session PNGs, then edit thresholds.json if needed.")
        print("  Then run preprocessing:")
        print(f"    python preprocessing.py --recordings <path> --thresholds \"{out_json}\"")

    # ── single file mode ──────────────────────────────────────────────────────
    else:
        if args.csv:
            csv_path = Path(args.csv)
        else:
            csv_path = browse_csv()
        if csv_path is None or not csv_path.exists():
            print("[ERROR] No valid CSV selected."); sys.exit(1)

        # For single file, pick threshold from user_thresholds by session key if possible
        thr = None
        if user_thresholds:
            sk, _ = get_session_and_label(csv_path, csv_path.parent.parent.parent)
            thr = user_thresholds.get(sk)

        process_single_file(csv_path, threshold=thr, var_ymax=args.var_ymax,
                            omit_presence=args.omit_presence)


if __name__ == "__main__":
    main()
