"""
Interactive CSI Session Movie  —  Fixed vs Adaptive threshold comparison.

Three panels:
  1. Amplitude timeline  — green/red bands reflect current labeling
  2. Per-window variance — bars colored green/red + threshold line
  3. Rolling CSI heatmap — 15-second scrolling window

Controls:
  Fixed Threshold slider  — absolute variance cutoff (Fixed mode)
  Adaptive Mult slider    — multiplier over rolling-P20 baseline (Adaptive mode)
  K slider                — how many past windows form the rolling baseline
  [Fixed / Adaptive]      — toggle between the two modes
  [▶ Play] [◀ Prev] [Next ▶]

Usage:
    python session_movie.py                          # file picker dialog
    python session_movie.py --csv path/to/file.csv
    python session_movie.py --csv file.csv --threshold 0.5 --das-filter
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import matplotlib.cm as mcm
from matplotlib.widgets import Slider, Button, TextBox
from scipy.signal import butter, filtfilt

# ── config — must match preprocessing.py ─────────────────────────────────────
Fs             = 128.0
WIN_SEC        = 1.0
STRIDE_SEC     = WIN_SEC * (1.0 - 0.30)
TRIM_FIRST_SEC = 10.0
SC_USED        = np.array(list(range(0, 26)) + list(range(27, 53)), dtype=int)
S              = len(SC_USED)

DISP_SEC = 15.0
DISP_N   = 1024

COLOR_MOTION   = "#2ca02c"
COLOR_STATIC   = "#d62728"
COLOR_CUR      = "#f0c040"
COLOR_PRESENCE = "#aaaaaa"   # grey — window excluded by YOLO


# ── signal helpers ────────────────────────────────────────────────────────────
def get_time_seconds(t_raw: np.ndarray) -> np.ndarray:
    t_raw = t_raw.astype(float)
    if len(t_raw) == 0:
        return t_raw
    if np.nanmax(t_raw) > 1e5:
        UINT32_MAX = 4294967296.0
        diffs   = np.diff(t_raw)
        offsets = np.concatenate(([0.0], np.cumsum(np.where(diffs < 0, UINT32_MAX, 0.0))))
        t_raw   = t_raw + offsets
        return (t_raw - t_raw[0]) / 1e6
    return t_raw - t_raw[0]


def extract_csi_mag(df: pd.DataFrame) -> np.ndarray:
    sub_cols = [c for c in df.columns if c.startswith("sub_")]
    idxs     = [int(c.split("_")[1]) for c in sub_cols]
    sub_map  = {i: c for i, c in zip(idxs, sub_cols)}
    need     = [sub_map.get(sc) for sc in SC_USED]
    if any(x is None for x in need):
        raise ValueError("Missing subcarrier columns")
    Xc = df[need].replace("i", "j", regex=True).astype(complex).to_numpy()
    return np.abs(Xc).astype(np.float32)


def das_highpass(Xm: np.ndarray, fs: float, cutoff: float = 0.5, order: int = 3) -> np.ndarray:
    nyq      = fs / 2.0
    norm_cut = np.clip(cutoff / nyq, 1e-4, 0.99)
    b, a     = butter(order, norm_cut, btype="high", analog=False)
    if Xm.shape[0] < 3 * max(len(a), len(b)):
        return Xm
    out = np.empty_like(Xm)
    for s in range(Xm.shape[1]):
        out[:, s] = np.abs(filtfilt(b, a, Xm[:, s].astype(np.float64))).astype(np.float32)
    return out


def rolling_p20(vars_arr: np.ndarray, K: int) -> np.ndarray:
    """Rolling 20th-percentile over K past windows — the local noise floor."""
    s = pd.Series(vars_arr)
    return s.rolling(window=K, min_periods=max(3, K // 5)).quantile(0.20).to_numpy()


# ── viewer ────────────────────────────────────────────────────────────────────
class SessionMovie:
    PLAY_MS       = 80
    DEFAULT_K     = 50
    DEFAULT_MULT  = 2.0

    def __init__(self, csv_path: Path, initial_threshold: float = None,
                 das: bool = False, das_cutoff: float = 0.5,
                 var_ylim: float = None, yolo_csv: Path = None):

        print(f"[LOAD] {csv_path.name}")
        df = pd.read_csv(csv_path, low_memory=False)
        if "timestamp" not in df.columns:
            raise ValueError("No 'timestamp' column found")

        t    = get_time_seconds(df["timestamp"].to_numpy())
        keep = t >= TRIM_FIRST_SEC
        t    = t[keep]
        df   = df.loc[keep].reset_index(drop=True)

        Xm = extract_csi_mag(df)
        if das:
            print(f"[INFO] DaS high-pass filter (cutoff={das_cutoff} Hz)")
            Xm = das_highpass(Xm, Fs, cutoff=das_cutoff)

        self.t        = t
        self.Xm       = Xm
        self.mean_amp = Xm.mean(axis=1)
        self.csv_name = csv_path.name

        # Per-window variance + midpoints
        windows, cur, last = [], float(np.nanmin(t)), float(np.nanmax(t))
        while cur + WIN_SEC <= last + 1e-9:
            t0, t1 = cur, cur + WIN_SEC
            mask   = (t >= t0) & (t < t1)
            var    = float(np.var(Xm[mask], axis=0).mean()) if mask.sum() >= 2 else np.nan
            windows.append({"t0": t0, "t1": t1, "var": var})
            cur += STRIDE_SEC

        self.windows    = windows
        self.n_windows  = len(windows)
        self.cur_win    = 0
        self.playing    = False
        self._timer     = None
        self.adaptive   = False   # start in Fixed mode

        self.vars_arr   = np.array([w["var"] for w in windows])
        self.midpoints  = np.array([(w["t0"] + w["t1"]) / 2 for w in windows])
        valid_vars      = self.vars_arr[~np.isnan(self.vars_arr)]

        self.var_max    = float(np.percentile(valid_vars, 99)) if len(valid_vars) else 1.0
        self.threshold  = initial_threshold if initial_threshold is not None \
                          else float(np.percentile(valid_vars, 30)) if len(valid_vars) else self.var_max * 0.3
        self.mult       = self.DEFAULT_MULT
        self.K          = self.DEFAULT_K

        # Pre-compute rolling baseline for default K
        self._rp20 = rolling_p20(self.vars_arr, self.K)

        print(f"[INFO] {self.n_windows} windows | "
              f"var [{valid_vars.min():.4f}, {valid_vars.max():.4f}] | "
              f"fixed threshold = {self.threshold:.4f}")

        self.var_ylim = var_ylim

        # ── YOLO presence mask ────────────────────────────────────────────────
        self.presence_mask = np.zeros(self.n_windows, dtype=bool)
        if yolo_csv is not None and yolo_csv.exists():
            ydf = pd.read_csv(yolo_csv, low_memory=False)
            yolo_t   = ydf["second_from_recording_start"].to_numpy(dtype=float)
            yolo_det = ydf["person_detected"].to_numpy(dtype=int)
            for i, w in enumerate(self.windows):
                span = (yolo_t >= w["t0"]) & (yolo_t < w["t1"])
                if span.any() and yolo_det[span].max() > 0:
                    self.presence_mask[i] = True
            n_pres = self.presence_mask.sum()
            print(f"[YOLO] {n_pres}/{self.n_windows} windows flagged as presence "
                  f"({100*n_pres/max(1,self.n_windows):.1f}%) — greyed out")

        self._build_figure()

    # ── adaptive threshold helpers ────────────────────────────────────────────
    def _effective_thresholds(self) -> np.ndarray:
        """Return per-window threshold array for current mode/params."""
        if self.adaptive:
            return self._rp20 * self.mult
        return np.full(self.n_windows, self.threshold)

    def _get_labels(self) -> np.ndarray:
        """True = motion (keep), False = static (skip)."""
        thresh = self._effective_thresholds()
        return (self.vars_arr >= thresh) & ~np.isnan(self.vars_arr)

    # ── rolling heatmap ───────────────────────────────────────────────────────
    def _rolling_frame(self, t_end: float):
        t_start = max(float(self.t[0]), t_end - DISP_SEC)
        i0 = int(np.searchsorted(self.t, t_start))
        i1 = min(int(np.searchsorted(self.t, t_end)), len(self.t))
        if i1 - i0 < 2:
            return np.zeros((S, DISP_N), dtype=np.float32), t_start
        chunk = self.Xm[i0:i1]
        ix    = np.round(np.linspace(0, chunk.shape[0] - 1, DISP_N)).astype(int)
        return chunk[ix].T.astype(np.float32), t_start

    # ── figure ────────────────────────────────────────────────────────────────
    def _build_figure(self):
        self.fig = plt.figure(figsize=(16, 11))
        self.fig.suptitle(self.csv_name, fontsize=10, fontweight="bold")

        gs = gridspec.GridSpec(3, 1, height_ratios=[2, 1.5, 2.5],
                               hspace=0.52, top=0.94, bottom=0.18)

        self.ax_amp  = self.fig.add_subplot(gs[0])
        self.ax_var  = self.fig.add_subplot(gs[1])
        self.ax_heat = self.fig.add_subplot(gs[2])

        # ── amplitude timeline ────────────────────────────────────────────────
        self.ax_amp.plot(self.t, self.mean_amp, lw=0.6, color="steelblue", zorder=2)
        self.ax_amp.set_xlim(self.t[0], self.t[-1])
        self.ax_amp.set_xlabel("Time (s)")
        self.ax_amp.set_ylabel("Mean |CSI|")
        self.ax_amp.set_title("Amplitude — green=motion kept | red=static skipped")

        self._amp_patches = []
        for w in self.windows:
            if np.isnan(w["var"]):
                continue
            p = self.ax_amp.axvspan(w["t0"], w["t1"], alpha=0.25,
                                    color=COLOR_MOTION, linewidth=0, zorder=1)
            self._amp_patches.append((p, w))

        self._cur_line_amp = self.ax_amp.axvline(
            self.windows[0]["t0"], color=COLOR_CUR, lw=2, alpha=0.9, zorder=4
        )

        # ── variance panel (colored vlines bar chart) ─────────────────────────
        show_mask  = ~np.isnan(self.vars_arr) & ~self.presence_mask
        cmap       = plt.colormaps["RdYlGn"]
        norm       = mcolors.Normalize(vmin=0, vmax=self.var_max)
        bar_colors = [cmap(norm(v)) for v in self.vars_arr[show_mask]]
        self.ax_var.vlines(self.midpoints[show_mask], 0, self.vars_arr[show_mask],
                           colors=bar_colors, linewidth=0.8, zorder=2)
        self.ax_var.set_xlim(self.t[0], self.t[-1])
        top = self.var_ylim if self.var_ylim is not None else None
        self.ax_var.set_ylim(bottom=0, top=top)
        self.ax_var.set_xlabel("Window midpoint (s)")
        self.ax_var.set_ylabel("Variance")
        self.ax_var.set_title("Per-window variance")

        # Fixed threshold: horizontal dashed line
        self._thr_fixed_line = self.ax_var.axhline(
            self.threshold, color="black", lw=1.5, linestyle="--",
            label=f"fixed={self.threshold:.3f}", zorder=3
        )
        # Adaptive threshold: rolling line
        init_rp20 = self._rp20 * self.mult
        self._thr_adapt_line, = self.ax_var.plot(
            self.midpoints, init_rp20,
            color="orange", lw=1.2, linestyle="-",
            label=f"adaptive (K={self.K}, ×{self.mult:.1f})", zorder=3
        )
        self._thr_adapt_line.set_visible(False)   # hidden until adaptive mode
        self._var_legend = self.ax_var.legend(fontsize=7, loc="upper right")

        self._cur_line_var = self.ax_var.axvline(
            self.windows[0]["t0"], color=COLOR_CUR, lw=1.5, alpha=0.8, zorder=4
        )

        # ── rolling heatmap ───────────────────────────────────────────────────
        init_frame, _ = self._rolling_frame(self.windows[0]["t1"])
        vmin = float(np.percentile(init_frame, 2))
        vmax = float(np.percentile(init_frame, 98))
        self._im = self.ax_heat.imshow(
            init_frame, aspect="auto", origin="lower",
            extent=[0, DISP_N, 0, S], cmap="viridis",
            interpolation="nearest", vmin=vmin, vmax=vmax
        )
        self.fig.colorbar(self._im, ax=self.ax_heat, fraction=0.02, pad=0.01)
        self._heat_line = self.ax_heat.axvline(
            DISP_N, color="white", lw=1.5, alpha=0.8, zorder=5
        )
        self.ax_heat.set_ylabel("Subcarrier index")
        self.ax_heat.set_xticks([])

        # ── widgets ───────────────────────────────────────────────────────────
        # Row 1: fixed threshold + mode button
        ax_thr  = self.fig.add_axes([0.10, 0.115, 0.50, 0.020])
        ax_mode = self.fig.add_axes([0.64, 0.100, 0.12, 0.045])
        # Row 2: adaptive mult + K
        ax_mult = self.fig.add_axes([0.10, 0.075, 0.23, 0.020])
        ax_K    = self.fig.add_axes([0.38, 0.075, 0.23, 0.020])
        # Row 3: playback + jump-to-second
        ax_play = self.fig.add_axes([0.64, 0.048, 0.10, 0.045])
        ax_prev = self.fig.add_axes([0.75, 0.048, 0.10, 0.045])
        ax_next = self.fig.add_axes([0.86, 0.048, 0.10, 0.045])
        ax_jump = self.fig.add_axes([0.10, 0.040, 0.18, 0.030])

        self._slider_thr  = Slider(ax_thr,  "Fixed threshold",
                                   0.0, self.var_max, valinit=self.threshold, color="salmon")
        self._slider_mult = Slider(ax_mult, "Adaptive ×mult",
                                   0.5, 8.0, valinit=self.mult, color="orange")
        self._slider_K    = Slider(ax_K,    "K windows",
                                   10, 200, valinit=self.K, valstep=5, color="plum")

        self._slider_thr.on_changed(self._on_threshold)
        self._slider_mult.on_changed(self._on_mult)
        self._slider_K.on_changed(self._on_K)

        self._btn_mode = Button(ax_mode, "Fixed ◀")
        self._btn_mode.on_clicked(self._on_mode_toggle)

        self._btn_play = Button(ax_play, "▶ Play")
        self._btn_play.on_clicked(self._on_play_pause)
        self._btn_prev = Button(ax_prev, "◀ Prev")
        self._btn_prev.on_clicked(lambda _: self._step(-1))
        self._btn_next = Button(ax_next, "Next ▶")
        self._btn_next.on_clicked(lambda _: self._step(1))

        self._txt_jump = TextBox(ax_jump, "Jump to (s) ", initial="0")
        self._txt_jump.on_submit(self._on_jump)

        self._update_bands()
        self._update_frame(0)

    # ── band + threshold updates ──────────────────────────────────────────────
    def _update_bands(self):
        labels = self._get_labels()
        thresh = self._effective_thresholds()

        # Amplitude patches
        patch_idx = 0
        for i, w in enumerate(self.windows):
            if np.isnan(w["var"]):
                continue
            patch = self._amp_patches[patch_idx][0]
            if self.presence_mask[i]:
                patch.set_alpha(0)
            else:
                patch.set_alpha(0.25)
                patch.set_facecolor(COLOR_MOTION if labels[i] else COLOR_STATIC)
            patch_idx += 1

        # Threshold lines
        if self.adaptive:
            self._thr_fixed_line.set_visible(False)
            self._thr_adapt_line.set_ydata(thresh)
            self._thr_adapt_line.set_label(f"adaptive (K={self.K}, ×{self.mult:.1f})")
            self._thr_adapt_line.set_visible(True)
        else:
            self._thr_adapt_line.set_visible(False)
            self._thr_fixed_line.set_ydata([self.threshold, self.threshold])
            self._thr_fixed_line.set_label(f"fixed = {self.threshold:.3f}")
            self._thr_fixed_line.set_visible(True)

        if self._var_legend:
            self._var_legend.remove()
        self._var_legend = self.ax_var.legend(fontsize=7, loc="upper right")

        kept = int(labels.sum())
        total = int((~np.isnan(self.vars_arr)).sum())
        mode_str = f"Adaptive (K={self.K}, ×{self.mult:.1f})" if self.adaptive \
                   else f"Fixed (thr={self.threshold:.3f})"
        self.ax_amp.set_title(
            f"Amplitude — green=motion kept | red=static skipped | "
            f"mode: {mode_str} | kept {kept}/{total} ({100*kept/max(1,total):.0f}%)"
        )

    # ── frame update ──────────────────────────────────────────────────────────
    def _update_frame(self, idx: int):
        idx = max(0, min(idx, self.n_windows - 1))
        self.cur_win = idx
        w = self.windows[idx]

        self._cur_line_amp.set_xdata([w["t0"], w["t0"]])
        self._cur_line_var.set_xdata([w["t0"], w["t0"]])

        frame, t_start = self._rolling_frame(w["t1"])
        vmin = float(np.percentile(frame, 2))
        vmax = float(np.percentile(frame, 98))
        if vmax <= vmin:
            vmax = vmin + 1e-6
        self._im.set_data(frame)
        self._im.set_clim(vmin, vmax)
        self._heat_line.set_xdata([DISP_N, DISP_N])

        thresh = self._effective_thresholds()
        eff_thr = thresh[idx] if not np.isnan(thresh[idx]) else float("nan")
        var_str  = f"{w['var']:.4f}" if not np.isnan(w["var"]) else "N/A"
        thr_str  = f"{eff_thr:.4f}" if not np.isnan(eff_thr) else "N/A"
        labels   = self._get_labels()
        status   = "MOTION ✓" if labels[idx] else "STATIC ✗"
        yolo_str = f"  |  YOLO: {'presence' if self.presence_mask[idx] else 'no presence'}" \
                   if self.presence_mask.any() else ""
        self.ax_heat.set_title(
            f"Window {idx+1}/{self.n_windows}  |  t={w['t0']:.1f}–{w['t1']:.1f}s  |  "
            f"var={var_str}  |  thr={thr_str}  |  {status}{yolo_str}   "
            f"[{t_start:.0f}–{w['t1']:.0f}s visible]"
        )
        self.fig.canvas.draw_idle()

    # ── callbacks ─────────────────────────────────────────────────────────────
    def _on_threshold(self, val: float):
        self.threshold = val
        if not self.adaptive:
            self._update_bands()
            self._update_frame(self.cur_win)

    def _on_mult(self, val: float):
        self.mult = val
        if self.adaptive:
            self._update_bands()
            self._update_frame(self.cur_win)

    def _on_K(self, val: float):
        self.K = int(val)
        self._rp20 = rolling_p20(self.vars_arr, self.K)
        if self.adaptive:
            self._update_bands()
            self._update_frame(self.cur_win)

    def _on_mode_toggle(self, _):
        self.adaptive = not self.adaptive
        self._btn_mode.label.set_text("Adaptive ◀" if self.adaptive else "Fixed ◀")
        self._update_bands()
        self._update_frame(self.cur_win)

    def _on_play_pause(self, _):
        self.playing = not self.playing
        self._btn_play.label.set_text("⏸ Pause" if self.playing else "▶ Play")
        if self.playing:
            self._schedule_next()

    def _schedule_next(self):
        if not self.playing:
            return
        self._timer = self.fig.canvas.new_timer(interval=self.PLAY_MS)
        self._timer.single_shot = True
        self._timer.add_callback(self._play_step)
        self._timer.start()

    def _next_valid(self, idx: int, delta: int) -> int:
        """Advance idx by delta, skipping presence-masked windows."""
        idx = max(0, min(idx + delta, self.n_windows - 1))
        step = 1 if delta >= 0 else -1
        while 0 < idx < self.n_windows - 1 and self.presence_mask[idx]:
            idx += step
        return idx

    def _play_step(self):
        if not self.playing:
            return
        nxt = self._next_valid(self.cur_win, 1)
        if nxt >= self.n_windows or nxt == self.cur_win:
            self.playing = False
            self._btn_play.label.set_text("▶ Play")
            return
        self._update_frame(nxt)
        self._schedule_next()

    def _step(self, delta: int):
        self.playing = False
        self._btn_play.label.set_text("▶ Play")
        self._update_frame(self._next_valid(self.cur_win, delta))

    def _on_jump(self, text: str):
        try:
            target_sec = float(text)
        except ValueError:
            return
        idx = int(np.argmin(np.abs(self.midpoints - target_sec)))
        # If landing on a presence window, advance to the next valid one
        if self.presence_mask[idx]:
            idx = self._next_valid(idx, 1)
        self.playing = False
        self._btn_play.label.set_text("▶ Play")
        self._update_frame(idx)

    def show(self):
        plt.show()


# ── CLI ───────────────────────────────────────────────────────────────────────
def browse_csv() -> Path | None:
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        p = filedialog.askopenfilename(
            title="Select a presence CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        root.destroy()
        return Path(p) if p else None
    except Exception:
        typed = input("Path to CSV: ").strip().strip('"')
        return Path(typed) if typed else None


def main():
    parser = argparse.ArgumentParser(description="Interactive CSI session movie")
    parser.add_argument("--csv",        type=str,   default=None)
    parser.add_argument("--threshold",  type=float, default=None)
    parser.add_argument("--das-filter", action="store_true")
    parser.add_argument("--das-cutoff", type=float, default=0.5)
    parser.add_argument("--var-ylim",   type=float, default=None,
                        help="Cap the variance panel y-axis at this value")
    parser.add_argument("--yolo-csv",   type=str,   default=None,
                        help="YOLO camera CSV; presence windows are greyed out and skipped")
    args = parser.parse_args()

    csv_path = Path(args.csv) if args.csv else browse_csv()
    if csv_path is None or not csv_path.exists():
        print("[ERROR] No valid CSV selected.")
        sys.exit(1)

    yolo_path = Path(args.yolo_csv) if args.yolo_csv else None
    viewer = SessionMovie(
        csv_path,
        initial_threshold=args.threshold,
        das=args.das_filter,
        das_cutoff=args.das_cutoff,
        var_ylim=args.var_ylim,
        yolo_csv=yolo_path,
    )
    viewer.show()


if __name__ == "__main__":
    main()
