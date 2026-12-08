"""
plot_utils.py — training-curve and confusion-matrix plotting helpers.

- save_curves(...): loss/accuracy curves (train vs val) to save_dir.
- save_confmats(...): raw-count and normalized confusion matrix plots.

Imported by main.py — not run directly.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

def save_curves(save_dir: Path, tr_losses, tr_accs, va_losses, va_accs, tr_losses_raw=None):
    epochs = np.arange(1, len(tr_losses) + 1)

    # --- Accuracy Curve ---
    plt.figure(figsize=(7, 5), dpi=150)
    plt.plot(epochs, tr_accs, label="Train")
    plt.plot(epochs, va_accs, label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "curves_acc.svg")
    plt.savefig(save_dir / "curves_acc.png", dpi=120)
    plt.close()

    # --- Loss Curve ---
    plt.figure(figsize=(7, 5), dpi=150)
    if tr_losses_raw and len(tr_losses_raw) > 0:
        plt.plot(epochs, tr_losses_raw, label="Train (raw)", linestyle="-", alpha=0.9)
        plt.plot(epochs, tr_losses, label="Train (smoothed)", linestyle="--", alpha=0.8)
    else:
        plt.plot(epochs, tr_losses, label="Train", linestyle="-", alpha=0.9)
    plt.plot(epochs, va_losses, label="Val", linestyle="-", alpha=0.9)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    all_losses = list(va_losses) + list(tr_losses)
    if tr_losses_raw:
        all_losses += list(tr_losses_raw)
    if all_losses:
        lo, hi = min(all_losses), max(all_losses)
        pad = (hi - lo) * 0.05 if hi > lo else 0.1
        plt.ylim(max(0.0, lo - pad), hi + pad)

    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "curves_loss.svg")
    plt.savefig(save_dir / "curves_loss.png", dpi=120)
    plt.close()

def save_confmats(y_true, y_pred, class_names, save_dir: Path, prefix: str):
    labels = list(range(len(class_names)))
    cm_counts = confusion_matrix(y_true, y_pred, labels=labels)

    with np.errstate(invalid="ignore", divide="ignore"):
        row_sums = cm_counts.sum(axis=1, keepdims=True)
        cm_norm = np.divide(
            cm_counts, row_sums,
            out=np.zeros_like(cm_counts, dtype=float),
            where=row_sums > 0
        )

    def _plot(cm, title, file_path, vmin, vmax, value_fmt):
        n = cm.shape[0]
        fig, ax = plt.subplots(figsize=(6, 6), dpi=200)
        im = ax.imshow(cm, cmap="Blues", interpolation="nearest", vmin=vmin, vmax=vmax)

        ax.set_title(title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks(np.arange(n))
        ax.set_yticks(np.arange(n))
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)

        ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=0.7)

        for i in range(n):
            for j in range(n):
                val = cm[i, j]
                frac = 0 if vmax == vmin else (val - vmin) / (vmax - vmin)
                text_color = "white" if frac > 0.55 else "black"
                ax.text(j, i, value_fmt(val), ha="center", va="center",
                        color=text_color, fontsize=11, fontweight="bold")

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(f"{file_path}.svg", bbox_inches="tight")
        fig.savefig(f"{file_path}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

    # Plot count-based confusion matrix
    max_count = int(cm_counts.max()) if cm_counts.size else 1
    _plot(
        cm_counts,
        "Confusion Matrix (Counts)",
        str(save_dir / f"{prefix}_cm_counts"),
        vmin=0,
        vmax=max_count,
        value_fmt=lambda x: f"{int(x)}"
    )

    # Plot normalized confusion matrix
    _plot(
        cm_norm,
        "Confusion Matrix (Normalized)",
        str(save_dir / f"{prefix}_cm_norm"),
        vmin=0.0,
        vmax=1.0,
        value_fmt=lambda x: f"{x*100:.1f}%"
    )
