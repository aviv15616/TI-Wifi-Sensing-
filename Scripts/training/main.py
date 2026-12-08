"""
main.py — train the WiFi CSI presence/no_presence CNN (SimpleCNN2D_BN),
in either float or QAT (quantization-aware) precision, and export it to
ONNX for the TVM compile step.

Usage:
    python main.py --mode qat --data-root ../../Dataset/OutRoom \\
        --train-days <d1,d2> --val-days <d3> --test-days <d4> --epochs 100

Default --data-root is Dataset/OutRoom; pass a Dataset/InRoom path to train
the in-room variant instead. Run --help for the full flag list (scheduler,
QAT calibration, SE attention toggle, custom test dirs, etc.).
"""

import os, sys, json, argparse, importlib, importlib.util
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix

from define_dataloader_wifi import build_index, make_splits, make_loaders
from define_model_wifi import SimpleCNN2D_BN
from plot_utils import save_curves, save_confmats

# -------------------------
# small helpers
# -------------------------
def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def csv_list(s: str):
    if not s:
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def save_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2))


def run_epoch(model, loader, device, criterion, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()

    total_loss, correct, total = 0.0, 0, 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        logits = model(xb)
        loss = criterion(logits, yb)

        if train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += loss.item() * xb.size(0)
        correct += (logits.argmax(1) == yb).sum().item()
        total += yb.size(0)

    return total_loss / max(1, total), correct / max(1, total)


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    preds, labels = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        logits = model(xb)
        preds.append(logits.argmax(1).cpu())
        labels.append(yb.cpu())
    return torch.cat(preds).numpy(), torch.cat(labels).numpy()


def _load_module_from_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@torch.no_grad()
def eval_extra_dir(model, session_dir: Path, scale_factor: float, device, batch_size: int = 256):
    """Evaluate model on a session dir with presence/ and no_presence/ subdirs.
    Returns dict with acc, fn_pct, fp_pct, counts; or None if no data found."""
    model.eval()
    all_preds, all_labels = [], []
    for lbl_name, lbl_id in [("no_presence", 0), ("presence", 1)]:
        d = session_dir / lbl_name
        if not d.exists():
            continue
        buf = []
        for f in sorted(d.glob("*.npy")):
            x = np.load(f).astype(np.float32) * scale_factor
            buf.append(x[np.newaxis])
            if len(buf) == batch_size:
                xb = torch.from_numpy(np.stack(buf)).to(device)
                all_preds.extend(model(xb).argmax(1).cpu().tolist())
                all_labels.extend([lbl_id] * len(buf))
                buf = []
        if buf:
            xb = torch.from_numpy(np.stack(buf)).to(device)
            all_preds.extend(model(xb).argmax(1).cpu().tolist())
            all_labels.extend([lbl_id] * len(buf))
    if not all_labels:
        return None
    y, p = np.array(all_labels), np.array(all_preds)
    acc = accuracy_score(y, p)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {
        "acc":    float(acc),
        "fn_pct": float(fn / (fn + tp) * 100) if (fn + tp) > 0 else 0.0,
        "fp_pct": float(fp / (fp + tn) * 100) if (fp + tn) > 0 else 0.0,
        "fn": int(fn), "fp": int(fp), "tp": int(tp), "tn": int(tn),
    }


def raw_train_loss(model, loader, device, criterion, max_batches=20):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i, (xb, yb) in enumerate(loader):
            if i >= max_batches:
                break
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            tot += loss.item() * xb.size(0)
            n += yb.size(0)
    model.train()
    return tot / max(1, n)


# -------------------------
# args
# -------------------------
def parse_args():
    p = argparse.ArgumentParser("WiFi CSI training (FLOAT or QAT)")

    p.add_argument("--mode", choices=["float", "qat"], default="float")
    p.add_argument("--data-root", type=str, default="../../Dataset/OutRoom")

    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--smooth", type=float, default=0.01)
    p.add_argument("--k", type=int, default=3)

    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--channel-drop", type=float, default=0.3)

    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--scheduler", choices=["plateau", "cosine"], default="cosine")
    p.add_argument("--scheduler-patience", type=int, default=8)
    p.add_argument("--early-stop", type=int, default=15,
                   help="Stop training if val acc has not improved for this many epochs (0 = disabled)")

    cpu_count = os.cpu_count() or 4
    p.add_argument("--num-workers", type=int, default=min(8, cpu_count))
    p.add_argument("--prefetch-factor", type=int, default=2)

    p.add_argument("--scale-factor", type=float, default=None)
    p.add_argument("--outdir", type=str, default=None)
    p.add_argument("--seed", type=int, default=1338)

    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    p.add_argument("--train-days", type=str, default=os.getenv("TRAIN_DAYS", ""))
    p.add_argument("--val-days", type=str, default=os.getenv("VAL_DAYS", ""))
    p.add_argument("--test-days", type=str, default=os.getenv("TEST_DAYS", ""))
    p.add_argument("--val-size", type=float, default=float(os.getenv("VAL_SIZE", "0.25")))

    p.add_argument("--eval-checkpoint", choices=["final", "best"], default="best")

    # QAT knobs
    p.add_argument("--qat-lib", type=str, default=str(Path(__file__).parent / "tinie_quantization_utd_092025"))
    p.add_argument("--calib-batches", type=int, default=10)
    p.add_argument("--input-sign", action="store_true", default=True)
    p.add_argument("--no-display-setting", action="store_true")

    # export toggles
    p.add_argument("--no-onnx", action="store_true")
    p.add_argument("--no-pt", action="store_true")

    p.add_argument("--augment", action="store_true",
                   help="Apply Gaussian noise + amplitude scaling augmentation to the training set.")

    p.add_argument("--extra-test-dirs", type=str, default="",
                   help="Comma-separated list of extra session dirs (each with presence/ and "
                        "no_presence/ subdirs) to evaluate after training. Results written to metrics.txt.")

    p.add_argument("--custom-try", action="store_true",
                   help="Load define_dataloader_wifi.py and define_model_wifi.py "
                        "from the customTry/ directory instead of the defaults. "
                        "Original files are never modified.")

    p.add_argument("--pos-weight", type=float, default=1.0,
                   help="Class weight for presence (label=1). >1 penalises false negatives more. "
                        "Try 1.5, 2.0, 3.0 to reduce FNR. Default=1.0 (no weighting).")

    p.add_argument("--no-se", action="store_true",
                   help="Disable the SEBlock channel-attention gate (ablation). Default: SE enabled.")

    return p.parse_args()


# -------------------------
# main
# -------------------------
def main():
    args = parse_args()
    set_seed(args.seed)

    # --- module override via --custom-try ---
    # Rebind as locals so the rest of main() uses these names transparently.
    # Module-level imports are never removed or altered.
    build_index    = globals()["build_index"]
    make_splits    = globals()["make_splits"]
    make_loaders   = globals()["make_loaders"]
    SimpleCNN2D_BN = globals()["SimpleCNN2D_BN"]

    if args.custom_try:
        _ct = Path(__file__).parent / "customTry"
        print(f"[INFO] --custom-try: loading overrides from {_ct}")
        _dl_path = _ct / "define_dataloader_wifi.py"
        if _dl_path.exists():
            _dl = _load_module_from_path("customTry.define_dataloader_wifi", _dl_path)
            build_index  = _dl.build_index
            make_splits  = _dl.make_splits
            make_loaders = _dl.make_loaders
            print("[INFO]   define_dataloader_wifi  -> customTry/")
        else:
            print("[WARN]   customTry/define_dataloader_wifi.py not found, using default")
        _mdl_path = _ct / "define_model_wifi.py"
        if _mdl_path.exists():
            _mdl = _load_module_from_path("customTry.define_model_wifi", _mdl_path)
            SimpleCNN2D_BN = _mdl.SimpleCNN2D_BN
            print("[INFO]   define_model_wifi        -> customTry/")
    # ----------------------------------------

    if args.scale_factor is None:
        args.scale_factor = 1.0 if args.mode == "float" else 4096.0
    if args.outdir is None:
        args.outdir = "results_conv2d_float" if args.mode == "float" else "results_conv2d_qat"

    save_dir = Path(args.outdir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir.mkdir(parents=True, exist_ok=True)

    train_days = csv_list(args.train_days) or [
        "2026-06-07_2026-06-07",
        "2026-06-09_2026-06-09",
        "2026-06-25_2026-06-25",
        
        "2026-06-28_2026-06-28",
        "2026-06-29_2026-06-29",
    ]
    val_days   = csv_list(args.val_days)   or []
    test_days  = csv_list(args.test_days)  or ["2026-06-11_2026-06-11"]

    import pandas as pd
    _roots = [Path(args.data_root), Path(args.data_root).parent / "InRoom"]
    # NOTE: relies on --data-root and InRoom being siblings under Dataset/
    df_idx = pd.concat([build_index(r) for r in _roots if r.exists()], ignore_index=True)
    df_train, df_val, df_test, split_meta = make_splits(
        df_idx,
        train_days=train_days,
        val_days=val_days,
        test_days=test_days,
        val_size=args.val_size,
        seed=args.seed,
    )

    save_json(split_meta, save_dir / "split_meta.json")

    device = torch.device(args.device)
    pin = (device.type == "cuda")

    train_loader, val_loader, test_loader = make_loaders(
        df_train, df_val, df_test,
        batch=args.batch,
        num_workers=args.num_workers,
        pin_memory=pin,
        pre_scale_factor=args.scale_factor,
        prefetch_factor=args.prefetch_factor,
        augment=args.augment,
    )

    sample_x, _ = next(iter(train_loader))
    in_channels = int(sample_x.shape[-1])

    print(f"[INFO] mode={args.mode} | epochs={args.epochs} | lr={args.lr} | batch={args.batch}")
    print(f"[INFO] scale_factor={args.scale_factor} | scheduler={args.scheduler} | warmup={args.warmup_epochs}")
    if device.type == "cuda":
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")

    float_model = SimpleCNN2D_BN(
        in_channels=in_channels,
        num_classes=2,
        k=args.k,
        dropout_p=args.dropout,
        channel_drop_p=args.channel_drop,
        use_se=not args.no_se
    ).to(device)

    quantization = None
    quant_config = None

    if args.mode == "qat":
        if not (Path(args.qat_lib) / "quantization").is_dir():
            sys.exit(
                f"[ERROR] TI TINIE quantization library not found at {args.qat_lib}.\n"
                "It is proprietary TI software and is not included in this repo: "
                "contact Texas Instruments to obtain it (see "
                "Scripts/training/tinie_quantization_utd_092025/README.md)."
            )
        sys.path.append(args.qat_lib)
        quantization = importlib.import_module("quantization")
        display_setting = (not args.no_display_setting)

        quant_config = quantization.set_default_quant_config(
            float_model, input_sign=args.input_sign, display_setting=display_setting
        )

        calib = []
        for i, (xb, _) in enumerate(train_loader):
            if i >= args.calib_batches:
                break
            calib.append(xb)
        if not calib:
            raise RuntimeError("No calibration batches collected.")

        calib_x = torch.cat(calib).to(device, non_blocking=True)
        model = quantization.prepare_qat(float_model, quant_config, calib_x)
        print("[INFO] QAT model ready")
    else:
        model = float_model
        print("[INFO] FLOAT model ready")

    pos_weight = torch.tensor([1.0, args.pos_weight]).to(device) if args.pos_weight != 1.0 else None
    train_criterion = nn.CrossEntropyLoss(weight=pos_weight, label_smoothing=args.smooth)
    val_criterion   = nn.CrossEntropyLoss(weight=pos_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # scheduler
    min_lr = max(args.lr * 0.1, 1e-6)
    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=args.scheduler_patience,
            min_lr=min_lr, threshold=0.0005
        )
        sched_step = lambda metric: scheduler.step(metric)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=min_lr)
        sched_step = lambda metric: scheduler.step()

    best_val_acc, best_epoch = -1.0, 0
    best_name = "best_bn_qat.ckpt" if args.mode == "qat" else "best_bn_float.ckpt"
    best_path = save_dir / best_name

    tr_loss_hist, tr_acc_hist = [], []
    va_loss_hist, va_acc_hist = [], []
    tr_loss_raw_hist = []

    for epoch in range(1, args.epochs + 1):
        # warmup
        if args.warmup_epochs > 0 and epoch <= args.warmup_epochs:
            warmup_lr = args.lr * (0.1 + 0.9 * epoch / args.warmup_epochs)
            for pg in optimizer.param_groups:
                pg["lr"] = warmup_lr

        tr_loss, tr_acc = run_epoch(model, train_loader, device, train_criterion, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, device, val_criterion, None)
        tr_loss_raw = raw_train_loss(model, train_loader, device, val_criterion, max_batches=20)

        tr_loss_hist.append(tr_loss); tr_acc_hist.append(tr_acc)
        va_loss_hist.append(va_loss); va_acc_hist.append(va_acc)
        tr_loss_raw_hist.append(tr_loss_raw)

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"[E{epoch:03d}] tr_loss={tr_loss:.4f} raw={tr_loss_raw:.4f} tr_acc={tr_acc:.4f} | "
              f"va_loss={va_loss:.4f} va_acc={va_acc:.4f} | lr={lr_now:.6f}")

        if va_acc > best_val_acc:
            best_val_acc, best_epoch = va_acc, epoch
            torch.save(model.state_dict(), best_path)
            print(f"  -> best val acc {best_val_acc:.4f} @ epoch {best_epoch}")

        if epoch > args.warmup_epochs:
            sched_step(va_acc)

        if args.early_stop > 0 and (epoch - best_epoch) >= args.early_stop:
            print(f"[INFO] Early stopping: no improvement for {args.early_stop} epochs.")
            break

    save_curves(save_dir, tr_loss_hist, tr_acc_hist, va_loss_hist, va_acc_hist, tr_loss_raw_hist)

    if args.eval_checkpoint == "best" and best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device))
        print("[INFO] loaded best checkpoint")

    # -------------------------
    # test (FLOAT vs QAT)
    # -------------------------
    preds, labels = predict_all(model, test_loader, device)
    te_acc = accuracy_score(labels, preds)

    te_acc_before = None
    te_acc_after = None

    if args.mode == "float":
        print(f"[TEST] acc = {te_acc:.4f}")
        final_preds = preds
        te_acc_before = te_acc  # reuse var for per-day metrics/summary
    else:
        print(f"[TEST] acc (before convert) = {te_acc:.4f}")
        te_acc_before = te_acc

        quantization.convert(model, quant_config)

        preds_after, labels2 = predict_all(model, test_loader, device)
        te_acc_after = accuracy_score(labels2, preds_after)
        final_preds = preds_after
        print(f"[TEST] acc (after convert)  = {te_acc_after:.4f}")

    # confusion matrices
    save_confmats(labels, final_preds, ["no_presence", "presence"], save_dir, "CM_Overall")

    tn_all, fp_all, fn_all, tp_all = confusion_matrix(labels, final_preds, labels=[0, 1]).ravel()
    test_fn_pct = float(fn_all / (fn_all + tp_all) * 100) if (fn_all + tp_all) > 0 else 0.0
    test_fp_pct = float(fp_all / (fp_all + tn_all) * 100) if (fp_all + tn_all) > 0 else 0.0

    dates = df_test["date"].fillna("NA").tolist()
    idx_by_date = defaultdict(list)
    for i, d in enumerate(dates):
        idx_by_date[d].append(i)

    per_day_acc = {}
    per_day_fn  = {}
    per_day_fp  = {}
    for d, idxs in idx_by_date.items():
        yd, pd = labels[idxs], final_preds[idxs]
        per_day_acc[d] = accuracy_score(yd, pd)
        tn_d, fp_d, fn_d, tp_d = confusion_matrix(yd, pd, labels=[0, 1]).ravel()
        per_day_fn[d] = float(fn_d / (fn_d + tp_d) * 100) if (fn_d + tp_d) > 0 else 0.0
        per_day_fp[d] = float(fp_d / (fp_d + tn_d) * 100) if (fp_d + tn_d) > 0 else 0.0
        save_confmats(yd, pd, ["no_presence", "presence"], save_dir, f"CM_{d}")

    # metrics summary
    lines = [
        f"dataset={args.data_root}",
        f"mode={args.mode}",
        f"scale_factor={args.scale_factor}",
        f"scheduler={args.scheduler}",
        f"epochs={args.epochs}",
        f"best_epoch={best_epoch}",
        f"batch={args.batch}",
        f"lr={args.lr}",
        f"label_smoothing={args.smooth}",
        f"weight_decay={args.weight_decay}",
        f"val_best_acc={best_val_acc:.6f}",
    ]

    if args.mode == "float":
        lines.append(f"test_acc={te_acc_before:.6f}")
    else:
        lines.append(f"test_acc_before_conversion={te_acc_before:.6f}")
        lines.append(f"test_acc_after_conversion={te_acc_after:.6f}")
    lines.append(f"test_fn_pct={test_fn_pct:.4f}")
    lines.append(f"test_fp_pct={test_fp_pct:.4f}")

    for d in sorted(per_day_acc):
        pfx = f"test_acc_after_conversion_{d}" if args.mode == "qat" else f"test_acc_{d}"
        lines.append(f"{pfx}={per_day_acc[d]:.6f}")
        lines.append(f"test_fn_pct_{d}={per_day_fn[d]:.4f}")
        lines.append(f"test_fp_pct_{d}={per_day_fp[d]:.4f}")

    for extra_dir_str in csv_list(args.extra_test_dirs):
        extra_dir = Path(extra_dir_str)
        if not extra_dir.exists():
            print(f"[WARN] --extra-test-dirs: not found: {extra_dir}")
            continue
        result = eval_extra_dir(model, extra_dir, args.scale_factor, device)
        if result is None:
            print(f"[WARN] --extra-test-dirs: no data found in {extra_dir}")
            continue
        n = extra_dir.name
        lines.append(f"extra_test_acc_{n}={result['acc']:.6f}")
        lines.append(f"extra_test_fn_pct_{n}={result['fn_pct']:.4f}")
        lines.append(f"extra_test_fp_pct_{n}={result['fp_pct']:.4f}")
        print(f"[EXTRA TEST] {n}: acc={result['acc']:.4f}  FN={result['fn_pct']:.2f}%  FP={result['fp_pct']:.2f}%")

    (save_dir / "metrics.txt").write_text("\n".join(lines) + "\n")

    # export
    example_input, _ = next(iter(test_loader))
    example_input = example_input[:1].to(device)

    if not args.no_onnx:
        name = "wifi_bn_qat.onnx" if args.mode == "qat" else "wifi_bn_float.onnx"
        out = save_dir / name
        torch.onnx.export(
            model, example_input, str(out),
            opset_version=11,
            input_names=["input"],
            output_names=["output"],
            dynamo=False
        )
        print(f"[EXPORT] ONNX: {out}")

    if not args.no_pt:
        name = "wifi_bn_qat.pt" if args.mode == "qat" else "wifi_bn_float.pt"
        out = save_dir / name
        torch.save(model.state_dict(), out)
        print(f"[EXPORT] PT: {out}")


if __name__ == "__main__":
    main()
