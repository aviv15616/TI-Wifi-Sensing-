"""
define_dataloader_wifi.py — dataset indexing, splitting, and PyTorch DataLoaders
for WiFi CSI presence/no_presence .npy windows.

- build_index(data_root): scans a Dataset/InRoom- or Dataset/OutRoom-shaped
  folder (date-named session dirs, each with presence/ and no_presence/
  subfolders of .npy windows) into a flat DataFrame.
- make_splits(...): splits that index into train/val/test by day/session,
  keeping windows from the same session together (GroupShuffleSplit).
- make_loaders(...): wraps the splits in CSINpy2D Datasets and DataLoaders.

Imported by main.py — not run directly.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import logging
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit

LABEL_MAP = {"no_presence": 0, "presence": 1}


def _is_date(s):
    # Check if the FIRST 10 characters match the YYYY-MM-DD pattern
    # Allows for extra text after the date (e.g., '2026-05-07_MamadRamon')
    if not isinstance(s, str) or len(s) < 10:
        return False
    return s[4] == "-" and s[7] == "-"


def build_index(data_root):
    rows = []
    total_files = 0
    unmatched_examples = []

    for f in Path(data_root).rglob("*.npy"):
        total_files += 1
        parts = f.parts

        date = next((p for p in parts if _is_date(p)), None)
        cls = next((p for p in parts if p in LABEL_MAP), None)

        if date is None or cls is None:
            if len(unmatched_examples) < 5:
                unmatched_examples.append((str(f), date, cls))
            continue

        rows.append({
            "path": str(f),
            "date": date,
            "class": cls,
            "label": LABEL_MAP[cls],
        })

    df = pd.DataFrame(rows)

    if df.empty:
        msg_lines = [
            f"No valid .npy files with recognized DATE and CLASS were found under: {data_root}",
            f"Scanned {total_files} .npy files.",
            "Expected a folder structure that includes a folder starting with YYYY-MM-DD and a class folder named 'no_presence' or 'presence'.",
        ]
        if unmatched_examples:
            msg_lines.append("Examples of unmatched files (path, date_extracted, class_extracted):")
            for p, d, c in unmatched_examples:
                msg_lines.append(f"  {p} -> date={d!r}, class={c!r}")
        raise ValueError("\n".join(msg_lines))

    df = df.sort_values(["date", "class", "path"]).reset_index(drop=True)
    return df


class CSINpy2D(Dataset):
    def __init__(self, df, expected_S=52, enforce_S=True, pre_scale_factor=1.0, augment=False):
        self.df = df.reset_index(drop=True)
        self.expected_S = int(expected_S)
        self.enforce_S = bool(enforce_S)
        self.augment = bool(augment)

        self.pre_scale_factor = float(pre_scale_factor)
        self.apply_scaling = (self.pre_scale_factor != 1.0)
        if self.apply_scaling:
            print(f"Dataset applying pre-scaling factor: {self.pre_scale_factor}")

    def __len__(self):
        return len(self.df)

    def _load_npy(self, path):
        x = np.load(path)
        if not isinstance(x, np.ndarray):
            raise TypeError(f"File did not load as numpy array: {path}")
        if x.ndim != 2:
            raise ValueError(f"Expected 2D array (T,S), got shape {x.shape} in {path}")
        T, S = x.shape
        if self.enforce_S and S != self.expected_S:
            raise ValueError(f"Expected S={self.expected_S} subcarriers, got S={S} in {path}")
        return x.astype(np.float32, copy=False)

    def __getitem__(self, i):
        path = self.df.loc[i, "path"]
        y = int(self.df.loc[i, "label"])
        x = self._load_npy(path)

        if self.apply_scaling:
            x = x * self.pre_scale_factor

        if self.augment:
            # Gaussian noise: std = 2% of this sample's own std
            x = x + np.random.normal(0, 0.02 * x.std(), x.shape).astype(np.float32)
            # Amplitude scaling: random ±20%
            x = x * np.float32(np.random.uniform(0.8, 1.2))

        x = np.expand_dims(x, axis=0)  # (1, T, S)
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


def make_splits(
    df_idx,
    train_days,
    test_days,
    val_days=None,
    val_size=0.2,
    seed=42,
):
    """
    Train/Val/Test split.

    If val_days is provided (non-empty), those folders become the validation
    set directly and train_days is used as-is for training — no random split.

    If val_days is empty/None, val is carved from train_days using
    GroupShuffleSplit grouped by session folder (no leakage across sessions).
    """
    df = df_idx.copy()

    train_days_set = set(train_days)
    test_days_set  = set(test_days)
    val_days_set   = set(val_days) if val_days else set()

    df_pool = df[df["date"].isin(train_days_set)].reset_index(drop=True)
    df_test = df[df["date"].isin(test_days_set)].reset_index(drop=True)

    if df_pool.empty:
        available_dates = sorted(df["date"].dropna().unique().tolist())
        sample_paths = df["path"].head(5).tolist() if not df.empty else []
        msg = (
            f"No samples found for train_days={sorted(train_days_set)}. "
            f"Available dates in dataset: {available_dates}. "
            f"Check that your --data-root is correct and that date strings match YYYY-MM-DD."
        )
        if sample_paths:
            msg += f" Examples of available files: {sample_paths}"
        raise ValueError(msg)

    if df_test.empty:
        logging.warning(
            "No test samples found for test_days=%s. Available dates: %s",
            sorted(test_days_set), sorted(df["date"].dropna().unique().tolist())
        )

    if val_days_set:
        # Explicit val folders: use them directly, train pool is the full train set
        df_train = df_pool
        df_val   = df[df["date"].isin(val_days_set)].reset_index(drop=True)
    else:
        # Random split: carve val_size fraction from train pool, grouped by session
        groups = df_pool["date"].fillna("NA").values
        gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
        tr_idx, va_idx = next(gss.split(df_pool.index.values, groups=groups))
        df_train = df_pool.iloc[tr_idx].reset_index(drop=True)
        df_val   = df_pool.iloc[va_idx].reset_index(drop=True)

    def _counts(dfx):
        return dfx["label"].value_counts().to_dict()

    split_meta = {
        "train_days": sorted(train_days_set),
        "val_days":   sorted(val_days_set) if val_days_set else sorted(set(df_val["date"].unique().tolist())),
        "test_days":  sorted(test_days_set),
        "group_by":   "session_folder",
        "counts": {
            "train": len(df_train),
            "val":   len(df_val),
            "test":  len(df_test),
            "train_class_counts": _counts(df_train),
            "val_class_counts":   _counts(df_val),
        },
        "files": {
            "train": sorted(df_train["path"].tolist()),
            "val":   sorted(df_val["path"].tolist()),
            "test":  sorted(df_test["path"].tolist()),
        },
    }
    return df_train, df_val, df_test, split_meta


from torch.utils.data import DataLoader, WeightedRandomSampler
import torch

def make_loaders(
    df_train, df_val, df_test,
    batch=128, num_workers=2, pin_memory=True,
    expected_S=52, enforce_S=True, pre_scale_factor=1.0,
    prefetch_factor=2, augment=False
):
    ds_train = CSINpy2D(df_train, expected_S=expected_S, enforce_S=enforce_S,
                        pre_scale_factor=pre_scale_factor, augment=augment)
    ds_val = CSINpy2D(df_val, expected_S=expected_S, enforce_S=enforce_S,
                      pre_scale_factor=pre_scale_factor)
    ds_test = CSINpy2D(df_test, expected_S=expected_S, enforce_S=enforce_S,
                       pre_scale_factor=pre_scale_factor)

    # ==================================================
    # הוספת Sampler לאיזון (WeightedRandomSampler)
    # ==================================================
    # 1. ספירת כמות הדגימות לכל שילוב של (תאריך, מחלקה)
    group_counts = df_train.groupby(['date', 'label']).size().to_dict()

    # 2. חישוב משקל לכל דגימה: ההופכי למספר הדגימות בקבוצה שלה
    sample_weights = [1.0 / group_counts[(row['date'], row['label'])] for _, row in df_train.iterrows()]
    weights_tensor = torch.DoubleTensor(sample_weights)

    # 3. יצירת ה-Sampler. 
    # num_samples=len(df_train) שומר על אורך Epoch רגיל
    # replacement=True מאפשר לדגום מחדש מקבוצות קטנות (Oversampling)
    train_sampler = WeightedRandomSampler(
        weights=weights_tensor, 
        num_samples=len(df_train), 
        replacement=True
    )
    # ==================================================

    train_loader = DataLoader(
        ds_train, batch_size=batch, 
        sampler=train_sampler,  # מחליף את ה-shuffle
        num_workers=num_workers, pin_memory=pin_memory,
        drop_last=True,  # BN stability
        persistent_workers=(num_workers > 0),
        prefetch_factor=prefetch_factor if num_workers > 0 else None
    )
    
    val_loader = DataLoader(
        ds_val, batch_size=batch, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        prefetch_factor=prefetch_factor if num_workers > 0 else None
    )
    
    test_loader = DataLoader(
        ds_test, batch_size=batch, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        prefetch_factor=prefetch_factor if num_workers > 0 else None
    )

    return train_loader, val_loader, test_loader